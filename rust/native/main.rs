use std::{
    env,
    net::Ipv4Addr,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use axum::{
    Json, Router,
    extract::{Request, State},
    http::{HeaderMap, StatusCode, header},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use reqwest::{Client, Url};
use serde_json::{Value, json};
use subtle::ConstantTimeEq;

const AUTH_HEADERS: [&str; 3] = ["x-api-key", "x-goog-api-key", "x-goog-user-project"];

#[derive(Clone)]
struct App {
    backend: Url,
    client: Client,
    key: Option<String>,
    context: Option<u64>,
    started: u64,
}

fn now() -> Duration {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
}

fn valid_key(value: &str) -> Option<String> {
    let value = value.trim();
    let placeholder = [
        "demo-token",
        "demo_token",
        "changeme",
        "change-me",
        "your-token-here",
        "your_token_here",
        "token",
        "placeholder",
        "sk-demo",
        "none",
        "null",
        "todo",
        "replace-me",
    ];
    (!value.is_empty() && !placeholder.iter().any(|p| value.eq_ignore_ascii_case(p)))
        .then(|| value.to_owned())
}

fn auth_error(path: &str, missing: bool) -> Response {
    let detail = if missing {
        "missing Authorization: Bearer <token> or x-api-key"
    } else {
        "invalid token — the daemon only accepts the token in its auth file. If this is \
         Claude Code, run `toki model use <model>` to re-point it and approve the local key."
    };
    let body = if path.starts_with("/v1beta") {
        json!({"detail":detail,"error":{"code":401,"message":detail,"status":"UNAUTHENTICATED"}})
    } else if path.starts_with("/v1/messages") || path.starts_with("/anthropic") {
        json!({"detail":detail,"type":"error","error":{"type":"authentication_error","message":detail}})
    } else {
        json!({"detail":detail,"error":{"message":detail,"type":"invalid_request_error","code":"invalid_api_key"}})
    };
    let mut response = (StatusCode::UNAUTHORIZED, Json(body)).into_response();
    if missing {
        response
            .headers_mut()
            .insert(header::WWW_AUTHENTICATE, "Bearer".parse().unwrap());
    }
    response
}

fn presented(headers: &HeaderMap) -> impl Iterator<Item = &str> {
    let bearer = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "));
    bearer
        .into_iter()
        .chain(
            AUTH_HEADERS
                .into_iter()
                .filter_map(|name| headers.get(name).and_then(|v| v.to_str().ok())),
        )
        .map(str::trim)
        .filter(|v| !v.is_empty())
}

async fn authorize(State(app): State<App>, request: Request, next: Next) -> Response {
    let path = request.uri().path();
    if !matches!(path, "/healthz" | "/anthropic/api/hello")
        && let Some(key) = &app.key
    {
        let mut values = presented(request.headers()).peekable();
        let missing = values.peek().is_none();
        if !values.any(|v| bool::from(v.as_bytes().ct_eq(key.as_bytes()))) {
            return auth_error(path, missing);
        }
    }
    next.run(request).await
}

impl App {
    async fn model_id(&self) -> String {
        let found = async {
            let data: Value = self
                .client
                .get(self.backend.join("/v1/models").ok()?)
                .send()
                .await
                .ok()?
                .error_for_status()
                .ok()?
                .json()
                .await
                .ok()?;
            let first = data.get("models").or_else(|| data.get("data"))?.get(0)?;
            ["id", "model", "name"].into_iter().find_map(|key| {
                first
                    .get(key)?
                    .as_str()
                    .filter(|text| !text.is_empty())
                    .map(str::to_owned)
            })
        }
        .await;
        found.unwrap_or_else(|| "default".into())
    }

    async fn model(&self) -> Value {
        let mut result = json!({
            "id": self.model_id().await, "object":"model",
            "created":self.started,"owned_by":"tokirecur",
        });
        if let Some(context) = self.context {
            result["max_model_len"] = json!(context);
            result["context_length"] = json!(context);
            result["max_tokens"] = json!(context);
            result["meta"] = json!({"n_ctx":context});
        }
        result
    }

    async fn tokens(&self, text: &str) -> usize {
        let result = async {
            let response: Value = self
                .client
                .post(self.backend.join("/tokenize").ok()?)
                .json(&json!({"content":text}))
                .send()
                .await
                .ok()?
                .error_for_status()
                .ok()?
                .json()
                .await
                .ok()?;
            Some(response.get("tokens")?.as_array()?.len())
        }
        .await;
        result.unwrap_or_else(|| (text.chars().count() / 4).max(1))
    }
}

fn anthropic_text(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Array(blocks) => blocks
            .iter()
            .filter_map(|block| match block["type"].as_str()? {
                "text" => Some(block["text"].as_str()?.to_owned()),
                "tool_result" => Some(anthropic_text(&block["content"])),
                _ => None,
            })
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

async fn anthropic_count(State(app): State<App>, Json(body): Json<Value>) -> Response {
    let Some(messages) = body["messages"].as_array() else {
        return (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(json!({"detail":"messages must be an array"})),
        )
            .into_response();
    };
    let text = std::iter::once(anthropic_text(&body["system"]))
        .chain(messages.iter().map(|m| anthropic_text(&m["content"])))
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("\n");
    Json(json!({"input_tokens":app.tokens(&text).await})).into_response()
}

async fn responses_count(State(app): State<App>, Json(body): Json<Value>) -> Response {
    // Other item types have distinct translation rules and are not ported.
    let Some(input) = body["input"].as_str() else {
        return (
            StatusCode::NOT_IMPLEMENTED,
            Json(json!({"detail":"Only string input is supported by this Rust preview"})),
        )
            .into_response();
    };
    let text = match body["instructions"].as_str().filter(|s| !s.is_empty()) {
        Some(instructions) => format!("{instructions}\n{input}"),
        None => input.to_owned(),
    };
    Json(json!({"object":"response.input_tokens","input_tokens":app.tokens(&text).await}))
        .into_response()
}

fn router(app: App) -> Router {
    Router::new()
        .route(
            "/healthz",
            get(|| async { Json(json!({"status":"ok","ts":now().as_secs_f64()})) }),
        )
        .route(
            "/anthropic/api/hello",
            get(|| async { Json(json!({"status":"ok"})) }),
        )
        .route(
            "/v1/models",
            get(|State(app): State<App>| async move {
                Json(json!({"object":"list","data":[app.model().await]}))
            }),
        )
        .route(
            "/v1/models/{model}",
            get(|State(app): State<App>| async move { Json(app.model().await) }),
        )
        .route(
            "/v1beta/models",
            get(|State(app): State<App>| async move {
                let id = app.model_id().await;
                Json(json!({"models":[{
                    "name":format!("models/{id}"),"displayName":id,
                    "supportedGenerationMethods":["generateContent","streamGenerateContent"],
                }]}))
            }),
        )
        .route("/v1/messages/count_tokens", post(anthropic_count))
        .route("/anthropic/v1/messages/count_tokens", post(anthropic_count))
        .route("/v1/responses/input_tokens", post(responses_count))
        .fallback(|| async { (StatusCode::NOT_FOUND, Json(json!({"detail":"Not Found"}))) })
        .layer(middleware::from_fn_with_state(app.clone(), authorize))
        .with_state(app)
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("--version" | "-V") if args.len() == 1 => {
            println!("toki, version {}", env!("CARGO_PKG_VERSION"));
            return Ok(());
        }
        Some("serve") if args.len() == 1 => {}
        _ => return Err("Rust preview: use `toki-rust serve` or `toki-rust --version`".into()),
    }
    let backend = Url::parse(
        &env::var("TOKI_BACKEND_URL").unwrap_or_else(|_| "http://127.0.0.1:8080".into()),
    )?;
    if backend.scheme() != "http"
        || backend.host_str() != Some("127.0.0.1")
        || !backend.username().is_empty()
        || backend.password().is_some()
    {
        return Err("The Rust preview requires a numeric loopback HTTP backend".into());
    }
    let app = App {
        backend,
        client: Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(5))
            .redirect(reqwest::redirect::Policy::none())
            .build()?,
        key: env::var("TOKI_AUTH_TOKEN").ok().and_then(|v| valid_key(&v)),
        context: env::var("TOKI_MAX_CONTEXT_TOKENS")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&n| n > 0),
        started: now().as_secs(),
    };
    let port = env::var("PORT")
        .unwrap_or_else(|_| "8787".into())
        .parse::<u16>()?;
    let listener = tokio::net::TcpListener::bind((Ipv4Addr::LOCALHOST, port)).await?;
    axum::serve(listener, router(app))
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anthropic_text_skips_non_text_blocks_but_keeps_nested_tool_results() {
        let blocks = json!([
            {"type":"image"},
            {"type":"text","text":"café"},
            {"type":"tool_result","content":[{"type":"text","text":"🦀"}]},
            {"type":"text","text":""}
        ]);
        assert_eq!(anthropic_text(&blocks), "café\n🦀");
    }

    #[test]
    fn headers_do_not_treat_a_bare_authorization_value_as_a_key() {
        let mut headers = HeaderMap::new();
        headers.insert("authorization", "not-bearer".parse().unwrap());
        headers.insert("x-goog-api-key", " demo ".parse().unwrap());
        assert_eq!(presented(&headers).collect::<Vec<_>>(), ["demo"]);
        assert!(valid_key("change-me").is_none());
    }
}
