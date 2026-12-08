#!/usr/bin/env python3
"""Check the built site for the mistakes a static deploy can hide.

Run after ``scripts/build-site.py``.  This is deliberately independent of the
builder: it reads only ``dist/site`` and fails on a missing page, a reference
that escaped the build, duplicated ids, or a source file that should never be
public.
"""

from __future__ import annotations

import json
import re
import sys
from html import unescape
from pathlib import Path
from urllib.parse import urlsplit

DIST = Path(__file__).resolve().parents[1] / "dist" / "site"
REQUIRED = (
    "index.html",
    "404.html",
    "style.css",
    "theme.css",
    "fonts.css",
    "head.js",
    "app.js",
    "tui.js",
    "sitemap.xml",
    "robots.txt",
    "fonts/geist-latin.woff2",
    "fonts/geist-mono-latin.woff2",
    "docs/index.html",
    "docs/install.html",
    "docs/quickstart.html",
)
FORBIDDEN = (
    "server.py",
    "wishlist",
    "/data/",
    "fonts.googleapis.com",
    "fonts.gstatic.com",
)


def check_discovery(pages: dict[str, str], errors: list[str]) -> None:
    if not all((DIST / name).is_file() for name in ("sitemap.xml", "robots.txt", "index.html")):
        return
    locations = re.findall(r"<loc>([^<]+)</loc>", (DIST / "sitemap.xml").read_text(encoding="utf-8"))
    if not locations:
        errors.append("sitemap.xml: no <loc> entries")
        return
    root = urlsplit(locations[0])
    origin = f"{root.scheme}://{root.netloc}"
    document_urls = set()
    titles = set()
    descriptions = set()

    for rel, text in pages.items():
        if rel == "404.html":
            continue
        if rel == "index.html":
            route = "/"
        elif rel == "docs/index.html":
            route = "/docs/"
        else:
            route = "/" + rel.removesuffix(".html")
        canonical = origin + route
        document_urls.add(canonical)
        for label, pattern, expected in (
            ("canonical", r'<link rel="canonical" href="([^"]+)">', canonical),
            ("og:url", r'<meta property="og:url" content="([^"]+)">', canonical),
            ("og:image", r'<meta property="og:image" content="([^"]+)">', origin + "/img/toki-bear.jpg"),
        ):
            if re.findall(pattern, text) != [expected]:
                errors.append(f"{rel}: {label} must be {expected}")

        for label, pattern, seen in (
            ("title", r"<title>([^<]+)</title>", titles),
            ("description", r'<meta name="description" content="([^"]+)">', descriptions),
        ):
            matches = re.findall(pattern, text)
            value = unescape(matches[0]).strip() if len(matches) == 1 else ""
            if not value or value in seen:
                errors.append(f"{rel}: missing or duplicate {label}")
            seen.add(value)

        if rel.startswith("docs/"):
            if len(re.findall(r"<h1(?:\s|>)", text)) != 1 or 'class="doc-lead"' not in text:
                errors.append(f"{rel}: expected one H1 and a static introduction")
            if text.count('itemtype="https://schema.org/BreadcrumbList"') != 1:
                errors.append(f"{rel}: missing visible breadcrumb markup")

    if len(locations) != len(document_urls) or set(locations) != document_urls:
        errors.append("sitemap.xml: expected exactly one entry for every canonical page")
    robots = (DIST / "robots.txt").read_text(encoding="utf-8")
    if re.findall(r"(?m)^Sitemap: (.+)$", robots) != [origin + "/sitemap.xml"]:
        errors.append("robots.txt: expected the canonical sitemap URL")

    raw = re.findall(r'<script type="application/ld\+json">([^<]*)</script>', pages["index.html"])
    try:
        data = json.loads(raw[0]) if len(raw) == 1 else None
        if not isinstance(data, dict) or (
            data.get("@context"), data.get("@type"), data.get("url"), data.get("name")
        ) != ("https://schema.org", "WebSite", origin + "/", "Toki Recur"):
            raise ValueError
    except ValueError:
        errors.append("index.html: invalid or missing WebSite structured data")


def main() -> int:
    if not DIST.is_dir():
        print(f"error: {DIST} does not exist; run scripts/build-site.py first", file=sys.stderr)
        return 2

    errors: list[str] = []

    for name in REQUIRED:
        if not (DIST / name).is_file():
            errors.append(f"missing required file: {name}")

    for path in DIST.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(DIST).as_posix()
        if path.suffix.lower() in {".html", ".css", ".js", ".txt", ".xml"}:
            text = path.read_text(encoding="utf-8", errors="replace")
            for bad in FORBIDDEN:
                if bad in text:
                    errors.append(f"{rel}: contains forbidden text {bad!r}")

    pages = {page.relative_to(DIST).as_posix(): page.read_text(encoding="utf-8")
             for page in sorted(DIST.rglob("*.html"))}
    total_ids = 0
    for rel, text in pages.items():
        if '<html lang="en">' not in text:
            errors.append(f"{rel}: missing <html lang=\"en\">")
        executable = re.sub(r'<script type="application/ld\+json">[^<]*</script>', "", text)
        if "<script>" in executable or re.search(r"<script\s+[^>]*>[^<]", executable):
            errors.append(f"{rel}: has an inline script (CSP blocks it)")

        page_ids: set[str] = set()
        for match in re.finditer(r'\bid="([^"]+)"', text):
            value = match.group(1)
            if value in page_ids:
                errors.append(f"{rel}: duplicate id {value!r}")
            page_ids.add(value)
            total_ids += 1

        if rel.startswith("docs/"):
            for anchor in re.findall(r'href="#([^"]+)"', text):
                if anchor not in page_ids:
                    errors.append(f"{rel}: missing fragment target #{anchor}")

        for match in re.finditer(r'(?:href|src)="(/(?!/)[^"]*)"', text):
            raw = match.group(1).split("#", 1)[0].split("?", 1)[0]
            target = DIST / raw.lstrip("/")
            if raw.endswith("/"):
                target = target / "index.html"
            if target.is_dir():
                target = target / "index.html"
            if not target.exists() and not target.suffix:
                target = target.with_suffix(".html")
            if not target.exists():
                errors.append(f"{rel}: broken local reference {match.group(1)}")

    check_discovery(pages, errors)

    if errors:
        print("site build check failed:", file=sys.stderr)
        for error in errors:
            print(f"  {error}", file=sys.stderr)
        return 1

    print(f"site build check ok: {len(pages)} pages, {total_ids} ids")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
