/* Fluid cursor for the landing page.
 *
 * A vanilla-JS port of the react-bits SplashCursor component
 * (https://reactbits.dev/). The site has no React build step, so the WebGL2
 * fluid simulation is kept as-is and only the React lifecycle was replaced:
 * refs -> local variables, useEffect -> initSplashCursor(), and the context
 * restore counter -> a restart() call from the webglcontextrestored handler.
 *
 * The canvas never takes pointer events. It stays idle (no rAF, blank
 * framebuffer) after the dye has faded, and it is not started at all for
 * reduced-motion users or touch-only devices.
 */
(function () {
  'use strict';

  var QUALITY = {
    low: { sim: 64, dye: 512, iterations: 10 },
    medium: { sim: 96, dye: 1024, iterations: 16 },
    high: { sim: 128, dye: 1440, iterations: 20 }
  };
  var BLOOM_RESOLUTION = 256;
  var BLOOM_ITERATIONS = 4;
  var BLOOM_THRESHOLD = 0.3;
  var BLOOM_KNEE = 0.7;
  var ROOT = 'splash-cursor';
  var CANVAS = 'splash-cursor__canvas';

  var VERTEX = `#version 300 es
precision highp float;
in vec2 aPosition;
uniform vec2 texelSize;
out vec2 vUv;
out vec2 vL;
out vec2 vR;
out vec2 vT;
out vec2 vB;
void main() {
  vUv = aPosition * 0.5 + 0.5;
  vL = vUv - vec2(texelSize.x, 0.0);
  vR = vUv + vec2(texelSize.x, 0.0);
  vT = vUv + vec2(0.0, texelSize.y);
  vB = vUv - vec2(0.0, texelSize.y);
  gl_Position = vec4(aPosition, 0.0, 1.0);
}`;

  var HEADER = `#version 300 es
precision highp float;
precision highp sampler2D;
in vec2 vUv;
in vec2 vL;
in vec2 vR;
in vec2 vT;
in vec2 vB;
out vec4 outColor;
`;

  var SHADERS = {
    copy: `uniform sampler2D uTexture;
void main() {
  outColor = texture(uTexture, vUv);
}`,
    clear: `uniform sampler2D uTexture;
uniform float value;
void main() {
  outColor = value * texture(uTexture, vUv);
}`,
    splat: `uniform sampler2D uTarget;
uniform float aspectRatio;
uniform vec3 color;
uniform vec2 pointA;
uniform vec2 pointB;
uniform float radius;
void main() {
  vec2 scale = vec2(aspectRatio, 1.0);
  vec2 pa = (vUv - pointA) * scale;
  vec2 ba = (pointB - pointA) * scale;
  float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-9), 0.0, 1.0);
  vec2 d = pa - ba * h;
  vec3 base = texture(uTarget, vUv).xyz;
  outColor = vec4(base + exp(-dot(d, d) / radius) * color, 1.0);
}`,
    burst: `uniform sampler2D uTarget;
uniform float aspectRatio;
uniform vec2 point;
uniform float radius;
uniform float strength;
uniform float seed;
void main() {
  vec2 d = (vUv - point) * vec2(aspectRatio, 1.0);
  float distance = length(d);
  vec2 direction = d / max(distance, 0.00001);
  float angle = atan(d.y, d.x);
  float petals = 0.78 + 0.22 * sin(angle * 5.0 + seed) * sin(angle * 3.0 - seed * 1.7);
  vec2 twist = vec2(-direction.y, direction.x) * 0.3 * sin(angle * 4.0 + seed * 2.3);
  float falloff = exp(-dot(d, d) / radius) * distance / sqrt(radius);
  outColor = vec4(texture(uTarget, vUv).xy + (direction * petals + twist) * falloff * strength, 0.0, 1.0);
}`,
    crown: `uniform sampler2D uTarget;
uniform float aspectRatio;
uniform vec2 point;
uniform float radius;
uniform vec3 colorA;
uniform vec3 colorB;
uniform float seed;
void main() {
  vec2 d = (vUv - point) * vec2(aspectRatio, 1.0);
  vec3 ink = exp(-dot(d, d) / (radius * 0.45)) * colorA;
  for (int i = 0; i < 7; i++) {
    float index = float(i);
    float angle = seed + index * 0.8975979 + sin(seed * 3.0 + index * 1.9) * 0.35;
    float reach = sqrt(radius) * (0.75 + 0.45 * fract(sin(seed * 7.1 + index * 3.7) * 43.7));
    float drop = radius * (0.08 + 0.12 * fract(sin(seed * 2.9 + index * 5.3) * 31.9));
    vec2 q = d - vec2(cos(angle), sin(angle)) * reach;
    ink += exp(-dot(q, q) / drop) * mix(colorA, colorB, fract(index * 0.37 + 0.2));
  }
  outColor = vec4(texture(uTarget, vUv).xyz + ink, 1.0);
}`,
    advection: `uniform sampler2D uVelocity;
uniform sampler2D uSource;
uniform vec2 texelSize;
uniform float dt;
uniform float dissipation;
void main() {
  vec2 coord = vUv - dt * texture(uVelocity, vUv).xy * texelSize;
  outColor = texture(uSource, coord) / (1.0 + dissipation * dt);
}`,
    divergence: `uniform sampler2D uVelocity;
void main() {
  float L = texture(uVelocity, vL).x;
  float R = texture(uVelocity, vR).x;
  float T = texture(uVelocity, vT).y;
  float B = texture(uVelocity, vB).y;
  vec2 C = texture(uVelocity, vUv).xy;
  if (vL.x < 0.0) L = -C.x;
  if (vR.x > 1.0) R = -C.x;
  if (vT.y > 1.0) T = -C.y;
  if (vB.y < 0.0) B = -C.y;
  outColor = vec4(0.5 * (R - L + T - B), 0.0, 0.0, 1.0);
}`,
    curl: `uniform sampler2D uVelocity;
void main() {
  float L = texture(uVelocity, vL).y;
  float R = texture(uVelocity, vR).y;
  float T = texture(uVelocity, vT).x;
  float B = texture(uVelocity, vB).x;
  outColor = vec4(0.5 * (R - L - T + B), 0.0, 0.0, 1.0);
}`,
    vorticity: `uniform sampler2D uVelocity;
uniform sampler2D uCurl;
uniform float curl;
uniform float dt;
void main() {
  float L = texture(uCurl, vL).x;
  float R = texture(uCurl, vR).x;
  float T = texture(uCurl, vT).x;
  float B = texture(uCurl, vB).x;
  float C = texture(uCurl, vUv).x;
  vec2 force = 0.5 * vec2(abs(T) - abs(B), abs(R) - abs(L));
  force /= length(force) + 0.0001;
  force *= curl * C;
  force.y *= -1.0;
  vec2 velocity = texture(uVelocity, vUv).xy + force * dt;
  outColor = vec4(clamp(velocity, -1000.0, 1000.0), 0.0, 1.0);
}`,
    pressure: `uniform sampler2D uPressure;
uniform sampler2D uDivergence;
void main() {
  float L = texture(uPressure, vL).x;
  float R = texture(uPressure, vR).x;
  float T = texture(uPressure, vT).x;
  float B = texture(uPressure, vB).x;
  float divergence = texture(uDivergence, vUv).x;
  outColor = vec4((L + R + B + T - divergence) * 0.25, 0.0, 0.0, 1.0);
}`,
    gradient: `uniform sampler2D uPressure;
uniform sampler2D uVelocity;
void main() {
  float L = texture(uPressure, vL).x;
  float R = texture(uPressure, vR).x;
  float T = texture(uPressure, vT).x;
  float B = texture(uPressure, vB).x;
  vec2 velocity = texture(uVelocity, vUv).xy - vec2(R - L, T - B);
  outColor = vec4(velocity, 0.0, 1.0);
}`,
    prefilter: `uniform sampler2D uTexture;
uniform vec3 curve;
uniform float threshold;
void main() {
  vec3 c = texture(uTexture, vUv).rgb;
  float br = max(c.r, max(c.g, c.b));
  float rq = clamp(br - curve.x, 0.0, curve.y);
  rq = curve.z * rq * rq;
  c *= max(rq, br - threshold) / max(br, 0.0001);
  outColor = vec4(c, 0.0);
}`,
    blur: `uniform sampler2D uTexture;
uniform float intensity;
void main() {
  vec4 sum = texture(uTexture, vL) + texture(uTexture, vR) + texture(uTexture, vT) + texture(uTexture, vB);
  outColor = sum * 0.25 * intensity;
}`,
    display: `uniform sampler2D uTexture;
uniform sampler2D uBloom;
uniform vec2 texelSize;
uniform float shading;
uniform float bloom;
uniform float light;
float hash(vec2 p) {
  vec3 q = fract(vec3(p.xyx) * 0.1031);
  q += dot(q, q.yzx + 33.33);
  return fract((q.x + q.y) * q.z);
}
void main() {
  vec3 c = texture(uTexture, vUv).rgb;
  if (shading > 0.0) {
    float dx = length(texture(uTexture, vR).rgb) - length(texture(uTexture, vL).rgb);
    float dy = length(texture(uTexture, vT).rgb) - length(texture(uTexture, vB).rgb);
    vec3 n = normalize(vec3(dx, dy, length(texelSize)));
    c *= mix(1.0, clamp(n.z + 0.7, 0.7, 1.0), shading);
  }
  if (bloom > 0.0) {
    c += max(texture(uBloom, vUv).rgb, 0.0) * bloom;
  }
  c = max(c, 0.0);
  float peak = max(c.r, max(c.g, c.b));
  float grain = (hash(gl_FragCoord.xy) - 0.5) / 255.0 * smoothstep(0.0, 0.03, peak);
  if (light > 0.5) {
    vec3 transmit = exp(-2.4 * c);
    float low = min(transmit.r, min(transmit.g, transmit.b));
    float alpha = clamp(1.0 - low + grain, 0.0, 1.0);
    outColor = vec4(min(transmit - low, vec3(alpha)), alpha);
  } else {
    c = max(c + grain, 0.0);
    float alpha = clamp(max(c.r, max(c.g, c.b)), 0.0, 1.0);
    outColor = vec4(min(c, vec3(alpha)), alpha);
  }
}`
  };

  var clamp = function (value, min, max) {
    return Math.min(max, Math.max(min, value));
  };

  var parseColor = function (value) {
    var hex = String(value).replace('#', '').trim();
    if (hex.length === 3) hex = hex.split('').map(function (c) { return c + c; }).join('');
    var number = parseInt(hex.slice(0, 6), 16);
    if (Number.isNaN(number)) return [1, 1, 1];
    return [((number >> 16) & 255) / 255, ((number >> 8) & 255) / 255, (number & 255) / 255];
  };

  var hsv = function (h, s, v) {
    var i = Math.floor(h * 6);
    var f = h * 6 - i;
    var p = v * (1 - s);
    var q = v * (1 - f * s);
    var t = v * (1 - (1 - f) * s);
    var sector = ((i % 6) + 6) % 6;
    if (sector === 0) return [v, t, p];
    if (sector === 1) return [q, v, p];
    if (sector === 2) return [p, v, t];
    if (sector === 3) return [p, q, v];
    if (sector === 4) return [t, p, v];
    return [v, p, q];
  };

  var DEFAULTS = {
    colors: ['#4f8cff', '#2dd4bf', '#ffd166'],
    rainbow: false,
    colorSpeed: 1,
    intensity: 1,
    size: 1,
    force: 1,
    swirl: 3,
    trail: 1,
    momentum: 1,
    shading: 1,
    glow: 0,
    quality: 'high',
    clickSplash: true,
    intro: true,
    contained: false,
    theme: 'dark',
    zIndex: 50,
    className: ''
  };

  function initSplashCursor(options) {
    var opts = Object.assign({}, DEFAULTS, options || {});
    var settings = {
      palette: (Array.isArray(opts.colors) && opts.colors.length ? opts.colors : ['#ffffff']).map(parseColor),
      rainbow: opts.rainbow,
      colorSpeed: Math.max(0, opts.colorSpeed),
      intensity: Math.max(0, opts.intensity),
      size: Math.max(0.05, opts.size),
      force: Math.max(0, opts.force),
      swirl: Math.max(0, opts.swirl),
      trail: Math.max(0.05, opts.trail),
      momentum: Math.max(0.05, opts.momentum),
      shading: clamp(opts.shading, 0, 1),
      glow: clamp(opts.glow, 0, 1),
      quality: QUALITY[opts.quality] ? opts.quality : 'high',
      clickSplash: opts.clickSplash,
      contained: opts.contained,
      intro: opts.intro,
      light: opts.theme === 'light'
    };

    var root = document.createElement('div');
    root.className = [ROOT, opts.className].filter(Boolean).join(' ');
    root.style.zIndex = String(opts.zIndex);
    root.setAttribute('aria-hidden', 'true');
    if (opts.contained) root.setAttribute('data-contained', '');
    var canvas = document.createElement('canvas');
    canvas.className = CANVAS;
    root.appendChild(canvas);
    document.body.appendChild(root);

    var disposed = false;
    var cleanupFns = [];
    var restoreTimer = 0;

    function start() {
      disposed = false;
      var parent = root.parentElement;
      if (settings.contained && parent && getComputedStyle(parent).position === 'static') {
        var previous = parent.style.position;
        parent.style.position = 'relative';
        cleanupFns.push(function () { parent.style.position = previous; });
      }

      var gl = canvas.getContext('webgl2', {
        alpha: true,
        premultipliedAlpha: true,
        antialias: false,
        depth: false,
        stencil: false,
        preserveDrawingBuffer: false
      });
      if (!gl) return function () {};
      gl.getExtension('EXT_color_buffer_float');
      gl.getExtension('EXT_color_buffer_half_float');
      var parallel = gl.getExtension('KHR_parallel_shader_compile');

      var renderable = function (internal, format) {
        var texture = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, texture);
        gl.texImage2D(gl.TEXTURE_2D, 0, internal, 4, 4, 0, format, gl.HALF_FLOAT, null);
        var fbo = gl.createFramebuffer();
        gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);
        var complete = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        gl.deleteFramebuffer(fbo);
        gl.deleteTexture(texture);
        return complete;
      };
      var rgba = { internal: gl.RGBA16F, format: gl.RGBA };
      if (!renderable(rgba.internal, rgba.format)) return function () {};
      var rg = renderable(gl.RG16F, gl.RG) ? { internal: gl.RG16F, format: gl.RG } : rgba;
      var r = renderable(gl.R16F, gl.RED) ? { internal: gl.R16F, format: gl.RED } : rg;

      var compile = function (type, source) {
        var shader = gl.createShader(type);
        gl.shaderSource(shader, source);
        gl.compileShader(shader);
        return shader;
      };
      var vertex = compile(gl.VERTEX_SHADER, VERTEX);
      var programs = {};
      Object.keys(SHADERS).forEach(function (name) {
        var fragment = compile(gl.FRAGMENT_SHADER, HEADER + SHADERS[name]);
        var program = gl.createProgram();
        gl.attachShader(program, vertex);
        gl.attachShader(program, fragment);
        gl.bindAttribLocation(program, 0, 'aPosition');
        gl.linkProgram(program);
        gl.deleteShader(fragment);
        programs[name] = { program: program, uniforms: {} };
      });
      gl.deleteShader(vertex);

      var ready = false;
      var broken = false;
      var complete = function () {
        return !parallel || Object.keys(programs).every(function (name) {
          return gl.getProgramParameter(programs[name].program, parallel.COMPLETION_STATUS_KHR);
        });
      };
      var finish = function () {
        if (!complete()) return false;
        Object.keys(programs).forEach(function (name) {
          var item = programs[name];
          if (!gl.getProgramParameter(item.program, gl.LINK_STATUS)) broken = true;
          var count = gl.getProgramParameter(item.program, gl.ACTIVE_UNIFORMS);
          for (var i = 0; i < count; i++) {
            var info = gl.getActiveUniform(item.program, i);
            if (info) item.uniforms[info.name] = gl.getUniformLocation(item.program, info.name);
          }
        });
        ready = true;
        return true;
      };

      var buffer = gl.createBuffer();
      var vao = gl.createVertexArray();
      gl.bindVertexArray(vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

      var targets = new Set();
      var lost = false;
      var retire = function () {
        if (gl.isContextLost()) return;
        if (!ready && !complete()) {
          requestAnimationFrame(retire);
          return;
        }
        Object.keys(programs).forEach(function (name) { gl.deleteProgram(programs[name].program); });
      };
      var release = function () {
        if (gl.isContextLost()) return;
        targets.forEach(function (target) {
          gl.deleteFramebuffer(target.fbo);
          gl.deleteTexture(target.texture);
        });
        targets.clear();
        retire();
        gl.deleteBuffer(buffer);
        gl.deleteVertexArray(vao);
      };

      if (!parallel) finish();
      if (broken) {
        release();
        return function () {};
      }

      var use = function (name) {
        var item = programs[name];
        gl.useProgram(item.program);
        return item.uniforms;
      };
      var blit = function (target) {
        if (target) {
          gl.viewport(0, 0, target.width, target.height);
          gl.bindFramebuffer(gl.FRAMEBUFFER, target.fbo);
        } else {
          gl.viewport(0, 0, gl.drawingBufferWidth, gl.drawingBufferHeight);
          gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        }
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      };
      var createTarget = function (width, height, format, filter) {
        gl.activeTexture(gl.TEXTURE0);
        var texture = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, texture);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.texImage2D(gl.TEXTURE_2D, 0, format.internal, width, height, 0, format.format, gl.HALF_FLOAT, null);
        var fbo = gl.createFramebuffer();
        gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);
        gl.viewport(0, 0, width, height);
        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT);
        var target = {
          texture: texture,
          fbo: fbo,
          width: width,
          height: height,
          texelX: 1 / width,
          texelY: 1 / height,
          attach: function (unit) {
            gl.activeTexture(gl.TEXTURE0 + unit);
            gl.bindTexture(gl.TEXTURE_2D, texture);
            return unit;
          }
        };
        targets.add(target);
        return target;
      };
      var destroyTarget = function (target) {
        if (!target) return;
        gl.deleteFramebuffer(target.fbo);
        gl.deleteTexture(target.texture);
        targets.delete(target);
      };
      var reshape = function (target, width, height, format) {
        gl.bindTexture(gl.TEXTURE_2D, target.texture);
        gl.texImage2D(gl.TEXTURE_2D, 0, format.internal, width, height, 0, format.format, gl.HALF_FLOAT, null);
        target.width = width;
        target.height = height;
        target.texelX = 1 / width;
        target.texelY = 1 / height;
      };
      var createDouble = function (width, height, format, filter) {
        var pair = {
          read: createTarget(width, height, format, filter),
          write: createTarget(width, height, format, filter),
          width: width,
          height: height,
          texelX: 1 / width,
          texelY: 1 / height,
          swap: function () {
            var current = pair.read;
            pair.read = pair.write;
            pair.write = current;
          }
        };
        return pair;
      };
      var resizeDouble = function (pair, width, height, format, filter, keep) {
        if (keep) {
          var next = createTarget(width, height, format, filter);
          var u = use('copy');
          gl.uniform1i(u.uTexture, pair.read.attach(0));
          blit(next);
          destroyTarget(pair.read);
          pair.read = next;
        } else {
          reshape(pair.read, width, height, format);
        }
        reshape(pair.write, width, height, format);
        pair.width = width;
        pair.height = height;
        pair.texelX = 1 / width;
        pair.texelY = 1 / height;
      };
      var resolution = function (base) {
        var width = gl.drawingBufferWidth;
        var height = gl.drawingBufferHeight;
        var aspect = Math.max(width, height) / Math.max(1, Math.min(width, height));
        var shortSide = Math.round(base);
        var longSide = Math.round(base * aspect);
        return width > height ? { width: longSide, height: shortSide } : { width: shortSide, height: longSide };
      };
      var fit = function () {
        var ratio = Math.min(window.devicePixelRatio || 1, 2);
        var width = Math.max(1, Math.floor(canvas.clientWidth * ratio));
        var height = Math.max(1, Math.floor(canvas.clientHeight * ratio));
        if (canvas.width === width && canvas.height === height) return;
        canvas.width = width;
        canvas.height = height;
      };
      var sizes = function () {
        var q = QUALITY[settings.quality];
        var shortSide = Math.min(gl.drawingBufferWidth, gl.drawingBufferHeight);
        return { sim: resolution(q.sim), ink: resolution(Math.max(q.sim, Math.min(q.dye, shortSide))) };
      };

      fit();
      var initial = sizes();
      var dye = createDouble(initial.ink.width, initial.ink.height, rgba, gl.LINEAR);
      var velocity = createDouble(initial.sim.width, initial.sim.height, rg, gl.LINEAR);
      var pressure = createDouble(initial.sim.width, initial.sim.height, r, gl.NEAREST);
      var divergence = createTarget(initial.sim.width, initial.sim.height, r, gl.NEAREST);
      var curl = createTarget(initial.sim.width, initial.sim.height, r, gl.NEAREST);
      var bloom = null;
      var bloomChain = [];
      var dropBloom = function () {
        destroyTarget(bloom);
        bloomChain.forEach(destroyTarget);
        bloom = null;
        bloomChain = [];
      };
      var ensureBloom = function () {
        if (bloom) return bloom;
        var size = resolution(BLOOM_RESOLUTION);
        var created = createTarget(size.width, size.height, rgba, gl.LINEAR);
        for (var i = 0; i < BLOOM_ITERATIONS; i++) {
          var width = size.width >> (i + 1);
          var height = size.height >> (i + 1);
          if (width < 2 || height < 2) break;
          bloomChain.push(createTarget(width, height, rgba, gl.LINEAR));
        }
        bloom = created;
        return created;
      };
      var resize = function () {
        fit();
        var next = sizes();
        if (dye.width !== next.ink.width || dye.height !== next.ink.height) {
          resizeDouble(dye, next.ink.width, next.ink.height, rgba, gl.LINEAR, true);
        }
        if (velocity.width !== next.sim.width || velocity.height !== next.sim.height) {
          resizeDouble(velocity, next.sim.width, next.sim.height, rg, gl.LINEAR, true);
          resizeDouble(pressure, next.sim.width, next.sim.height, r, gl.NEAREST, false);
          reshape(divergence, next.sim.width, next.sim.height, r);
          reshape(curl, next.sim.width, next.sim.height, r);
        }
        var glowSize = resolution(BLOOM_RESOLUTION);
        if (bloom && (bloom.width !== glowSize.width || bloom.height !== glowSize.height)) dropBloom();
      };

      var radiusFor = function (scale) {
        var aspect = canvas.width / canvas.height;
        return ((0.2 * settings.size * scale) / 100) * (aspect > 1 ? aspect : 1);
      };
      var splat = function (ax, ay, bx, by, vx, vy, color, radius) {
        var u = use('splat');
        gl.uniform1i(u.uTarget, velocity.read.attach(0));
        gl.uniform1f(u.aspectRatio, canvas.width / canvas.height);
        gl.uniform2f(u.pointA, ax, ay);
        gl.uniform2f(u.pointB, bx, by);
        gl.uniform3f(u.color, vx, vy, 0);
        gl.uniform1f(u.radius, radius);
        blit(velocity.write);
        velocity.swap();
        gl.uniform1i(u.uTarget, dye.read.attach(0));
        gl.uniform3f(u.color, color[0], color[1], color[2]);
        blit(dye.write);
        dye.swap();
      };
      var colorAt = function (offset, now) {
        var phase = (((offset + (now / 1000) * settings.colorSpeed * 0.6) % 1) + 1) % 1;
        if (settings.rainbow) return hsv(phase, 1, 1);
        var palette = settings.palette;
        if (palette.length === 1) return palette[0];
        var position = phase * palette.length;
        var from = palette[Math.floor(position) % palette.length];
        var to = palette[(Math.floor(position) + 1) % palette.length];
        var t = position - Math.floor(position);
        var blend = t * t * (3 - 2 * t);
        return [
          from[0] + (to[0] - from[0]) * blend,
          from[1] + (to[1] - from[1]) * blend,
          from[2] + (to[2] - from[2]) * blend
        ];
      };
      var inkFor = function (color, amount) {
        return color.map(function (channel) {
          return (settings.light ? 1 - channel : channel) * amount;
        });
      };
      var flush = function (pointer, dt, now) {
        var aspect = canvas.width / canvas.height;
        var length = Math.hypot((pointer.x - pointer.px) * aspect, pointer.y - pointer.py);
        if (length > 0.35) {
          pointer.px = pointer.x;
          pointer.py = pointer.y;
          return;
        }
        var dx = pointer.x - pointer.px;
        var dy = pointer.y - pointer.py;
        if (aspect < 1) dx *= aspect;
        else dy /= aspect;
        var radius = radiusFor(1);
        var spread = 1 + length / (1.77 * Math.sqrt(radius));
        var push = (6000 * settings.force) / Math.sqrt(spread);
        var amount = (0.15 * settings.intensity * Math.min(dt * 60, 1)) / Math.sqrt(spread);
        var color = inkFor(colorAt(pointer.offset, now), amount);
        splat(pointer.px, pointer.py, pointer.x, pointer.y, dx * push, dy * push, color, radius);
        pointer.px = pointer.x;
        pointer.py = pointer.y;
      };
      var burst = function (x, y, now) {
        var seed = Math.random() * Math.PI * 2;
        var aspect = canvas.width / canvas.height;
        var u = use('burst');
        gl.uniform1i(u.uTarget, velocity.read.attach(0));
        gl.uniform1f(u.aspectRatio, aspect);
        gl.uniform2f(u.point, x, y);
        gl.uniform1f(u.radius, radiusFor(3));
        gl.uniform1f(u.strength, 1100 * settings.force);
        gl.uniform1f(u.seed, seed);
        blit(velocity.write);
        velocity.swap();
        var offset = Math.random();
        var amount = 1.6 * settings.intensity;
        var first = inkFor(colorAt(offset, now), amount);
        var second = inkFor(colorAt(offset + 0.3, now), amount);
        u = use('crown');
        gl.uniform1i(u.uTarget, dye.read.attach(0));
        gl.uniform1f(u.aspectRatio, aspect);
        gl.uniform2f(u.point, x, y);
        gl.uniform1f(u.radius, radiusFor(1.6));
        gl.uniform3f(u.colorA, first[0], first[1], first[2]);
        gl.uniform3f(u.colorB, second[0], second[1], second[2]);
        gl.uniform1f(u.seed, seed);
        blit(dye.write);
        dye.swap();
      };
      var step = function (dt) {
        var iterations = QUALITY[settings.quality].iterations;
        gl.disable(gl.BLEND);
        var u = use('curl');
        gl.uniform2f(u.texelSize, velocity.texelX, velocity.texelY);
        gl.uniform1i(u.uVelocity, velocity.read.attach(0));
        blit(curl);
        u = use('vorticity');
        gl.uniform2f(u.texelSize, velocity.texelX, velocity.texelY);
        gl.uniform1i(u.uVelocity, velocity.read.attach(0));
        gl.uniform1i(u.uCurl, curl.attach(1));
        gl.uniform1f(u.curl, settings.swirl);
        gl.uniform1f(u.dt, dt);
        blit(velocity.write);
        velocity.swap();
        u = use('divergence');
        gl.uniform2f(u.texelSize, velocity.texelX, velocity.texelY);
        gl.uniform1i(u.uVelocity, velocity.read.attach(0));
        blit(divergence);
        u = use('clear');
        gl.uniform1i(u.uTexture, pressure.read.attach(0));
        gl.uniform1f(u.value, 0.1);
        blit(pressure.write);
        pressure.swap();
        u = use('pressure');
        gl.uniform2f(u.texelSize, velocity.texelX, velocity.texelY);
        gl.uniform1i(u.uDivergence, divergence.attach(0));
        for (var i = 0; i < iterations; i++) {
          gl.uniform1i(u.uPressure, pressure.read.attach(1));
          blit(pressure.write);
          pressure.swap();
        }
        u = use('gradient');
        gl.uniform2f(u.texelSize, velocity.texelX, velocity.texelY);
        gl.uniform1i(u.uPressure, pressure.read.attach(0));
        gl.uniform1i(u.uVelocity, velocity.read.attach(1));
        blit(velocity.write);
        velocity.swap();
        u = use('advection');
        gl.uniform2f(u.texelSize, velocity.texelX, velocity.texelY);
        gl.uniform1i(u.uVelocity, velocity.read.attach(0));
        gl.uniform1i(u.uSource, velocity.read.attach(0));
        gl.uniform1f(u.dt, dt);
        gl.uniform1f(u.dissipation, 2 / settings.momentum);
        blit(velocity.write);
        velocity.swap();
        gl.uniform1i(u.uVelocity, velocity.read.attach(0));
        gl.uniform1i(u.uSource, dye.read.attach(1));
        gl.uniform1f(u.dissipation, 3.5 / settings.trail);
        blit(dye.write);
        dye.swap();
      };
      var applyBloom = function (amount) {
        var base = ensureBloom();
        if (!bloomChain.length) return;
        gl.disable(gl.BLEND);
        var u = use('prefilter');
        var knee = BLOOM_THRESHOLD * BLOOM_KNEE + 0.0001;
        gl.uniform3f(u.curve, BLOOM_THRESHOLD - knee, knee * 2, 0.25 / knee);
        gl.uniform1f(u.threshold, BLOOM_THRESHOLD);
        gl.uniform1i(u.uTexture, dye.read.attach(0));
        blit(base);
        u = use('blur');
        gl.uniform1f(u.intensity, 1);
        var last = base;
        bloomChain.forEach(function (target) {
          gl.uniform2f(u.texelSize, last.texelX, last.texelY);
          gl.uniform1i(u.uTexture, last.attach(0));
          blit(target);
          last = target;
        });
        gl.blendFunc(gl.ONE, gl.ONE);
        gl.enable(gl.BLEND);
        for (var i = bloomChain.length - 2; i >= 0; i--) {
          var target = bloomChain[i];
          gl.uniform2f(u.texelSize, last.texelX, last.texelY);
          gl.uniform1i(u.uTexture, last.attach(0));
          blit(target);
          last = target;
        }
        gl.disable(gl.BLEND);
        gl.uniform1f(u.intensity, amount);
        gl.uniform2f(u.texelSize, last.texelX, last.texelY);
        gl.uniform1i(u.uTexture, last.attach(0));
        blit(base);
      };
      var render = function () {
        if (settings.glow > 0) applyBloom(2 * settings.glow);
        gl.disable(gl.BLEND);
        var u = use('display');
        gl.uniform2f(u.texelSize, 1 / gl.drawingBufferWidth, 1 / gl.drawingBufferHeight);
        gl.uniform1i(u.uTexture, dye.read.attach(0));
        gl.uniform1i(u.uBloom, (bloom || dye.read).attach(1));
        gl.uniform1f(u.shading, settings.shading);
        gl.uniform1f(u.bloom, settings.glow > 0 ? 1 : 0);
        gl.uniform1f(u.light, settings.light ? 1 : 0);
        blit(null);
      };
      var clearScreen = function () {
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        gl.viewport(0, 0, gl.drawingBufferWidth, gl.drawingBufferHeight);
        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT);
      };

      var pointers = new Map();
      var bursts = [];
      var reduced = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
      var introPointer = { x: 0, y: 0, px: 0, py: 0, ready: false, moved: false, offset: Math.random() };
      var introStart = settings.intro && !reduced ? performance.now() + 150 : -1;
      var raf = 0;
      var last = 0;
      var lastActivity = performance.now();

      var advanceIntro = function (now) {
        if (introStart < 0) return;
        var progress = (now - introStart) / 1100;
        if (progress < 0) return;
        var t = Math.min(progress, 1);
        var eased = t * t * (3 - 2 * t);
        var x = 0.2 + 0.6 * eased;
        var y = 0.5 + 0.12 * Math.sin(eased * Math.PI * 2);
        if (!introPointer.ready) {
          introPointer.x = introPointer.px = x;
          introPointer.y = introPointer.py = y;
          introPointer.ready = true;
        } else {
          introPointer.x = x;
          introPointer.y = y;
          introPointer.moved = true;
        }
        if (t >= 1) introStart = -1;
        lastActivity = now;
      };
      var hold = function () {
        var now = performance.now();
        if (introStart >= 0) introStart = now + 150;
        last = now;
        lastActivity = now;
        pointers.forEach(function (pointer) {
          pointer.px = pointer.x;
          pointer.py = pointer.y;
          pointer.moved = false;
        });
      };
      var frame = function (now) {
        raf = 0;
        if (disposed || lost) return;
        if (!ready) {
          if (gl.isContextLost()) return;
          if (!finish()) {
            hold();
            raf = requestAnimationFrame(frame);
            return;
          }
          if (broken) {
            cleanup();
            return;
          }
        }
        var dt = clamp((now - last) / 1000, 0, 1 / 60);
        last = now;
        resize();
        advanceIntro(now);
        if (introPointer.moved) {
          introPointer.moved = false;
          flush(introPointer, dt, now);
        }
        pointers.forEach(function (pointer) {
          if (!pointer.moved) return;
          pointer.moved = false;
          flush(pointer, dt, now);
        });
        bursts.splice(0).forEach(function (point) { burst(point.x, point.y, now); });
        step(dt);
        render();
        var quiet = (2.2 * settings.trail + 0.4) * 1000;
        if (introStart >= 0 || now - lastActivity < quiet) raf = requestAnimationFrame(frame);
        else clearScreen();
      };
      var wake = function () {
        lastActivity = performance.now();
        if (raf || disposed || lost) return;
        last = performance.now();
        raf = requestAnimationFrame(frame);
      };
      var locate = function (clientX, clientY) {
        var rect = canvas.getBoundingClientRect();
        if (!rect.width || !rect.height) return null;
        var x = (clientX - rect.left) / rect.width;
        var y = 1 - (clientY - rect.top) / rect.height;
        if (settings.contained && (x < 0 || x > 1 || y < 0 || y > 1)) return null;
        return { x: x, y: y };
      };
      var track = function (id, clientX, clientY) {
        var point = locate(clientX, clientY);
        var pointer = pointers.get(id);
        if (!point) {
          if (pointer) pointer.ready = false;
          return;
        }
        if (!pointer) {
          pointer = { x: 0, y: 0, px: 0, py: 0, ready: false, moved: false, offset: Math.random() };
          pointers.set(id, pointer);
        }
        if (!pointer.ready) {
          pointer.x = pointer.px = point.x;
          pointer.y = pointer.py = point.y;
          pointer.ready = true;
          return;
        }
        pointer.x = point.x;
        pointer.y = point.y;
        pointer.moved = true;
        wake();
      };
      var press = function (clientX, clientY) {
        if (!settings.clickSplash) return;
        var point = locate(clientX, clientY);
        if (!point) return;
        bursts.push(point);
        wake();
      };
      var onPointerMove = function (event) {
        if (event.pointerType !== 'touch') track('p' + event.pointerId, event.clientX, event.clientY);
      };
      var onPointerDown = function (event) {
        if (event.pointerType !== 'touch') press(event.clientX, event.clientY);
      };
      var onTouchStart = function (event) {
        Array.prototype.forEach.call(event.changedTouches, function (touch) {
          pointers.delete('t' + touch.identifier);
          track('t' + touch.identifier, touch.clientX, touch.clientY);
          press(touch.clientX, touch.clientY);
        });
      };
      var onTouchMove = function (event) {
        Array.prototype.forEach.call(event.changedTouches, function (touch) {
          track('t' + touch.identifier, touch.clientX, touch.clientY);
        });
      };
      var onTouchEnd = function (event) {
        Array.prototype.forEach.call(event.changedTouches, function (touch) {
          pointers.delete('t' + touch.identifier);
        });
      };
      var onLeave = function () {
        pointers.forEach(function (pointer) { pointer.ready = false; });
      };
      var onLost = function (event) {
        event.preventDefault();
        lost = true;
        cancelAnimationFrame(raf);
        raf = 0;
      };
      var onRestored = function () {
        if (restoreTimer) clearTimeout(restoreTimer);
        restoreTimer = setTimeout(function () {
          cleanup();
          start();
        }, 0);
      };

      window.addEventListener('pointermove', onPointerMove, { passive: true });
      window.addEventListener('pointerdown', onPointerDown, { passive: true });
      window.addEventListener('touchstart', onTouchStart, { passive: true });
      window.addEventListener('touchmove', onTouchMove, { passive: true });
      window.addEventListener('touchend', onTouchEnd, { passive: true });
      window.addEventListener('touchcancel', onTouchEnd, { passive: true });
      document.documentElement.addEventListener('pointerleave', onLeave);
      canvas.addEventListener('webglcontextlost', onLost);
      canvas.addEventListener('webglcontextrestored', onRestored);

      cleanup = function () {
        if (disposed) return;
        disposed = true;
        cancelAnimationFrame(raf);
        window.removeEventListener('pointermove', onPointerMove);
        window.removeEventListener('pointerdown', onPointerDown);
        window.removeEventListener('touchstart', onTouchStart);
        window.removeEventListener('touchmove', onTouchMove);
        window.removeEventListener('touchend', onTouchEnd);
        window.removeEventListener('touchcancel', onTouchEnd);
        document.documentElement.removeEventListener('pointerleave', onLeave);
        canvas.removeEventListener('webglcontextlost', onLost);
        canvas.removeEventListener('webglcontextrestored', onRestored);
        release();
      };

      if (ready) resize();
      if (introStart >= 0) wake();
      return cleanup;
    }

    var cleanup = function () {};
    cleanup = start();

    return function destroy() {
      if (restoreTimer) clearTimeout(restoreTimer);
      cleanup();
      while (cleanupFns.length) cleanupFns.pop()();
      if (root.parentNode) root.parentNode.removeChild(root);
    };
  }

  function bool(value, fallback) {
    if (value === undefined) return fallback;
    return value !== 'false' && value !== '0';
  }

  function number(value, fallback) {
    var parsed = parseFloat(value);
    return Number.isFinite(parsed) ? parsed : fallback;
  }

  function autoInit() {
    var script = document.querySelector('script[data-splash-cursor]');
    if (!script) return null;
    // Reduced motion and touch-only devices get a static page: a full GPU
    // fluid sim is not something to spring on someone who asked it to stop,
    // and phones do not have a cursor to trail.
    if (window.matchMedia) {
      if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return null;
      if (window.matchMedia('(pointer: coarse)').matches &&
          !window.matchMedia('(pointer: fine)').matches) return null;
    }
    var d = script.dataset;
    return initSplashCursor({
      rainbow: bool(d.rainbow, false),
      colorSpeed: number(d.colorSpeed, 1),
      intensity: number(d.intensity, 1),
      size: number(d.size, 1),
      force: number(d.force, 1),
      swirl: number(d.swirl, 3),
      trail: number(d.trail, 1),
      momentum: number(d.momentum, 1),
      shading: number(d.shading, 1),
      glow: number(d.glow, 0),
      quality: d.quality || 'high',
      clickSplash: bool(d.clickSplash, true),
      intro: bool(d.intro, true),
      contained: bool(d.contained, false),
      theme: d.theme || 'dark',
      zIndex: number(d.zIndex, 50)
    });
  }

  window.SplashCursor = initSplashCursor;
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', autoInit, { once: true });
  } else {
    autoInit();
  }
})();
