/* Liquid chrome hero effect.
 *
 * A vanilla-JS port of the react-bits LiquidChrome component fetched with
 * `npx shadcn@latest add @react-bits/LiquidChrome-TS-CSS`. The site has no
 * React build step, so the WebGL2 shaders and simulation are unchanged and
 * only the React lifecycle was replaced: refs -> local variables,
 * useEffect -> initLiquidChrome(), generation state -> restart().
 *
 * The container is placed in the page markup, so the effect stays inside
 * the hero instead of covering the copy. It is aria-hidden, never takes
 * pointer events, pauses while off-screen or in a hidden tab, and is not
 * created at all for reduced-motion or touch-only visitors.
 */
(function () {
  'use strict';

  var PIXEL_BUDGET = 2.4e6;
  var SIM_CELL = 4;
  var SIM_STEP = 1 / 120;

  var VERTEX = `#version 300 es
const vec2 corners[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
void main() {
  gl_Position = vec4(corners[gl_VertexID], 0.0, 1.0);
}`;

  var SIM = `#version 300 es
precision highp float;
uniform sampler2D uState;
uniform vec2 uSize;
uniform vec4 uStroke;
uniform vec2 uImpulse;
out vec4 fragColor;

float segment(vec2 p, vec2 a, vec2 b) {
  vec2 ab = b - a;
  float t = clamp(dot(p - a, ab) / max(dot(ab, ab), 1e-4), 0.0, 1.0);
  return length(p - a - ab * t);
}

void main() {
  vec2 texel = 1.0 / uSize;
  vec2 uv = gl_FragCoord.xy * texel;
  vec2 state = texture(uState, uv).rg;
  vec2 around =
    texture(uState, uv - vec2(texel.x, 0.0)).rg +
    texture(uState, uv + vec2(texel.x, 0.0)).rg +
    texture(uState, uv - vec2(0.0, texel.y)).rg +
    texture(uState, uv + vec2(0.0, texel.y)).rg -
    4.0 * state;
  float next = state.r + (state.r - state.g) * 0.982 + 0.3 * around.r + 0.08 * (around.r - around.g);
  next *= 0.998;
  if (uImpulse.x != 0.0) {
    float d = segment(gl_FragCoord.xy, uStroke.xy, uStroke.zw) / uImpulse.y;
    next += uImpulse.x * exp(-d * d);
  }
  fragColor = vec4(next, state.r, 0.0, 1.0);
}`;

  var SLOPE = `#version 300 es
precision highp float;
uniform sampler2D uState;
uniform vec2 uSize;
out vec4 fragColor;

void main() {
  vec2 texel = 1.0 / uSize;
  vec2 uv = gl_FragCoord.xy * texel;
  float left = texture(uState, uv - vec2(texel.x, 0.0)).r;
  float right = texture(uState, uv + vec2(texel.x, 0.0)).r;
  float down = texture(uState, uv - vec2(0.0, texel.y)).r;
  float up = texture(uState, uv + vec2(0.0, texel.y)).r;
  fragColor = vec4((right - left) * 0.5, (up - down) * 0.5, 0.0, 1.0);
}`;

  var CHROME = `#version 300 es
precision highp float;
uniform vec2 uResolution;
uniform float uUnit;
uniform float uTime;
uniform float uAmplitude;
uniform vec2 uFrequency;
uniform float uDetail;
uniform float uSharpness;
uniform float uDepth;
uniform float uPresence;
uniform vec3 uTint;
uniform vec2 uShift;
uniform float uRoughness;
uniform float uExposure;
uniform float uLight;
uniform sampler2D uSlope;
uniform vec2 uSlopeSize;
uniform float uRipple;
out vec4 fragColor;

vec2 slopeAt(vec2 uv) {
  vec2 st = uv * uSlopeSize - 0.5;
  vec2 i = floor(st);
  vec2 f = st - i;
  vec2 f2 = f * f;
  vec2 f3 = f2 * f;
  vec2 w0 = (-f3 + 3.0 * f2 - 3.0 * f + 1.0) / 6.0;
  vec2 w1 = (3.0 * f3 - 6.0 * f2 + 4.0) / 6.0;
  vec2 w2 = (-3.0 * f3 + 3.0 * f2 + 3.0 * f + 1.0) / 6.0;
  vec2 w3 = f3 / 6.0;
  vec2 g0 = w0 + w1;
  vec2 g1 = w2 + w3;
  vec2 h0 = (i - 0.5 + w1 / g0) / uSlopeSize;
  vec2 h1 = (i + 1.5 + w3 / g1) / uSlopeSize;
  vec2 a = texture(uSlope, vec2(h0.x, h0.y)).rg;
  vec2 b = texture(uSlope, vec2(h1.x, h0.y)).rg;
  vec2 c = texture(uSlope, vec2(h0.x, h1.y)).rg;
  vec2 d = texture(uSlope, vec2(h1.x, h1.y)).rg;
  return g0.y * (g0.x * a + g1.x * b) + g1.y * (g0.x * c + g1.x * d);
}

float lamp(vec2 p, vec2 center, vec2 size, float soft) {
  vec2 grown = size + soft;
  vec2 q = (p - center) / grown;
  q *= q;
  float d = sqrt(sqrt(dot(q, q)));
  float edge = soft / min(grown.x, grown.y);
  float shape = (1.0 - smoothstep(1.0 - edge, 1.0 + edge, d)) * (1.0 - 0.45 * d * d);
  return shape * size.x * size.y / (grown.x * grown.y);
}

vec3 studio(vec3 r, float blur) {
  vec2 p = r.xy / max(r.z + 1.0, 0.05);
  p += uShift * smoothstep(0.3, 1.0, length(p));
  float radius = length(p);
  float soft = 0.008 + blur;
  vec2 dir = p / max(radius, 1e-3);
  float key = lamp(p, vec2(-0.25, 0.42), vec2(0.3, 0.12), soft);
  float side = lamp(p, vec2(0.48, 0.12), vec2(0.06, 0.3), soft);
  float ground = lamp(p, vec2(-0.1, -0.55), vec2(0.45, 0.06), soft);
  float rise = smoothstep(-1.0, 1.0, dir.y);
  if (uLight > 0.5) {
    float edge = 0.008 + blur * 0.8;
    float lobe = smoothstep(0.15, 0.85, 0.5 + 0.5 * sin(atan(dir.y, dir.x) * 2.0 + 0.9));
    float tone = mix(2.4, 0.95, smoothstep(0.5 - edge, 1.0 + edge, radius));
    tone = mix(tone, 0.02, smoothstep(0.98 - edge, 1.12 + edge, radius));
    tone = mix(tone, mix(0.03, 0.3, lobe) * (0.8 + 0.4 * rise), smoothstep(1.15 - edge, 1.3 + edge, radius));
    float width = 0.035 + edge;
    tone += 2.4 * exp(-pow((radius - 1.4) / width, 2.0)) * min(1.0, 0.06 / width) * (0.6 + 0.4 * rise);
    return vec3(tone) * (1.0 - 0.5 * side) * (1.0 - 0.3 * ground) + 0.8 * key;
  }
  float width = 0.015 + soft * 2.0;
  float rim = exp(-abs(radius - 1.0) / width) * 0.031 / width * (0.8 + smoothstep(-0.5, 0.8, p.y));
  float band = 1.0 - 0.95 * smoothstep(1.04 - soft, 1.12 + soft, radius);
  float wall = smoothstep(1.25, 1.55, radius) * (0.6 + 0.4 * rise);
  float streak = smoothstep(0.2, 0.8, 0.5 + 0.5 * sin(atan(dir.y, dir.x) * 3.0 + 0.6));
  vec3 color = vec3(0.004, 0.004, 0.005) + 0.02 * smoothstep(-0.4, 0.6, p.y);
  color += vec3(1.0, 0.97, 0.94) * key * 4.0 + vec3(0.9, 0.95, 1.0) * side * 3.0 + ground * 1.2;
  color += vec3(1.0, 0.98, 0.95) * rim;
  color *= band;
  return color + vec3(mix(0.45, 1.8, streak)) * wall;
}

vec3 shade(vec2 slope, vec3 v, float blur, vec3 f0) {
  float steep = length(slope);
  slope *= 3.0 * tanh(steep / 3.0) / max(steep, 1e-6);
  vec3 n = normalize(vec3(-slope, 1.0));
  vec3 r = reflect(v, n);
  float facing = clamp(dot(n, -v), 0.0, 1.0);
  return studio(r, blur) * (f0 + (1.0 - f0) * pow(1.0 - facing, 5.0));
}

vec3 aces(vec3 x) {
  return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void main() {
  vec2 frag = gl_FragCoord.xy;
  vec2 uv = (2.0 * frag - uResolution) / uUnit;
  vec2 p = uv;
  vec2 rowX = vec2(1.0, 0.0);
  vec2 rowY = vec2(0.0, 1.0);
  float amplitude = uAmplitude * uPresence;
  for (float i = 1.0; i < 9.0; i++) {
    if (i > uDetail) break;
    float a = amplitude / i;
    float soften = exp(0.3 - 0.3 * i);
    float argX = i * uFrequency.x * p.y + uTime;
    p.x += a * cos(argX);
    rowX -= a * sin(argX) * i * uFrequency.x * soften * rowY;
    float argY = i * uFrequency.y * p.x + uTime;
    p.y += a * cos(argY);
    rowY -= a * sin(argY) * i * uFrequency.y * soften * rowX;
  }
  float phase = uTime - p.x - p.y;
  vec2 field = -(rowX + rowY);
  float density = max(length(field), 1e-3);
  vec2 across = field / density;
  float k = uSharpness;
  float sn = sin(phase);
  float cs = cos(phase);
  float th = tanh(k * sn);
  float bevel = (1.0 - th * th) / tanh(k);
  float fade = smoothstep(3.0, 9.0, 3.14159 * uUnit / density);
  float weight = uDepth * uPresence * fade;
  vec2 slope = k * cs * bevel * weight * across + slopeAt(frag / uResolution) * uRipple;
  vec2 sweep = -k * bevel * (sn + 2.0 * k * cs * cs * th) * weight * density * 2.0 / uUnit * across;
  vec2 stepX = dFdx(slope);
  vec2 stepY = dFdy(slope);
  vec2 crease = dot(stepX, stepX) > dot(stepY, stepY) ? stepX : stepY;
  if (dot(crease, crease) > dot(sweep, sweep)) sweep = crease;
  float bend = length(sweep);
  float alpha = smoothstep(0.0, 0.1, length(slope));
  vec3 f0 = mix(vec3(1.0), uTint, smoothstep(0.05, 0.6, length(slope))) * 0.92;
  vec3 v = normalize(vec3(uv * 0.08, -1.0));
  float blur = uRoughness * 0.35;
  vec3 light;
  if (bend < 0.01) {
    light = shade(slope, v, blur + bend * 0.5, f0);
  } else {
    light = vec3(0.0);
    for (float t = -0.375; t < 0.4; t += 0.25) {
      light += shade(slope + sweep * t, v, blur + bend * 0.15, f0);
    }
    light *= 0.25;
  }
  vec3 color = pow(aces(light * uExposure), vec3(1.0 / 2.2));
  float grain = fract(52.9829189 * fract(dot(frag, vec2(0.06711056, 0.00583715))));
  color += (grain - 0.5) / 255.0;
  fragColor = vec4(clamp(color, 0.0, 1.0) * alpha, alpha);
}`;

  var clamp = function (value, min, max) { return Math.min(max, Math.max(min, value)); };

  var parseColor = function (value) {
    var channels;
    if (Array.isArray(value)) {
      channels = [0, 1, 2].map(function (i) { return clamp(Number(value[i]) || 0, 0, 1); });
    } else {
      var text = String(value || '').trim();
      var hex = /^#?([0-9a-f]{3}|[0-9a-f]{6})$/i.exec(text);
      if (hex) {
        var full = hex[1].length === 3 ? hex[1].replace(/./g, function (d) { return d + d; }) : hex[1];
        channels = [0, 2, 4].map(function (i) { return parseInt(full.slice(i, i + 2), 16) / 255; });
      } else {
        var rgb = /^rgba?\(\s*([\d.]+)[\s,]+([\d.]+)[\s,]+([\d.]+)/i.exec(text);
        channels = rgb
          ? [rgb[1], rgb[2], rgb[3]].map(function (c) { return clamp(parseFloat(c) / 255, 0, 1); })
          : [1, 1, 1];
      }
    }
    return channels.map(function (channel) { return Math.pow(channel, 2.2); });
  };

  var compile = function (gl, type, source) {
    var shader = gl.createShader(type);
    if (!shader) return null;
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      console.error(gl.getShaderInfoLog(shader));
      gl.deleteShader(shader);
      return null;
    }
    return shader;
  };

  var link = function (gl, fragmentSource) {
    var vertex = compile(gl, gl.VERTEX_SHADER, VERTEX);
    var fragment = compile(gl, gl.FRAGMENT_SHADER, fragmentSource);
    var program = vertex && fragment ? gl.createProgram() : null;
    if (!vertex || !fragment || !program) {
      if (vertex) gl.deleteShader(vertex);
      if (fragment) gl.deleteShader(fragment);
      return null;
    }
    gl.attachShader(program, vertex);
    gl.attachShader(program, fragment);
    gl.linkProgram(program);
    gl.deleteShader(vertex);
    gl.deleteShader(fragment);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      console.error(gl.getProgramInfoLog(program));
      gl.deleteProgram(program);
      return null;
    }
    var uniforms = {};
    var count = gl.getProgramParameter(program, gl.ACTIVE_UNIFORMS);
    for (var index = 0; index < count; index++) {
      var info = gl.getActiveUniform(program, index);
      if (info) uniforms[info.name] = gl.getUniformLocation(program, info.name);
    }
    return { program: program, uniforms: uniforms };
  };

  var DEFAULTS = {
    color: '#ffd60f',
    speed: 0.2,
    amplitude: 0.3,
    frequencyX: 3,
    frequencyY: 3,
    detail: 4,
    thickness: 1,
    depth: 1,
    roughness: 0.3,
    exposure: 1,
    interactive: true,
    rippleStrength: 1,
    rippleSize: 1,
    tilt: 1,
    intro: true,
    lightMode: false,
    maxDevicePixelRatio: 2
  };

  function initLiquidChrome(container, options) {
    if (!container) return function () {};
    var opts = Object.assign({}, DEFAULTS, options || {});
    var canvas = container.querySelector('canvas');
    if (!canvas) return function () {};
    var settings = {
      tint: parseColor(opts.color),
      speed: Math.max(0, opts.speed),
      amplitude: clamp(opts.amplitude, 0, 2),
      frequency: [Math.max(0.1, opts.frequencyX), Math.max(0.1, opts.frequencyY)],
      detail: clamp(Math.round(opts.detail), 1, 8),
      thickness: clamp(opts.thickness, 0.25, 4),
      depth: Math.max(0, opts.depth),
      roughness: clamp(opts.roughness, 0, 1),
      exposure: Math.max(0, opts.exposure),
      interactive: opts.interactive,
      rippleStrength: Math.max(0, opts.rippleStrength),
      rippleSize: clamp(opts.rippleSize, 0.2, 4),
      tilt: Math.max(0, opts.tilt),
      intro: opts.intro,
      light: opts.lightMode,
      maxRatio: clamp(opts.maxDevicePixelRatio, 0.5, 3)
    };

    var restoreTimer = 0;
    var cleanup = function () {};

    function start() {
      var gl = canvas.getContext('webgl2', {
        alpha: true,
        premultipliedAlpha: true,
        antialias: false,
        depth: false,
        stencil: false,
        powerPreference: 'high-performance'
      });
      var chrome = gl ? link(gl, CHROME) : null;
      if (!gl || !chrome) return function () {};
      var fluid = Boolean(gl.getExtension('EXT_color_buffer_float'));
      var sim = fluid ? link(gl, SIM) : null;
      var slope = fluid ? link(gl, SLOPE) : null;

      var reduced = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
      var vao = gl.createVertexArray();
      var grid = { width: 1, height: 1 };
      var targets = [];
      var slopeTarget = null;
      var current = 0;
      var unit = 1;
      var pointer = { x: 0, y: 0, inside: false, ready: false, nx: 0, ny: 0 };
      var view = { yaw: 0, pitch: 0, vyaw: 0, vpitch: 0 };
      var strokes = [];
      var time = Math.random() * 40;
      var presence = settings.intro && !reduced ? 0 : 1;
      var energy = 0;
      var accumulator = 0;
      var raf = 0;
      var last = 0;
      var visible = true;
      var pageVisible = document.visibilityState !== 'hidden';
      var lost = false;
      var disposed = false;

      var makeTarget = function (width, height) {
        var texture = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, texture);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RG16F, width, height, 0, gl.RG, gl.HALF_FLOAT, null);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        var framebuffer = gl.createFramebuffer();
        gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);
        gl.clearColor(0, 0, 0, 1);
        gl.clear(gl.COLOR_BUFFER_BIT);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        return { texture: texture, framebuffer: framebuffer };
      };
      var dropTarget = function (target) {
        if (!target) return;
        gl.deleteTexture(target.texture);
        gl.deleteFramebuffer(target.framebuffer);
      };
      var resize = function () {
        var rect = container.getBoundingClientRect();
        var cssWidth = Math.max(1, rect.width);
        var cssHeight = Math.max(1, rect.height);
        var ratio = Math.min(
          window.devicePixelRatio || 1,
          settings.maxRatio,
          Math.sqrt(PIXEL_BUDGET / (cssWidth * cssHeight))
        );
        var width = Math.max(1, Math.round(cssWidth * ratio));
        var height = Math.max(1, Math.round(cssHeight * ratio));
        if (canvas.width !== width || canvas.height !== height) {
          canvas.width = width;
          canvas.height = height;
        }
        unit = Math.min(width, height);
        if (!fluid || !sim || !slope) return;
        var gridWidth = clamp(Math.round(cssWidth / SIM_CELL), 16, 512);
        var gridHeight = clamp(Math.round(cssHeight / SIM_CELL), 16, 512);
        if (gridWidth === grid.width && gridHeight === grid.height && targets.length) return;
        targets.forEach(dropTarget);
        targets.length = 0;
        dropTarget(slopeTarget);
        grid.width = gridWidth;
        grid.height = gridHeight;
        targets.push(makeTarget(gridWidth, gridHeight), makeTarget(gridWidth, gridHeight));
        slopeTarget = makeTarget(gridWidth, gridHeight);
      };
      var simulate = function (steps) {
        if (!sim || !slope || !slopeTarget) return;
        gl.useProgram(sim.program);
        gl.viewport(0, 0, grid.width, grid.height);
        gl.uniform2f(sim.uniforms.uSize, grid.width, grid.height);
        gl.activeTexture(gl.TEXTURE0);
        gl.uniform1i(sim.uniforms.uState, 0);
        for (var step = 0; step < steps; step++) {
          var stroke = step === 0 ? strokes.shift() : null;
          if (stroke) {
            gl.uniform4f(sim.uniforms.uStroke, stroke.ax, stroke.ay, stroke.bx, stroke.by);
            gl.uniform2f(sim.uniforms.uImpulse, stroke.strength, stroke.radius);
          } else {
            gl.uniform2f(sim.uniforms.uImpulse, 0, 1);
          }
          var source = targets[current];
          var destination = targets[1 - current];
          gl.bindTexture(gl.TEXTURE_2D, source.texture);
          gl.bindFramebuffer(gl.FRAMEBUFFER, destination.framebuffer);
          gl.drawArrays(gl.TRIANGLES, 0, 3);
          current = 1 - current;
        }
        gl.useProgram(slope.program);
        gl.uniform2f(slope.uniforms.uSize, grid.width, grid.height);
        gl.uniform1i(slope.uniforms.uState, 0);
        gl.bindTexture(gl.TEXTURE_2D, targets[current].texture);
        gl.bindFramebuffer(gl.FRAMEBUFFER, slopeTarget.framebuffer);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
      };
      var render = function () {
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        gl.viewport(0, 0, canvas.width, canvas.height);
        var u = chrome.uniforms;
        gl.useProgram(chrome.program);
        gl.uniform2f(u.uResolution, canvas.width, canvas.height);
        gl.uniform1f(u.uUnit, unit);
        gl.uniform1f(u.uTime, time);
        gl.uniform1f(u.uAmplitude, settings.amplitude);
        gl.uniform2f(u.uFrequency, settings.frequency[0], settings.frequency[1]);
        gl.uniform1f(u.uDepth, settings.depth);
        gl.uniform1f(u.uDetail, settings.detail);
        gl.uniform1f(u.uSharpness, 5 / (3 * settings.thickness));
        gl.uniform1f(u.uPresence, 1 - Math.pow(1 - presence, 3));
        gl.uniform3fv(u.uTint, settings.tint);
        gl.uniform2f(u.uShift, view.yaw, view.pitch);
        gl.uniform1f(u.uRoughness, settings.roughness);
        gl.uniform1f(u.uExposure, settings.exposure);
        gl.uniform1f(u.uLight, settings.light ? 1 : 0);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, slopeTarget ? slopeTarget.texture : null);
        gl.uniform1i(u.uSlope, 0);
        gl.uniform2f(u.uSlopeSize, grid.width, grid.height);
        gl.uniform1f(u.uRipple, slopeTarget ? settings.rippleStrength * 2.2 : 0);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
      };
      var frame = function (now) {
        raf = 0;
        if (lost || disposed) return;
        var dt = clamp((now - last) / 1000 || 0, 0, 0.05);
        last = Math.max(last, now);
        time += dt * settings.speed * (reduced ? 0.25 : 1);
        presence = Math.min(1, presence + dt / 1.8);

        var hovering = settings.interactive && pointer.inside;
        var reach = reduced ? 0 : settings.tilt;
        var targetYaw = (hovering ? pointer.nx * 0.35 : 0.22 * Math.sin(time * 1.3)) * reach;
        var targetPitch = (hovering ? -pointer.ny * 0.28 : 0.16 * Math.sin(time * 0.9 + 1.7)) * reach;
        var stiffness = 36;
        var damping = 2 * Math.sqrt(stiffness) * 0.95;
        view.vyaw += ((targetYaw - view.yaw) * stiffness - view.vyaw * damping) * dt;
        view.vpitch += ((targetPitch - view.pitch) * stiffness - view.vpitch * damping) * dt;
        view.yaw += view.vyaw * dt;
        view.pitch += view.vpitch * dt;

        gl.bindVertexArray(vao);
        if (slopeTarget) {
          accumulator += dt;
          var steps = Math.min(4, Math.floor(accumulator / SIM_STEP));
          accumulator -= steps * SIM_STEP;
          if (steps > 0) {
            simulate(steps);
            energy = Math.max(0, energy * Math.pow(0.982, steps));
          }
        }
        render();

        var settling =
          Math.abs(view.vyaw) + Math.abs(view.vpitch) > 1e-4 ||
          Math.abs(targetYaw - view.yaw) + Math.abs(targetPitch - view.pitch) > 1e-4;
        var busy = settings.speed > 0 || presence < 1 || settling || energy > 0.002 || strokes.length > 0;
        if (busy && visible && pageVisible) raf = requestAnimationFrame(frame);
      };
      var wake = function () {
        if (raf || lost || disposed || !visible || !pageVisible) return;
        last = performance.now();
        raf = requestAnimationFrame(frame);
      };
      var toGrid = function (clientX, clientY) {
        var rect = container.getBoundingClientRect();
        var x = (clientX - rect.left) / rect.width;
        var y = (clientY - rect.top) / rect.height;
        return {
          x: x * grid.width,
          y: (1 - y) * grid.height,
          nx: x * 2 - 1,
          ny: y * 2 - 1,
          inside: clientX >= rect.left && clientX <= rect.right && clientY >= rect.top && clientY <= rect.bottom
        };
      };
      var push = function (stroke) {
        if (!slopeTarget || !settings.interactive || reduced) return;
        strokes.push(stroke);
        if (strokes.length > 6) strokes.shift();
        energy = 1;
      };
      var onPointerMove = function (event) {
        var spot = toGrid(event.clientX, event.clientY);
        pointer.nx = clamp(spot.nx, -1, 1);
        pointer.ny = clamp(spot.ny, -1, 1);
        pointer.inside = spot.inside;
        if (spot.inside && pointer.ready) {
          var travel = Math.hypot(spot.x - pointer.x, spot.y - pointer.y);
          if (travel > 0.25) {
            push({
              ax: pointer.x,
              ay: pointer.y,
              bx: spot.x,
              by: spot.y,
              strength: -Math.min(0.45, 0.04 + travel * 0.045) * settings.rippleSize,
              radius: 4 * settings.rippleSize
            });
          }
        }
        pointer.x = spot.x;
        pointer.y = spot.y;
        pointer.ready = spot.inside;
        wake();
      };
      var onPointerDown = function (event) {
        var spot = toGrid(event.clientX, event.clientY);
        if (!spot.inside) return;
        push({
          ax: spot.x, ay: spot.y, bx: spot.x, by: spot.y,
          strength: -1.6 * settings.rippleSize,
          radius: 6 * settings.rippleSize
        });
        wake();
      };
      var onLeave = function () {
        pointer.inside = false;
        pointer.ready = false;
        wake();
      };
      var onPointerUp = function (event) {
        if (event.pointerType !== 'mouse') onLeave();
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
          cleanup = start();
        }, 0);
      };

      window.addEventListener('pointermove', onPointerMove, { passive: true });
      window.addEventListener('pointerdown', onPointerDown, { passive: true });
      window.addEventListener('pointerup', onPointerUp, { passive: true });
      window.addEventListener('pointercancel', onPointerUp, { passive: true });
      document.documentElement.addEventListener('pointerleave', onLeave);
      canvas.addEventListener('webglcontextlost', onLost);
      canvas.addEventListener('webglcontextrestored', onRestored);

      var resizeObserver = new ResizeObserver(function () {
        resize();
        render();
        wake();
      });
      resizeObserver.observe(container);
      var intersection = new IntersectionObserver(function (entries) {
        visible = entries.some(function (entry) { return entry.isIntersecting; });
        wake();
      });
      intersection.observe(container);
      var onVisibility = function () {
        pageVisible = document.visibilityState !== 'hidden';
        wake();
      };
      document.addEventListener('visibilitychange', onVisibility);

      resize();
      wake();

      return function stop() {
        disposed = true;
        cancelAnimationFrame(raf);
        resizeObserver.disconnect();
        intersection.disconnect();
        window.removeEventListener('pointermove', onPointerMove);
        window.removeEventListener('pointerdown', onPointerDown);
        window.removeEventListener('pointerup', onPointerUp);
        window.removeEventListener('pointercancel', onPointerUp);
        document.documentElement.removeEventListener('pointerleave', onLeave);
        document.removeEventListener('visibilitychange', onVisibility);
        canvas.removeEventListener('webglcontextlost', onLost);
        canvas.removeEventListener('webglcontextrestored', onRestored);
        if (!gl.isContextLost()) {
          targets.forEach(dropTarget);
          dropTarget(slopeTarget);
          gl.deleteVertexArray(vao);
          gl.deleteProgram(chrome.program);
          if (sim) gl.deleteProgram(sim.program);
          if (slope) gl.deleteProgram(slope.program);
        }
      };
    }

    cleanup = start();
    return function destroy() {
      if (restoreTimer) clearTimeout(restoreTimer);
      cleanup();
    };
  }

  function number(value, fallback) {
    var parsed = parseFloat(value);
    return Number.isFinite(parsed) ? parsed : fallback;
  }

  function autoInit() {
    var script = document.querySelector('script[data-liquid-chrome]');
    if (!script) return;
    if (window.matchMedia) {
      if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
      if (window.matchMedia('(pointer: coarse)').matches &&
          !window.matchMedia('(pointer: fine)').matches) return;
    }
    var d = script.dataset;
    var target = document.querySelector(d.liquidChrome || '.liquid-chrome');
    initLiquidChrome(target, {
      color: d.color || DEFAULTS.color,
      speed: number(d.speed, DEFAULTS.speed),
      amplitude: number(d.amplitude, DEFAULTS.amplitude),
      frequencyX: number(d.frequencyX, DEFAULTS.frequencyX),
      frequencyY: number(d.frequencyY, DEFAULTS.frequencyY),
      detail: number(d.detail, DEFAULTS.detail),
      thickness: number(d.thickness, DEFAULTS.thickness),
      depth: number(d.depth, DEFAULTS.depth),
      roughness: number(d.roughness, DEFAULTS.roughness),
      exposure: number(d.exposure, DEFAULTS.exposure),
      rippleStrength: number(d.rippleStrength, DEFAULTS.rippleStrength),
      rippleSize: number(d.rippleSize, DEFAULTS.rippleSize),
      tilt: number(d.tilt, DEFAULTS.tilt),
      intro: d.intro !== 'false',
      lightMode: d.lightMode === 'true'
    });
  }

  window.LiquidChrome = initLiquidChrome;
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', autoInit, { once: true });
  } else {
    autoInit();
  }
})();
