/* ==========================================================================
   MATERIAL · vanilla implementations of the React Bits material language
   --------------------------------------------------------------------------
   No dependencies, no build step, no React. Every effect is a progressive
   enhancement: without this script the page is fully readable and usable.

     01  core helpers and the shared animation clock
     02  GlassSurface      - pointer refraction, glare and tilt
     03  ReflectiveCard    - brushed metal, tilt, light band, glare
     04  MetallicPaint     - animated chrome lettering on canvas
     05  GradientBlinds    - satin slats with a cursor spotlight
     06  DitherVeil        - ordered-dither photo reveal
     07  ElectricArc       - live glow around the footer mark
     08  bootstrap
   ========================================================================== */

(function () {
  "use strict";

  /* ── 01 · helpers ─────────────────────────────────────────────────────── */

  var doc = document;
  var root = doc.documentElement;
  var reduceQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
  var visibilityQuery = window.matchMedia("(prefers-reduced-transparency: reduce)");

  var M = {
    reduced: function () { return reduceQuery.matches; },
    flat: function () { return visibilityQuery.matches; },
    clamp: function (v, lo, hi) { return v < lo ? lo : v > hi ? hi : v; },
    lerp: function (a, b, t) { return a + (b - a) * t; },
    num: function (v, fallback) {
      var n = parseFloat(v);
      return isFinite(n) ? n : fallback;
    },
    rgb: function (r, g, b) {
      return "rgb(" + (r | 0) + "," + (g | 0) + "," + (b | 0) + ")";
    },
    hex: function (color) {
      var n = parseInt(String(color).replace("#", ""), 16);
      return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
    }
  };

  /* A single clock for every canvas. Each task declares its own element so
     the observer can stop work the moment it leaves the viewport. */
  var tasks = [];
  var clockId = 0;
  var lastFrame = 0;

  function addTask(task) {
    if (!task.el) return;
    task.visible = false;
    tasks.push(task);
    var io = new IntersectionObserver(
      function (entries) {
        for (var i = 0; i < entries.length; i++) {
          task.visible = entries[i].isIntersecting;
        }
        syncClock();
      },
      { rootMargin: "160px 0px" }
    );
    io.observe(task.el);
    task.io = io;
    syncClock();
  }

  function syncClock() {
    var wanted = !M.reduced() && !doc.hidden && tasks.some(function (t) { return t.visible; });
    if (wanted && !clockId) {
      lastFrame = performance.now();
      clockId = requestAnimationFrame(clock);
    } else if (!wanted && clockId) {
      cancelAnimationFrame(clockId);
      clockId = 0;
    }
  }

  function clock(now) {
    var dt = M.clamp(now - lastFrame, 0, 60);
    lastFrame = now;
    for (var i = 0; i < tasks.length; i++) {
      var t = tasks[i];
      if (t.visible && !M.reduced()) t.frame(now, dt);
    }
    clockId = requestAnimationFrame(clock);
  }

  doc.addEventListener("visibilitychange", syncClock);
  if (reduceQuery.addEventListener) reduceQuery.addEventListener("change", syncClock);
  else if (reduceQuery.addListener) reduceQuery.addListener(syncClock);

  function sizeCanvas(canvas, ratio) {
    var box = canvas.getBoundingClientRect();
    var dpr = Math.min(window.devicePixelRatio || 1, ratio || 2);
    var w = Math.max(1, Math.round(box.width * dpr));
    var h = Math.max(1, Math.round(box.height * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    return { w: w, h: h, dpr: dpr, cssW: box.width, cssH: box.height };
  }

  function each(selector, fn) {
    Array.prototype.forEach.call(doc.querySelectorAll(selector), fn);
  }

  /* ── 02 · GlassSurface ────────────────────────────────────────────────── */

  /**
   * Real glass bends the view at its rim, holds a calm centre, and throws a
   * bright highlight that follows the light. We approximate those three
   * layers with a CSS backdrop, a chromatic hairline, and pointer-driven
   * custom properties. The tilt is deliberately small: this is a surface,
   * not a toy that spins.
   */
  function GlassSurface(el) {
    this.el = el;
    this.strength = M.num(el.getAttribute("data-tilt"), 0);
    this.max = M.num(el.getAttribute("data-tilt-max"), 4);
    this.x = 50;
    this.y = 0;
    this.tx = 50;
    this.ty = 0;
    this.rx = 0;
    this.ry = 0;
    this.trx = 0;
    this.try_ = 0;
    this.active = false;

    el.classList.add("glass");
    if (!el.querySelector(".glass__glare")) {
      var glare = doc.createElement("span");
      glare.className = "glass__glare";
      glare.setAttribute("aria-hidden", "true");
      el.appendChild(glare);
    }
    if (!el.querySelector(".glass__sheen")) {
      var sheen = doc.createElement("span");
      sheen.className = "glass__sheen";
      sheen.setAttribute("aria-hidden", "true");
      el.appendChild(sheen);
    }
    if (!el.querySelector(".material-grain")) {
      var grain = doc.createElement("span");
      grain.className = "material-grain";
      grain.setAttribute("aria-hidden", "true");
      el.appendChild(grain);
    }

    var self = this;
    el.addEventListener("pointermove", function (event) {
      var b = el.getBoundingClientRect();
      var px = M.clamp((event.clientX - b.left) / b.width, 0, 1);
      var py = M.clamp((event.clientY - b.top) / b.height, 0, 1);
      self.tx = px * 100;
      self.ty = py * 100;
      self.active = true;
      if (self.strength) {
        self.trx = (0.5 - py) * 2 * self.max * self.strength;
        self.try_ = (px - 0.5) * 2 * self.max * self.strength;
      }
    });

    el.addEventListener("pointerleave", function () {
      self.tx = 50;
      self.ty = 0;
      self.trx = 0;
      self.try_ = 0;
      self.active = false;
    });

    this.write();
  }

  GlassSurface.prototype.frame = function (now, dt) {
    var k = 1 - Math.pow(0.82, dt / 16.67);
    this.x = M.lerp(this.x, this.tx, k);
    this.y = M.lerp(this.y, this.ty, k);
    this.rx = M.lerp(this.rx, this.trx, k);
    this.ry = M.lerp(this.ry, this.try_, k);
    this.write();
  };

  GlassSurface.prototype.write = function () {
    var s = this.el.style;
    s.setProperty("--glass-x", this.x.toFixed(2) + "%");
    s.setProperty("--glass-y", this.y.toFixed(2) + "%");
    if (this.strength) {
      s.setProperty("--rx", this.rx.toFixed(2) + "deg");
      s.setProperty("--ry", this.ry.toFixed(2) + "deg");
    }
  };

  /* ── 03 · ReflectiveCard ──────────────────────────────────────────────── */

  /**
   * A card cut from brushed steel. The reflection is a soft blurred studio
   * light; the bevel catches the edge; the light band and glare follow the
   * pointer. metalness, roughness, shine and glare are read from data-*
   * attributes so each card can have its own finish.
   */
  function ReflectiveCard(el) {
    this.el = el;
    this.angle = M.num(el.getAttribute("data-tilt-strength"), 9);
    this.metalness = M.num(el.getAttribute("data-metalness"), 0.85);
    this.roughness = M.num(el.getAttribute("data-roughness"), 0.38);
    this.shine = M.num(el.getAttribute("data-shine"), 0.9);
    this.glare = M.num(el.getAttribute("data-glare"), 0.6);

    el.style.setProperty("--metalness", String(this.metalness));
    el.style.setProperty("--roughness", String(this.roughness));
    el.style.setProperty("--shine", String(this.shine));
    el.style.setProperty("--glare", String(this.glare));

    el.classList.add("reflect-card");
    var layers = [
      ["reflect-card__reflection", "The soft studio reflection"],
      ["reflect-card__shine", "A specular light band"],
      ["reflect-card__glare", "The glare that follows the pointer"]
    ];
    var frag = doc.createDocumentFragment();
    for (var i = 0; i < layers.length; i++) {
      var span = doc.createElement("span");
      span.className = layers[i][0];
      span.setAttribute("aria-hidden", "true");
      frag.appendChild(span);
    }
    var bevel = doc.createElement("span");
    bevel.className = "reflect-card__bevel";
    bevel.setAttribute("aria-hidden", "true");
    frag.appendChild(bevel);
    el.insertBefore(frag, el.firstChild);

    this.x = 50;
    this.y = 50;
    this.tx = 50;
    this.ty = 50;
    this.rx = 0;
    this.ry = 0;
    this.trx = 0;
    this.try_ = 0;

    var self = this;
    el.addEventListener("pointermove", function (event) {
      var b = el.getBoundingClientRect();
      var px = M.clamp((event.clientX - b.left) / b.width, 0, 1);
      var py = M.clamp((event.clientY - b.top) / b.height, 0, 1);
      self.tx = px * 100;
      self.ty = py * 100;
      self.trx = (0.5 - py) * 2 * self.angle;
      self.try_ = (px - 0.5) * 2 * self.angle;
    });
    el.addEventListener("pointerleave", function () {
      self.tx = 50;
      self.ty = 50;
      self.trx = 0;
      self.try_ = 0;
    });
    el.addEventListener("pointerdown", function () {
      el.style.setProperty("--shine", String(Math.min(1.5, self.shine * 1.5)));
      window.setTimeout(function () { el.style.setProperty("--shine", String(self.shine)); }, 500);
    });

    this.write();
  }

  ReflectiveCard.prototype.frame = function (now, dt) {
    var k = 1 - Math.pow(0.78, dt / 16.67);
    this.x = M.lerp(this.x, this.tx, k);
    this.y = M.lerp(this.y, this.ty, k);
    this.rx = M.lerp(this.rx, this.trx, k);
    this.ry = M.lerp(this.ry, this.try_, k);
    this.write();
  };

  ReflectiveCard.prototype.write = function () {
    var s = this.el.style;
    s.setProperty("--mx", this.x.toFixed(2) + "%");
    s.setProperty("--my", this.y.toFixed(2) + "%");
    s.setProperty("--rx", this.rx.toFixed(2) + "deg");
    s.setProperty("--ry", this.ry.toFixed(2) + "deg");
  };

  /* ── 04 · MetallicPaint ───────────────────────────────────────────────── */

  /**
   * Paper-style liquid metal rendered in 2D canvas. A text silhouette is
   * filled with a moving chrome gradient, sliced into narrow bands that
   * ripple, then fringed with displaced R/G/B copies for dispersion. The
   * pointer tilts the gradient; a short intro pours the metal in.
   */
  function MetallicPaint(canvas) {
    this.el = canvas;
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d", { alpha: true });
    this.text = canvas.getAttribute("data-paint-text") || "KV";
    this.tone = canvas.getAttribute("data-paint-tone") || "chrome";
    this.speed = M.num(canvas.getAttribute("data-speed"), 1);
    this.start = performance.now();
    this.mx = 0.5;
    this.my = 0.5;
    this.tmx = 0.5;
    this.tmy = 0.5;

    this.mask = doc.createElement("canvas");
    this.maskCtx = this.mask.getContext("2d");
    this.tint = doc.createElement("canvas");
    this.tintCtx = this.tint.getContext("2d");
    this.fringe = [];
    for (var i = 0; i < 3; i++) {
      var c = doc.createElement("canvas");
      this.fringe.push({ canvas: c, ctx: c.getContext("2d") });
    }

    var self = this;
    canvas.addEventListener("pointermove", function (event) {
      var b = canvas.getBoundingClientRect();
      self.tmx = M.clamp((event.clientX - b.left) / b.width, 0, 1);
      self.tmy = M.clamp((event.clientY - b.top) / b.height, 0, 1);
    });
    canvas.addEventListener("pointerleave", function () { self.tmx = 0.5; self.tmy = 0.5; });

    this.resize();
    var resizeObserver = new ResizeObserver(this.resize.bind(this));
    resizeObserver.observe(canvas);
  }

  MetallicPaint.prototype.palette = function () {
    if (this.tone === "gold") {
      return ["#fff7c2", "#e8c25b", "#8c6100", "#fff1a8", "#b5820c", "#fff9d6", "#946500"];
    }
    if (this.tone === "teal") {
      return ["#d8fff6", "#68dccb", "#0c6b64", "#ffffff", "#39a89a", "#bffff0", "#0d5f59"];
    }
    return ["#ffffff", "#dbe4ee", "#6e7b8b", "#ffffff", "#9ba8b7", "#f2f7ff", "#586472"];
  };

  MetallicPaint.prototype.resize = function () {
    var s = sizeCanvas(this.canvas, 2);
    this.w = s.w;
    this.h = s.h;
    this.mask.width = this.w;
    this.mask.height = this.h;
    this.tint.width = this.w;
    this.tint.height = this.h;
    for (var i = 0; i < 3; i++) {
      this.fringe[i].canvas.width = this.w;
      this.fringe[i].canvas.height = this.h;
    }
    this.buildMask();
  };

  MetallicPaint.prototype.buildMask = function () {
    var c = this.maskCtx;
    var w = this.w;
    var h = this.h;
    c.clearRect(0, 0, w, h);
    var size = Math.min(w, h) * 0.52;
    c.font = "700 " + size + "px " + (getComputedStyle(this.canvas).fontFamily || "system-ui");
    c.textAlign = "center";
    c.textBaseline = "middle";
    c.fillStyle = "#fff";
    c.fillText(this.text, w / 2, h / 2 + size * 0.03);

    var colors = ["#ff3b30", "#34d058", "#3aa0ff"];
    for (var i = 0; i < 3; i++) {
      var f = this.fringe[i];
      f.ctx.clearRect(0, 0, w, h);
      f.ctx.drawImage(this.mask, 0, 0);
      f.ctx.globalCompositeOperation = "source-in";
      f.ctx.fillStyle = colors[i];
      f.ctx.fillRect(0, 0, w, h);
      f.ctx.globalCompositeOperation = "source-over";
    }
  };

  MetallicPaint.prototype.frame = function (now) {
    if (!this.w || !this.h) return;
    var ctx = this.ctx;
    var w = this.w;
    var h = this.h;
    var t = (now - this.start) * 0.001 * this.speed;

    this.mx = M.lerp(this.mx, this.tmx, 0.08);
    this.my = M.lerp(this.my, this.tmy, 0.08);

    var intro = M.clamp((now - this.start) / 850, 0, 1);
    var eased = 1 - Math.pow(1 - intro, 3);
    var reveal = eased * (1 + 0.12) - 0.06;

    ctx.clearRect(0, 0, w, h);
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, w * M.clamp(reveal, 0, 1), h);
    ctx.clip();

    /* Fill the silhouette with chrome in a scratch canvas. */
    var tint = this.tintCtx;
    tint.clearRect(0, 0, w, h);
    tint.drawImage(this.mask, 0, 0);
    tint.globalCompositeOperation = "source-in";
    var angle = (this.tone === "gold" ? 1.1 : 1.22) + (this.mx - 0.5) * 0.5;
    var cx = w * (0.5 + (this.mx - 0.5) * 0.3);
    var cy = h * (0.5 + (this.my - 0.5) * 0.3);
    var g = tint.createLinearGradient(
      cx - Math.cos(angle) * w,
      cy - Math.sin(angle) * h,
      cx + Math.cos(angle) * w,
      cy + Math.sin(angle) * h
    );
    var palette = this.palette();
    for (var i = 0; i < palette.length; i++) {
      var pos = ((i / (palette.length - 1) + t * 0.08) % 1 + 1) % 1;
      g.addColorStop(pos, palette[i]);
    }
    tint.fillStyle = g;
    tint.fillRect(0, 0, w, h);
    tint.globalCompositeOperation = "source-over";

    /* Ripple the chrome by shifting each horizontal slice. */
    var band = Math.max(2, Math.round(h / 90));
    for (var y = 0; y < h; y += band) {
      var shift = Math.sin(y * 0.075 + t * 2.1) * (w * 0.014) +
        Math.sin(y * 0.021 - t * 0.9) * (w * 0.009);
      ctx.drawImage(this.tint, 0, y, w, Math.min(band, h - y), shift, y, w, Math.min(band, h - y));
    }

    /* Dispersion fringes at the rim. */
    ctx.globalCompositeOperation = "lighter";
    ctx.globalAlpha = 0.16;
    ctx.drawImage(this.fringe[0].canvas, -1.4, 0);
    ctx.drawImage(this.fringe[1].canvas, 0, 0);
    ctx.drawImage(this.fringe[2].canvas, 1.4, 0);
    ctx.globalAlpha = 1;
    ctx.globalCompositeOperation = "source-over";
    ctx.restore();
  };

  /* ── 05 · GradientBlinds ──────────────────────────────────────────────── */

  /**
   * Satin blinds lit by a moving spotlight. Each slat gets a vertical satin
   * gradient, a bright lit edge and a dark relief shadow where it tucks
   * under its neighbour. A drifting light keeps the page alive without a
   * cursor; clicking sends a ripple through the slats.
   */
  function GradientBlinds(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d", { alpha: true });
    this.colors = ["#070a11", "#2a3341", "#b58a24", "#ffd60f", "#40e0d0", "#121926"];
    this.light = { x: 0.5, y: 0.45, tx: 0.5, ty: 0.45 };
    this.ripples = [];
    this.start = performance.now();
    this.noise = this.buildNoise(128);
    this.el = canvas.closest("section") || canvas.parentElement;

    var self = this;
    this.el.addEventListener("pointermove", function (event) {
      var b = self.el.getBoundingClientRect();
      self.light.tx = M.clamp((event.clientX - b.left) / b.width, 0, 1);
      self.light.ty = M.clamp((event.clientY - b.top) / b.height, 0, 1);
    });
    this.el.addEventListener("pointerleave", function () { self.light.tx = 0.5; self.light.ty = 0.45; });
    this.el.addEventListener("click", function (event) {
      var b = self.el.getBoundingClientRect();
      self.ripples.push({
        x: (event.clientX - b.left) / b.width,
        y: (event.clientY - b.top) / b.height,
        born: performance.now()
      });
    });

    this.resize();
    var ro = new ResizeObserver(this.resize.bind(this));
    ro.observe(canvas);
    addTask({ el: this.el, frame: this.frame.bind(this) });
  }

  GradientBlinds.prototype.buildNoise = function (size) {
    var c = doc.createElement("canvas");
    c.width = size;
    c.height = size;
    var ctx = c.getContext("2d");
    var img = ctx.createImageData(size, size);
    for (var i = 0; i < img.data.length; i += 4) {
      var v = 90 + Math.random() * 100;
      img.data[i] = v;
      img.data[i + 1] = v;
      img.data[i + 2] = v;
      img.data[i + 3] = 26;
    }
    ctx.putImageData(img, 0, 0);
    return c;
  };

  GradientBlinds.prototype.resize = function () {
    var s = sizeCanvas(this.canvas, 1.5);
    this.w = s.w;
    this.h = s.h;
    this.count = M.clamp(Math.round(s.cssW / 88), 8, 20);
  };

  GradientBlinds.prototype.frame = function (now) {
    if (!this.w || !this.h) return;
    var ctx = this.ctx;
    var w = this.w;
    var h = this.h;
    var t = (now - this.start) * 0.001;
    var driftX = 0.5 + Math.sin(t * 0.27) * 0.18;
    var driftY = 0.45 + Math.cos(t * 0.21) * 0.12;
    this.light.x = M.lerp(this.light.x, this.light.tx > 0 ? this.light.tx : driftX, 0.035);
    this.light.y = M.lerp(this.light.y, this.light.ty > 0 ? this.light.ty : driftY, 0.035);

    ctx.clearRect(0, 0, w, h);
    var step = w / this.count;
    var tilt = Math.sin(t * 0.35) * 0.06;

    for (var i = 0; i < this.count; i++) {
      var x = i * step;
      var near = 1 - Math.min(1, Math.abs((i + 0.5) / this.count - this.light.x) * 2.2);
      var wave = Math.sin(t * 0.6 + i * 0.55) * step * 0.05;
      var skew = step * (0.24 + tilt + wave / step);
      var top = x + skew;
      var bottom = x - skew;

      ctx.beginPath();
      ctx.moveTo(top, -20);
      ctx.lineTo(top + step - 2, -20);
      ctx.lineTo(bottom + step - 2, h + 20);
      ctx.lineTo(bottom, h + 20);
      ctx.closePath();

      var grad = ctx.createLinearGradient(x, 0, x + step, h);
      var c0 = this.colors[i % this.colors.length];
      var c1 = this.colors[(i + 2) % this.colors.length];
      grad.addColorStop(0, c0);
      grad.addColorStop(0.34, c1);
      grad.addColorStop(0.62, c0);
      grad.addColorStop(1, "#070a11");
      ctx.fillStyle = grad;
      ctx.fill();

      /* Lit edge. */
      ctx.save();
      ctx.globalCompositeOperation = "screen";
      var edge = ctx.createLinearGradient(x, 0, x + step * 0.45, 0);
      edge.addColorStop(0, "rgba(255,255,255," + (0.06 + near * 0.42).toFixed(3) + ")");
      edge.addColorStop(1, "rgba(255,255,255,0)");
      ctx.fillStyle = edge;
      ctx.fill();

      /* Relief shadow tucked under the next slat. */
      ctx.globalCompositeOperation = "multiply";
      var shadow = ctx.createLinearGradient(x + step * 0.62, 0, x + step, 0);
      shadow.addColorStop(0, "rgba(0,0,0,0)");
      shadow.addColorStop(1, "rgba(0,0,0," + (0.34 + (1 - near) * 0.24).toFixed(3) + ")");
      ctx.fillStyle = shadow;
      ctx.fill();
      ctx.restore();
    }

    /* Spotlight wash. */
    var sx = this.light.x * w;
    var sy = this.light.y * h;
    var spot = ctx.createRadialGradient(sx, sy, 0, sx, sy, Math.max(w, h) * 0.42);
    spot.addColorStop(0, "rgba(255,220,120,0.34)");
    spot.addColorStop(0.32, "rgba(255,214,15,0.12)");
    spot.addColorStop(1, "rgba(255,214,15,0)");
    ctx.globalCompositeOperation = "screen";
    ctx.fillStyle = spot;
    ctx.fillRect(0, 0, w, h);

    /* Click ripples push a band of light through the blinds. */
    for (var r = this.ripples.length - 1; r >= 0; r--) {
      var ripple = this.ripples[r];
      var age = (now - ripple.born) / 900;
      if (age > 1) { this.ripples.splice(r, 1); continue; }
      var radius = age * Math.max(w, h) * 0.75;
      var ring = ctx.createRadialGradient(
        ripple.x * w, ripple.y * h, Math.max(0, radius - 60),
        ripple.x * w, ripple.y * h, radius
      );
      ring.addColorStop(0, "rgba(255,255,255,0)");
      ring.addColorStop(0.7, "rgba(255,246,189," + (0.22 * (1 - age)).toFixed(3) + ")");
      ring.addColorStop(1, "rgba(255,255,255,0)");
      ctx.fillStyle = ring;
      ctx.fillRect(0, 0, w, h);
    }
    ctx.globalCompositeOperation = "source-over";

    /* Film grain. */
    ctx.globalAlpha = 0.5;
    for (var gy = 0; gy < h; gy += 128) {
      for (var gx = 0; gx < w; gx += 128) ctx.drawImage(this.noise, gx, gy);
    }
    ctx.globalAlpha = 1;
  };

  /* ── 06 · DitherVeil ──────────────────────────────────────────────────── */

  /**
   * The mascot arrives as ordered dither, and the pointer develops the
   * photograph underneath. A 4x4 Bayer matrix keeps the pattern crisp; the
   * work is done at half resolution and only when the pointer moves.
   */
  var BAYER = [
    0, 8, 2, 10,
    12, 4, 14, 6,
    3, 11, 1, 9,
    15, 7, 13, 5
  ];

  function DitherVeil(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d", { alpha: true });
    this.frame = canvas.parentElement;
    this.img = this.frame.querySelector("img");
    this.radius = Math.min(120, (this.frame.clientWidth || 400) * 0.24);
    this.target = this.radius;
    this.px = 0.5;
    this.py = 0.5;
    this.lastRender = 0;
    this.dirty = true;

    if (!this.img) return;
    var self = this;
    var ready = function () { self.dirty = true; self.render(performance.now()); };
    if (this.img.complete) ready();
    else this.img.addEventListener("load", ready, { once: true });

    this.frame.addEventListener("pointermove", function (event) {
      var b = self.frame.getBoundingClientRect();
      self.px = M.clamp((event.clientX - b.left) / b.width, 0, 1);
      self.py = M.clamp((event.clientY - b.top) / b.height, 0, 1);
      self.target = Math.max(self.radius, Math.min(b.width, b.height) * 0.34);
      self.dirty = true;
    });
    this.frame.addEventListener("pointerleave", function () {
      self.target = Math.min(120, (self.frame.clientWidth || 400) * 0.24);
      self.px = 0.5;
      self.py = 0.5;
      self.dirty = true;
    });

    var ro = new ResizeObserver(function () { self.dirty = true; self.render(performance.now()); });
    ro.observe(this.frame);
    addTask({ el: this.frame, frame: this.tick.bind(this) });
  }

  DitherVeil.prototype.tick = function (now) {
    this.radius = M.lerp(this.radius, this.target, 0.12);
    if (this.dirty || now - this.lastRender > 120) this.render(now);
  };

  DitherVeil.prototype.render = function (now) {
    if (!this.img || !this.img.complete || !this.img.naturalWidth) return;
    var s = sizeCanvas(this.canvas, 1);
    if (!s.w || !s.h) return;
    this.lastRender = now;
    this.dirty = false;

    var scale = 0.5;
    var w = Math.max(1, Math.round(s.w * scale));
    var h = Math.max(1, Math.round(s.h * scale));

    if (!this.work || this.work.width !== w || this.work.height !== h) {
      this.work = doc.createElement("canvas");
      this.work.width = w;
      this.work.height = h;
      this.workCtx = this.work.getContext("2d", { willReadFrequently: true });
    }

    var c = this.workCtx;
    c.clearRect(0, 0, w, h);
    var iw = this.img.naturalWidth;
    var ih = this.img.naturalHeight;
    var cover = Math.max(w / iw, h / ih);
    var dw = iw * cover;
    var dh = ih * cover;
    c.drawImage(this.img, (w - dw) / 2, (h - dh) / 2, dw, dh);

    var data;
    try { data = c.getImageData(0, 0, w, h); }
    catch (error) { return; }

    var pixels = data.data;
    var rx = this.px * w;
    var ry = this.py * h;
    var rr = this.radius * scale;
    var rr2 = rr * rr;

    for (var y = 0; y < h; y++) {
      for (var x = 0; x < w; x++) {
        var i = (y * w + x) * 4;
        var dx = x - rx;
        var dy = y - ry;
        var dist2 = dx * dx + dy * dy;
        if (dist2 < rr2) {
          /* Inside the reveal the original photograph comes through. */
          var fade = M.clamp((Math.sqrt(dist2) - rr * 0.72) / (rr * 0.28), 0, 1);
          var threshold = 255 * fade;
          var dither = BAYER[(y & 3) * 4 + (x & 3)] / 16 * 255;
          if (dither > threshold) continue;
        }
        var r = pixels[i];
        var g = pixels[i + 1];
        var b = pixels[i + 2];
        var a = pixels[i + 3];
        if (a < 20) { pixels[i + 3] = 0; continue; }
        var lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        var matrix = BAYER[(y & 3) * 4 + (x & 3)] / 16;
        var on = lum / 255 > matrix + 0.12;
        /* Warm paper on the lit side, graphite ink on the shadow side. */
        pixels[i] = on ? 238 : 13;
        pixels[i + 1] = on ? 226 : 18;
        pixels[i + 2] = on ? 196 : 26;
        pixels[i + 3] = 255;
      }
    }

    this.ctx.clearRect(0, 0, s.w, s.h);
    var tmp = doc.createElement("canvas");
    tmp.width = w;
    tmp.height = h;
    tmp.getContext("2d").putImageData(data, 0, 0);
    this.ctx.imageSmoothingEnabled = true;
    this.ctx.drawImage(tmp, 0, 0, s.w, s.h);
  };

  /* ── 07 · ElectricArc ─────────────────────────────────────────────────── */

  /** A quiet electric edge around the footer mark. */
  function ElectricArc(canvas, host) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d", { alpha: true });
    this.host = host;
    this.start = performance.now();
    this.power = 0.35;
    this.el = host;
    var self = this;
    host.addEventListener("pointerenter", function () { self.power = 1; });
    host.addEventListener("pointerleave", function () { self.power = 0.35; });
    this.resize();
    var ro = new ResizeObserver(this.resize.bind(this));
    ro.observe(host);
    addTask({ el: host, frame: this.frame.bind(this) });
  }

  ElectricArc.prototype.resize = function () {
    var b = this.host.getBoundingClientRect();
    var dpr = Math.min(window.devicePixelRatio || 1, 2);
    var pad = 22;
    var width = Math.min(b.width + pad * 2, window.innerWidth - 12);
    var height = b.height + pad * 2;
    this.canvas.style.width = width + "px";
    this.canvas.style.height = height + "px";
    this.canvas.width = Math.round(width * dpr);
    this.canvas.height = Math.round(height * dpr);
    this.w = this.canvas.width;
    this.h = this.canvas.height;
    this.pad = pad * dpr;
  };

  ElectricArc.prototype.frame = function (now) {
    if (!this.w) return;
    var ctx = this.ctx;
    var w = this.w;
    var h = this.h;
    var t = (now - this.start) * 0.001;
    var cx = w / 2;
    var cy = h / 2;
    var radius = Math.min(w, h) / 2 - this.pad - 4;
    ctx.clearRect(0, 0, w, h);

    for (var pass = 0; pass < 3; pass++) {
      ctx.beginPath();
      var segments = 64;
      for (var i = 0; i <= segments; i++) {
        var a = (i / segments) * Math.PI * 2;
        var wobble = Math.sin(a * (5 + pass) + t * (2.4 + pass * 0.6)) * (2.5 + pass * 1.8) +
          Math.sin(a * 11 - t * 1.7) * 1.6;
        var r = radius + wobble;
        var x = cx + Math.cos(a) * r;
        var y = cy + Math.sin(a) * r * 0.92;
        if (!i) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.closePath();
      ctx.lineWidth = (1.4 - pass * 0.3) * (window.devicePixelRatio || 1);
      ctx.strokeStyle = pass === 0
        ? "rgba(255,214,15," + (0.34 * this.power).toFixed(3) + ")"
        : "rgba(255,246,189," + (0.2 * this.power).toFixed(3) + ")";
      ctx.shadowBlur = 14 * this.power;
      ctx.shadowColor = "rgba(255,214,15," + (0.5 * this.power).toFixed(3) + ")";
      ctx.stroke();
    }
    ctx.shadowBlur = 0;
  };

  /* ── 08 · specular controls ───────────────────────────────────────────── */

  /**
   * A specular highlight is a light, not a decoration: it moves with the
   * pointer over the surface and leaves when the pointer does. Pressing the
   * control pushes a short bright ring out from the point of contact.
   */
  function SpecularButton(el) {
    this.el = el;
    this.x = -130;
    this.tx = -130;
    this.was = -130;
    el.setAttribute("data-spec", "");

    var self = this;
    el.addEventListener("pointermove", function (event) {
      var b = el.getBoundingClientRect();
      var px = M.clamp((event.clientX - b.left) / b.width, 0, 1);
      self.tx = -130 + px * 260;
    });

    el.addEventListener("pointerleave", function () {
      self.tx = self.was;
    });

    el.addEventListener("pointerenter", function () {
      self.was = self.tx;
    });

    el.addEventListener("pointerdown", function (event) {
      var b = el.getBoundingClientRect();
      var ring = doc.createElement("span");
      ring.className = "spec-ring";
      ring.setAttribute("aria-hidden", "true");
      ring.style.left = (event.clientX - b.left) + "px";
      ring.style.top = (event.clientY - b.top) + "px";
      el.appendChild(ring);
      window.setTimeout(function () { if (ring.parentNode) ring.parentNode.removeChild(ring); }, 620);
    });

    this.write();
  }

  SpecularButton.prototype.frame = function (now, dt) {
    var k = 1 - Math.pow(0.74, dt / 16.67);
    this.x = M.lerp(this.x, this.tx, k);
    this.write();
  };

  SpecularButton.prototype.write = function () {
    this.el.style.setProperty("--sheen-x", this.x.toFixed(1) + "%");
  };

  /* ── 09 · magnetic navigation ─────────────────────────────────────────── */

  /**
   * Navigation links lean a few pixels toward the pointer. The movement is
   * small enough not to fight the click target and is disabled on touch
   * screens and under reduced motion.
   */
  function MagneticNav(el) {
    if (M.reduced() || !window.matchMedia("(hover: hover)").matches) return;
    this.el = el;
    this.x = 0;
    this.y = 0;
    this.tx = 0;
    this.ty = 0;
    var self = this;

    el.addEventListener("pointermove", function (event) {
      var b = el.getBoundingClientRect();
      var px = (event.clientX - b.left) / b.width - 0.5;
      var py = (event.clientY - b.top) / b.height - 0.5;
      self.tx = M.clamp(px * 7, -4, 4);
      self.ty = M.clamp(py * 5, -3, 3);
    });

    el.addEventListener("pointerleave", function () {
      self.tx = 0;
      self.ty = 0;
    });

    addTask(this);
  }

  MagneticNav.prototype.frame = function (now, dt) {
    var k = 1 - Math.pow(0.8, dt / 16.67);
    this.x = M.lerp(this.x, this.tx, k);
    this.y = M.lerp(this.y, this.ty, k);
    this.el.style.setProperty("--mag-x", this.x.toFixed(2) + "px");
    this.el.style.setProperty("--mag-y", this.y.toFixed(2) + "px");
  };

  /* ── 10 · scroll rail ─────────────────────────────────────────────────── */

  /**
   * A machined progress rail under the top bar. It reports how far through
   * the document the reader is, and catches the light at the leading edge.
   */
  function ScrollRail() {
    var bar = doc.querySelector(".topbar");
    if (!bar) return;
    var rail = doc.createElement("div");
    rail.className = "material-rail";
    rail.setAttribute("aria-hidden", "true");
    rail.innerHTML = '<span class="material-rail__fill"></span>';
    bar.appendChild(rail);
    this.fill = rail.querySelector(".material-rail__fill");
    this.ticking = false;
    var self = this;

    var update = function () {
      var docH = Math.max(1, doc.documentElement.scrollHeight - window.innerHeight);
      var amount = M.clamp(window.scrollY / docH, 0, 1);
      self.fill.style.transform = "scaleX(" + amount.toFixed(4) + ")";
      rail.style.setProperty("--rail-at", (amount * 100).toFixed(2) + "%");
      self.ticking = false;
    };

    var request = function () {
      if (!self.ticking) {
        self.ticking = true;
        requestAnimationFrame(update);
      }
    };

    window.addEventListener("scroll", request, { passive: true });
    window.addEventListener("resize", request, { passive: true });
    update();
  }

  /* ── 11 · ripple surfaces ─────────────────────────────────────────────── */

  /**
   * A soft ring of light travels across a metal surface from the point of
   * contact. It is the same idea as the blinds' click ripple, applied to the
   * cards and summary tiles that invite a click or a hover.
   */
  function RippleSurface(el) {
    this.el = el;
    el.classList.add("ripple-surface");
    var self = this;
    el.addEventListener("pointerdown", function (event) {
      var b = el.getBoundingClientRect();
      var ring = doc.createElement("span");
      ring.className = "surface-ripple";
      ring.setAttribute("aria-hidden", "true");
      ring.style.left = (event.clientX - b.left) + "px";
      ring.style.top = (event.clientY - b.top) + "px";
      ring.style.setProperty("--ripple-size", Math.max(b.width, b.height) * 2.4 + "px");
      el.appendChild(ring);
      window.setTimeout(function () { if (ring.parentNode) ring.parentNode.removeChild(ring); }, 760);
    });
  }

  /* ── 12 · focus halo ──────────────────────────────────────────────────── */

  /**
   * Keyboard focus gets a halo that reads like light catching a bevel,
   * rather than a flat browser ring. The real outline stays in place for
   * high-contrast modes; this only adds to it.
   */
  function FocusHalo() {
    doc.addEventListener("focusin", function (event) {
      var target = event.target;
      if (!target || !target.closest) return;
      var host = target.closest(".glass, .reflect-card, .spec, .os-card, .quick-tab, .bench-tab");
      if (!host) return;
      var halo = doc.createElement("span");
      halo.className = "focus-halo";
      halo.setAttribute("aria-hidden", "true");
      host.appendChild(halo);
      window.setTimeout(function () {
        if (halo.parentNode) halo.parentNode.removeChild(halo);
      }, 520);
    });
  }

  /* ── 08 · bootstrap ───────────────────────────────────────────────────── */

  function start() {
    root.classList.add("js-material");

    /* Glass surfaces. Chip, cards and panels opt in with data-glass. */
    each("[data-glass]", function (el) { addTask(new GlassSurface(el)); });

    /* Reflective metal tiles. */
    each("[data-reflect]", function (el) { addTask(new ReflectiveCard(el)); });

    /* Chrome medallions. */
    each("[data-paint]", function (canvas) { addTask(new MetallicPaint(canvas)); });

    /* Satin blinds behind the statement. */
    each("[data-blinds] canvas", function (canvas) { new GradientBlinds(canvas); });

    /* Dithered mascot reveal. */
    each("[data-dither]", function (canvas) { new DitherVeil(canvas); });

    /* Specular controls. */
    each(".spec", function (el) { addTask(new SpecularButton(el)); });

    /* Navigation leans toward the pointer. */
    each(".links a", function (el) { new MagneticNav(el); });

    /* Document progress rail. */
    new ScrollRail();

    /* Ripples on the surfaces that invite interaction. */
    each(".os-card, .bench-summary > div, .l-close-card", function (el) { new RippleSurface(el); });

    /* A light halo follows keyboard focus. */
    new FocusHalo();

    /* Electric footer mark. */
    var mark = doc.querySelector(".footer-grid .brand");
    if (mark && !M.reduced()) {
      var arc = doc.createElement("canvas");
      arc.className = "electric-arc";
      arc.setAttribute("aria-hidden", "true");
      arc.style.position = "absolute";
      arc.style.left = "50%";
      arc.style.top = "50%";
      arc.style.transform = "translate(-50%,-50%)";
      arc.style.pointerEvents = "none";
      arc.style.zIndex = "0";
      mark.appendChild(arc);
      new ElectricArc(arc, mark);
    }

    syncClock();
  }

  if (doc.readyState === "loading") doc.addEventListener("DOMContentLoaded", start, { once: true });
  else start();
})();
