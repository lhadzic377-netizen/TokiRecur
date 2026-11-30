/* ==========================================================================
   LIQUID GLASS · vanilla port of React Bits' GlassSurface
   --------------------------------------------------------------------------
   Faithful to the component's SVG renderer:

     - a displacement map drawn from two edge gradients and a softened calm
       centre (borderWidth / brightness / opacity / blur / borderRadius),
     - three feDisplacementMap nodes sampling R, G and B with independent
       offsets and channel selectors,
     - feBlend screen recombination and a final feGaussianBlur (displace),
     - the filter applied with backdrop-filter: url(#id).

   Chromium, where SVG filters in backdrop-filter work, gets the real
   refraction. Everything else gets a frosted fallback. No dependencies.
   ========================================================================== */

(function () {
  "use strict";

  var SVG_NS = "http://www.w3.org/2000/svg";
  var seq = 0;

  function attr(node, name, value) { node.setAttribute(name, String(value)); }

  function option(el, name, fallback) {
    var v = el.getAttribute("data-" + name);
    if (v === null || v === "") return fallback;
    var n = parseFloat(v);
    return isFinite(n) ? n : fallback;
  }

  function choice(el, name, fallback) {
    return el.getAttribute("data-" + name) || fallback;
  }

  function settings(el) {
    return {
      borderRadius: option(el, "border-radius", 20),
      borderWidth: option(el, "border-width", 0.07),
      brightness: option(el, "brightness", 50),
      opacity: option(el, "opacity", 0.93),
      blur: option(el, "blur", 11),
      displace: option(el, "displace", 0.5),
      distortionScale: option(el, "distortion-scale", -180),
      redOffset: option(el, "red-offset", 0),
      greenOffset: option(el, "green-offset", 10),
      blueOffset: option(el, "blue-offset", 20),
      xChannel: choice(el, "x-channel", "R"),
      yChannel: choice(el, "y-channel", "G"),
      mixBlendMode: choice(el, "blend-mode", "difference"),
      saturation: option(el, "saturation", 1),
      frosted: el.getAttribute("data-glass") === "frosted"
    };
  }

  /* The same map the React component builds: red runs across X, blue down
     Y, and a blurred inner plate holds the middle of the glass calm. */
  function displacementMap(w, h, s, ids) {
    var edge = Math.min(w, h) * s.borderWidth * 0.5;
    var svg = [
      '<svg xmlns="http://www.w3.org/2000/svg" width="' + w + '" height="' + h + '" viewBox="0 0 ' + w + ' ' + h + '">',
      '<defs>',
      '<linearGradient id="' + ids.red + '" x1="100%" y1="0%" x2="0%" y2="0%">',
      '<stop offset="0%" stop-color="#0000"/><stop offset="100%" stop-color="red"/>',
      '</linearGradient>',
      '<linearGradient id="' + ids.blue + '" x1="0%" y1="0%" x2="0%" y2="100%">',
      '<stop offset="0%" stop-color="#0000"/><stop offset="100%" stop-color="blue"/>',
      '</linearGradient>',
      '<filter id="' + ids.soft + '" filterUnits="userSpaceOnUse" x="0" y="0" width="' + w + '" height="' + h + '" color-interpolation-filters="sRGB">',
      '<feGaussianBlur stdDeviation="' + s.blur + '"/>',
      '</filter>',
      '</defs>',
      '<rect x="0" y="0" width="' + w + '" height="' + h + '" fill="black"/>',
      '<rect x="0" y="0" width="' + w + '" height="' + h + '" rx="' + s.borderRadius + '" fill="url(#' + ids.red + ')"/>',
      '<rect x="0" y="0" width="' + w + '" height="' + h + '" rx="' + s.borderRadius + '" fill="url(#' + ids.blue + ')" style="mix-blend-mode:' + s.mixBlendMode + '"/>',
      '<rect x="' + edge + '" y="' + edge + '" width="' + Math.max(1, w - edge * 2) + '" height="' + Math.max(1, h - edge * 2) + '" rx="' + s.borderRadius + '" fill="hsl(0 0% ' + s.brightness + '% / ' + s.opacity + ')" filter="url(#' + ids.soft + ')"/>',
      '</svg>'
    ].join("");
    return "data:image/svg+xml," + encodeURIComponent(svg);
  }

  function svgEl(name, attrs) {
    var node = document.createElementNS(SVG_NS, name);
    if (attrs) Object.keys(attrs).forEach(function (key) { attr(node, key, attrs[key]); });
    return node;
  }

  function buildFilter(id) {
    var svg = svgEl("svg", { class: "glass-surface__filter", xmlns: SVG_NS, "aria-hidden": "true" });
    var defs = svgEl("defs");
    var filter = svgEl("filter", {
      id: id,
      "color-interpolation-filters": "sRGB",
      x: "0%", y: "0%", width: "100%", height: "100%"
    });

    var image = svgEl("feImage", {
      x: "0", y: "0", width: "100%", height: "100%",
      preserveAspectRatio: "none",
      result: "map"
    });

    function channel(name, result, matrix) {
      var disp = svgEl("feDisplacementMap", {
        in: "SourceGraphic", in2: "map", result: "disp" + name
      });
      var color = svgEl("feColorMatrix", { in: "disp" + name, type: "matrix", values: matrix, result: result });
      filter.appendChild(disp);
      filter.appendChild(color);
      return disp;
    }

    var red = channel("Red", "red",
      "1 0 0 0 0  0 0 0 0 0  0 0 0 0 0  0 0 0 1 0");
    var green = channel("Green", "green",
      "0 0 0 0 0  0 1 0 0 0  0 0 0 0 0  0 0 0 1 0");
    var blue = channel("Blue", "blue",
      "0 0 0 0 0  0 0 0 0 0  0 0 1 0 0  0 0 0 1 0");

    filter.insertBefore(image, filter.firstChild);
    filter.appendChild(svgEl("feBlend", { in: "red", in2: "green", mode: "screen", result: "rg" }));
    filter.appendChild(svgEl("feBlend", { in: "rg", in2: "blue", mode: "screen", result: "output" }));
    var blur = svgEl("feGaussianBlur", { in: "output", stdDeviation: "0" });
    filter.appendChild(blur);
    defs.appendChild(filter);
    svg.appendChild(defs);

    return { svg: svg, image: image, red: red, green: green, blue: blue, blur: blur };
  }

  function enhance(el) {
    var id = "liquid-glass-" + (++seq);
    var s = settings(el);
    var nodes = buildFilter(id);
    el.appendChild(nodes.svg);

    if (!el.querySelector(".glass-surface__rim")) {
      var rim = document.createElement("span");
      rim.className = "glass-surface__rim";
      rim.setAttribute("aria-hidden", "true");
      el.appendChild(rim);
    }
    if (!el.querySelector(".glass-surface__sheen")) {
      var sheen = document.createElement("span");
      sheen.className = "glass-surface__sheen";
      sheen.setAttribute("aria-hidden", "true");
      el.appendChild(sheen);
    }

    el.style.setProperty("--glass-frost", String(s.backgroundOpacity === undefined ? s.opacity : s.backgroundOpacity));
    el.style.setProperty("--glass-saturation", String(s.saturation));
    el.style.setProperty("--glass-radius", s.borderRadius + "px");

    var supported = s.frosted ? false : (function () {
      var probe = document.createElement("div");
      probe.style.backdropFilter = "url(#" + id + ")";
      return probe.style.backdropFilter !== "";
    })();

    if (!supported) {
      el.classList.add("glass-surface--fallback");
      return;
    }

    el.style.backdropFilter = "url(#" + id + ")";
    el.style.webkitBackdropFilter = "url(#" + id + ")";

    var ids = {
      red: id + "-red-grad",
      blue: id + "-blue-grad",
      soft: id + "-soft"
    };

    function apply() {
      var rect = el.getBoundingClientRect();
      var w = Math.max(1, Math.round(rect.width || el.offsetWidth || 200));
      var h = Math.max(1, Math.round(rect.height || el.offsetHeight || 80));
      attr(nodes.image, "href", displacementMap(w, h, s, ids));
      attr(nodes.red, "scale", s.distortionScale + s.redOffset);
      attr(nodes.green, "scale", s.distortionScale + s.greenOffset);
      attr(nodes.blue, "scale", s.distortionScale + s.blueOffset);
      attr(nodes.red, "xChannelSelector", s.xChannel);
      attr(nodes.red, "yChannelSelector", s.yChannel);
      attr(nodes.green, "xChannelSelector", s.xChannel);
      attr(nodes.green, "yChannelSelector", s.yChannel);
      attr(nodes.blue, "xChannelSelector", s.xChannel);
      attr(nodes.blue, "yChannelSelector", s.yChannel);
      attr(nodes.blur, "stdDeviation", s.displace);
    }

    apply();
    if ("ResizeObserver" in window) {
      var observer = new ResizeObserver(apply);
      observer.observe(el);
    } else {
      window.addEventListener("resize", apply, { passive: true });
    }
  }

  function start() {
    Array.prototype.forEach.call(document.querySelectorAll(".glass-surface"), enhance);
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start, { once: true });
  else start();
})();
