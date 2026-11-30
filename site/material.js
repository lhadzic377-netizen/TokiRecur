/* ==========================================================================
   SURFACE · the small amount of behaviour the design actually needs
   --------------------------------------------------------------------------
   Three quiet enhancements, each with a plain fallback:

     01  a progress rail under the top bar
     02  a soft light that follows the pointer across a panel
   There is no tilt, no canvas, no texture and no animation loop. Everything
   is a CSS custom property written on pointer or scroll input.
   ========================================================================== */

(function () {
  "use strict";

  var doc = document;
  var root = doc.documentElement;
  var reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function clamp(v, lo, hi) { return v < lo ? lo : v > hi ? hi : v; }

  /* ── 01 · progress rail ───────────────────────────────────────────────── */

  function progressRail() {
    var bar = doc.querySelector(".topbar");
    if (!bar || reduced) return;

    var rail = doc.createElement("div");
    rail.className = "material-rail";
    rail.setAttribute("aria-hidden", "true");
    rail.innerHTML = '<span class="material-rail__fill"></span>';
    bar.appendChild(rail);

    var fill = rail.querySelector(".material-rail__fill");
    var pending = false;

    function paint() {
      var travel = Math.max(1, doc.documentElement.scrollHeight - window.innerHeight);
      var at = clamp(window.scrollY / travel, 0, 1);
      fill.style.transform = "scaleX(" + at.toFixed(4) + ")";
      rail.style.setProperty("--rail-at", (at * 100).toFixed(2) + "%");
      pending = false;
    }

    function request() {
      if (!pending) {
        pending = true;
        requestAnimationFrame(paint);
      }
    }

    window.addEventListener("scroll", request, { passive: true });
    window.addEventListener("resize", request, { passive: true });
    paint();
  }

  /* ── 02 · surface light ───────────────────────────────────────────────── */

  /* One radial highlight, written as two percentages. The CSS keeps it at
     low opacity and removes it entirely under reduced motion. */
  function surfaceLight() {
    if (reduced || !window.matchMedia("(hover: hover)").matches) return;

    var selector = ".l-panel, .os-card, .bench-summary > div, .l-close-card, .l-quick-update";
    var nodes = doc.querySelectorAll(selector);

    Array.prototype.forEach.call(nodes, function (node) {
      var frame = 0;
      var x = 50;
      var y = 0;

      node.addEventListener("pointermove", function (event) {
        var box = node.getBoundingClientRect();
        x = clamp(((event.clientX - box.left) / box.width) * 100, 0, 100);
        y = clamp(((event.clientY - box.top) / box.height) * 100, 0, 100);
        if (frame) return;
        frame = requestAnimationFrame(function () {
          node.style.setProperty("--sx", x.toFixed(1) + "%");
          node.style.setProperty("--sy", y.toFixed(1) + "%");
          frame = 0;
        });
      });

      node.addEventListener("pointerleave", function () {
        node.style.setProperty("--sx", "50%");
        node.style.setProperty("--sy", "0%");
      });
    });
  }

  /* ── bootstrap ────────────────────────────────────────────────────────── */

  function start() {
    root.classList.add("js-material");
    progressRail();
    surfaceLight();
  }

  if (doc.readyState === "loading") doc.addEventListener("DOMContentLoaded", start, { once: true });
  else start();
})();
