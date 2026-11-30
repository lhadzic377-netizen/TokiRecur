/* Small, self-contained landing-page components. No framework, no build. */
(function () {
  'use strict';

  function ready(fn) {
    if (document.readyState === 'loading') {
      document.addEventListener('DOMContentLoaded', fn, { once: true });
    } else {
      fn();
    }
  }

  /* The hit column in the benchmark tables is a datum, not decoration.
     Draw the bar from the cell's own number so it cannot drift from the
     table. Only runs once the table is on screen. */
  function benchBars() {
    var tables = document.querySelectorAll('.bench-panel table');
    if (!tables.length || !('IntersectionObserver' in window)) return;

    function fill(table) {
      Array.prototype.forEach.call(table.querySelectorAll('tbody tr'), function (row) {
        var cell = row.cells && row.cells[3];
        if (!cell) return;
        var value = parseFloat(cell.textContent);
        if (!Number.isFinite(value)) return;
        cell.style.setProperty('--bar', Math.max(0, Math.min(100, value)) + '%');
      });
    }

    var seen = new WeakSet();
    var observer = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (!entry.isIntersecting || seen.has(entry.target)) return;
        seen.add(entry.target);
        fill(entry.target);
        observer.unobserve(entry.target);
      });
    }, { threshold: 0.15 });
    Array.prototype.forEach.call(tables, function (t) { observer.observe(t); });
  }

  /* Spotlight border on cards for pointer devices. Motion-only; keyboard
     and touch users get the same static card. */
  function spotlights() {
    if (!window.matchMedia || !window.matchMedia('(pointer: fine)').matches) return;
    document.querySelectorAll('.os-card').forEach(function (card) {
      card.addEventListener('pointermove', function (event) {
        var rect = card.getBoundingClientRect();
        card.style.setProperty('--mx', ((event.clientX - rect.left) / rect.width * 100) + '%');
        card.style.setProperty('--my', ((event.clientY - rect.top) / rect.height * 100) + '%');
      }, { passive: true });
    });
  }

  /* Quick start: one terminal with two views instead of two identical
     blocks. Real ARIA tab semantics, arrow-key navigation included. */
  function quickTabs() {
    var tabs = Array.prototype.slice.call(document.querySelectorAll('.quick-tab'));
    if (!tabs.length) return;
    var panels = tabs.map(function (tab) { return document.getElementById(tab.getAttribute('aria-controls')); });

    function activate(index, focus) {
      tabs.forEach(function (tab, i) {
        var selected = i === index;
        tab.setAttribute('aria-selected', String(selected));
        tab.tabIndex = selected ? 0 : -1;
        if (panels[i]) {
          panels[i].hidden = !selected;
          if (selected) panels[i].classList.add('quick-panel');
          else panels[i].classList.remove('quick-panel');
        }
      });
      if (focus) tabs[index].focus();
    }

    tabs.forEach(function (tab, i) {
      tab.addEventListener('click', function () { activate(i, false); });
      tab.addEventListener('keydown', function (event) {
        var target = null;
        if (event.key === 'ArrowRight') target = (i + 1) % tabs.length;
        if (event.key === 'ArrowLeft') target = (i - 1 + tabs.length) % tabs.length;
        if (event.key === 'Home') target = 0;
        if (event.key === 'End') target = tabs.length - 1;
        if (target === null) return;
        event.preventDefault();
        activate(target, true);
      });
    });
  }

  /* The summary strip reads the active table, so its numbers cannot drift
     from the rows underneath. */
  function benchSummary() {
    var summary = document.querySelector('.bench-summary');
    var picker = summary && summary.parentElement;
    if (!summary || !picker) return;
    var out = {
      ttft: summary.querySelector('[data-bench="ttft"]'),
      prefill: summary.querySelector('[data-bench="prefill"]'),
      hit: summary.querySelector('[data-bench="hit"]')
    };

    function value(text) {
      var n = parseFloat(String(text).replace(/[^0-9.+-]/g, ''));
      return Number.isFinite(n) ? n : null;
    }

    function delta(n) {
      if (n === null) return '—';
      return (n >= 0 ? '+' : '') + n.toFixed(1) + '%';
    }

    function update() {
      var panel = picker.querySelector('.bench-panel:not([hidden])');
      if (!panel) return;
      var bestT = null;
      var bestP = null;
      var hits = [];
      Array.prototype.forEach.call(panel.querySelectorAll('tbody tr'), function (row) {
        if (!row.cells || row.cells.length < 4) return;
        var t = value(row.cells[1].textContent);
        var p = value(row.cells[2].textContent);
        var h = value(row.cells[3].textContent);
        if (t !== null && (bestT === null || t > bestT)) bestT = t;
        if (p !== null && (bestP === null || p > bestP)) bestP = p;
        if (h !== null) hits.push(h);
      });
      var mean = hits.length ? hits.reduce(function (a, b) { return a + b; }, 0) / hits.length : null;
      if (out.ttft) out.ttft.textContent = delta(bestT);
      if (out.prefill) out.prefill.textContent = delta(bestP);
      if (out.hit) out.hit.textContent = mean === null ? '—' : mean.toFixed(1) + '%';
    }

    picker.addEventListener('click', function (event) {
      if (event.target.closest('.bench-tab')) update();
    });
    picker.addEventListener('keydown', function (event) {
      if (!event.target.closest('.bench-tab')) return;
      if (['ArrowRight', 'ArrowLeft', 'Home', 'End'].indexOf(event.key) === -1) return;
      requestAnimationFrame(update);
    });
    update();
  }

  ready(function () {
    benchBars();
    benchSummary();
    spotlights();
    quickTabs();
  });
})();
