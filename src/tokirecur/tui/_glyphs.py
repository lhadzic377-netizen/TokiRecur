"""Glyph fallbacks for classic Windows conhost.

Windows Terminal renders the TUI's geometric symbols. The classic
console host runs the same Textual app when VT is available, but its
default font lacks several of those code points and paints empty boxes.
This module swaps only those missing glyphs for one-cell ASCII
equivalents, and only while a classic-conhost session is running.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - typing only
    from rich.text import Text

_LEGACY_CONHOST = False

# Length-preserving map: Rich Text spans keep their offsets.
_LEGACY_MAP = str.maketrans({
    "\u25b8": ">",   # ▸ message/row separator
    "\u203a": ">",   # › think separator
    "\u21af": "~",   # ↯ raw badge
    "\u25be": "v",   # ▾ dropdown marker
    "\u25d0": "o",   # ◐ auth-required
    "\u21bb": "~",   # ↻ refresh
    "\u27f3": "~",   # ⟳ restarting
    "\u2581": ".",   # ▁ sparkline blocks missing from the font
    "\u2582": ":",
    "\u2583": "-",
    "\u2584": "=",
    "\u2585": "+",
    "\u2586": "*",
    "\u2587": "#",
})


def set_legacy_conhost(value: bool) -> None:
    global _LEGACY_CONHOST
    _LEGACY_CONHOST = bool(value)


def is_legacy_conhost_mode() -> bool:
    return _LEGACY_CONHOST


def translate(text: str) -> str:
    if not _LEGACY_CONHOST or not text:
        return text
    return text.translate(_LEGACY_MAP)


def localize_text(text: Text) -> Text:
    """Translate a Rich Text in place-safe form, preserving its spans."""
    if not _LEGACY_CONHOST:
        return text
    plain = text.plain
    localized = plain.translate(_LEGACY_MAP)
    if localized == plain:
        return text
    from rich.text import Text

    clone = Text(
        localized,
        style=text.style,
        justify=text.justify,
        overflow=text.overflow,
        no_wrap=text.no_wrap,
        end=text.end,
        tab_size=text.tab_size,
    )
    clone.spans = list(text.spans)
    return clone
