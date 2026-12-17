"""The generated terminal palette keeps the contract the TUI already has.

`tui/palette.py` is written by `design/build.py` in the tokirecur-app repo from its token
file. This repo cannot read that file, so the test pins what the terminal depends on: the same
keys as the house palette in `tui/art.py`, valid colours, and text that can be read.
"""

import re

import pytest

from tokirecur.tui import art, palette

_HEX = re.compile(r"^#[0-9a-f]{6}$")


def _lum(hex_color: str) -> float:
    def ch(v: int) -> float:
        s = v / 255
        return s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4

    r, g, b = (int(hex_color[i : i + 2], 16) for i in (1, 3, 5))
    return 0.2126 * ch(r) + 0.7152 * ch(g) + 0.0722 * ch(b)


def _ratio(a: str, b: str) -> float:
    hi, lo = sorted((_lum(a), _lum(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


@pytest.mark.parametrize("name", ["DEFAULT_PALETTE", "LIGHT_PALETTE"])
def test_house_palettes_have_the_keys_art_expects(name):
    generated = getattr(palette, name)
    assert set(generated) == set(art.DEFAULT_PALETTE)
    assert all(_HEX.match(v) for v in generated.values()), generated


@pytest.mark.parametrize("name", ["DARK", "LIGHT"])
def test_every_token_is_an_opaque_terminal_colour(name):
    tokens = getattr(palette, name)
    assert tokens, "an empty theme"
    assert all(_HEX.match(v) for v in tokens.values())
    # A terminal has no alpha channel, so translucent tokens were flattened.
    assert "bg.canvas" in tokens and "text.primary" in tokens and "accent" in tokens


@pytest.mark.parametrize("name", ["DEFAULT_PALETTE", "LIGHT_PALETTE"])
def test_the_text_a_terminal_prints_is_readable_on_its_background(name):
    p = getattr(palette, name)
    assert _ratio(p["TEXT"], p["BG"]) >= 4.5
    assert _ratio(p["MUTED"], p["BG"]) >= 4.5
    assert _ratio(p["TEXT"], p["SURFACE"]) >= 4.5


def test_the_dark_house_palette_is_black_and_yellow():
    p = palette.DEFAULT_PALETTE
    assert p["YELLOW"] == "#ffd60a"
    assert _lum(p["BG"]) < 0.02
    assert _ratio(p["YELLOW"], p["BG"]) >= 3.0
