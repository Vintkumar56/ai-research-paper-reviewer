"""C5: the look comes from .streamlit/config.toml (no custom CSS) and works offline."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))


def _luminance(hex_color: str) -> float:
    def ch(v: int) -> float:
        c = v / 255
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (int(hex_color.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4))
    return 0.2126 * ch(r) + 0.7152 * ch(g) + 0.0722 * ch(b)


def contrast(a: str, b: str) -> float:
    hi, lo = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def test_toolbar_is_minimal_so_there_is_no_deploy_button():
    assert CONFIG["client"]["toolbarMode"] == "minimal"


def test_inter_is_self_hosted_with_its_licence():
    theme = CONFIG["theme"]
    assert theme["font"] == "Inter"
    [face] = theme["fontFaces"]
    assert face["family"] == "Inter" and face["url"].startswith("app/static/")
    assert CONFIG["server"]["enableStaticServing"] is True
    static = ROOT / "src" / "ui" / "static"  # Streamlit serves the folder next to the app script
    assert (static / face["url"].removeprefix("app/static/")).is_file()
    assert (static / "fonts" / "Inter-OFL.txt").read_text(encoding="utf-8").count("SIL Open Font License")


def test_colours_are_readable():
    t = CONFIG["theme"]
    assert contrast(t["primaryColor"], "#ffffff") >= 4.5  # white text on primary buttons
    assert contrast(t["textColor"], t["backgroundColor"]) >= 7
    assert contrast(t["textColor"], t["secondaryBackgroundColor"]) >= 7
    for name in ("greenColor", "redColor", "orangeColor", "grayColor"):
        assert contrast(t[name], "#ffffff") >= 4.5, name


def test_app_uses_no_custom_css():
    src = (ROOT / "src" / "ui" / "app.py").read_text(encoding="utf-8")
    assert "unsafe_allow_html" not in src and "st.html" not in src and "<style" not in src
