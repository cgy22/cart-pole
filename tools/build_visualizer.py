"""Assemble the self-contained GitHub Pages page.

    python -m tools.build_visualizer

Inlines the exported policy JSON, base64-encodes the report figures, and adds a
hand-drawn SVG favicon, so `index.html` is a single portable file with no
external requests (works offline and on GitHub Pages).
"""

from __future__ import annotations

import base64
from pathlib import Path

TEMPLATE = Path("viz/template.html")
POLICY = Path("viz/policy.json")
OUT = Path("index.html")

IMAGES = {
    "__IMG_REWARD__": "figs/reward_curve.png",
    "__IMG_LONG__": "figs/long_horizon.png",
    "__IMG_LOSS__": "figs/loss_curve.png",
    "__IMG_TRAJ__": "figs/trajectory.png",
    "__IMG_DEMO__": "figs/demo.gif",
}

# Own glyph: dark rounded tile, a cart, a tilted pole and a hinge dot.
# Nothing borrowed from any third-party icon set.
FAVICON_SVG = (
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'>"
    "<rect width='64' height='64' rx='14' fill='#0b1220'/>"
    "<line x1='9' y1='51' x2='55' y2='51' stroke='#3b4d68' stroke-width='3' stroke-linecap='round'/>"
    "<rect x='21' y='39' width='22' height='12' rx='3.5' fill='#e2e8f0'/>"
    "<circle cx='27' cy='51' r='2.6' fill='#93a4bb'/>"
    "<circle cx='37' cy='51' r='2.6' fill='#93a4bb'/>"
    "<line x1='32' y1='43' x2='43' y2='13' stroke='#f7975a' stroke-width='5.5' stroke-linecap='round'/>"
    "<circle cx='32' cy='43' r='3.4' fill='#60a5fa'/>"
    "</svg>"
)


def data_uri(path: Path) -> str:
    mime = {"png": "image/png", "gif": "image/gif", "jpg": "image/jpeg"}[path.suffix.lstrip(".")]
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def favicon_uri() -> str:
    raw = base64.b64encode(FAVICON_SVG.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{raw}"


def main() -> None:
    html = TEMPLATE.read_text(encoding="utf-8")
    html = html.replace("__POLICY_JSON__", POLICY.read_text(encoding="utf-8"))
    html = html.replace("__FAVICON__", favicon_uri())

    for token, rel in IMAGES.items():
        path = Path(rel)
        if not path.exists():
            print(f"[warn] missing image {path}, leaving placeholder")
            continue
        html = html.replace(token, data_uri(path))
        print(f"inlined {path}")

    OUT.write_text(html, encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size/1024/1024:.2f} MB, favicon inlined)")


if __name__ == "__main__":
    main()
