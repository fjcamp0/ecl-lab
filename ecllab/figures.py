"""
figures.py — the app's figures as files: Altair charts to SVG and PNG, images to PNG.

Charts are rendered by vl-convert from their Vega-Lite specification, so the files are the
charts as drawn in the app (vector SVG with editable text, and PNG at 300 dpi). Images (the
map, the region on its frame) are rasters already and are written as PNG only.

Inputs:  {name: altair chart | PIL image}.
Outputs: render() → {"figures/<name>.svg" | ".png": bytes}.
"""

from __future__ import annotations

import io

PNG_SCALE = 300 / 72  # Vega-Lite draws at 72 px per inch; this gives 300 dpi


def render(figs: dict) -> dict[str, bytes]:
    """SVG and PNG bytes for every chart, PNG for every image."""
    import vl_convert as vlc
    from PIL import Image

    out = {}
    for name, fig in figs.items():
        if isinstance(fig, Image.Image):
            buf = io.BytesIO()
            fig.save(buf, format="PNG", dpi=(300, 300))
            out[f"figures/{name}.png"] = buf.getvalue()
            continue
        spec = fig.to_json()
        out[f"figures/{name}.svg"] = vlc.vegalite_to_svg(spec).encode("utf-8")
        out[f"figures/{name}.png"] = vlc.vegalite_to_png(spec, scale=PNG_SCALE)
    return out
