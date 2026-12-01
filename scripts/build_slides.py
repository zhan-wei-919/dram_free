#!/usr/bin/env python3
"""Inline the SVG figures into slides/template.html -> dram_free_academic_slides.html."""
import base64
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "results" / "formal2" / "figures"
html = (ROOT / "slides" / "template.html").read_text("utf-8")
used = []


def figure(m):
    name, width, caption = m.group(1), m.group(2), m.group(3)
    used.append(name)
    svg = base64.b64encode((FIGS / f"{name}.svg").read_bytes()).decode()
    num = len(used)
    alt = re.sub(r"<[^>]+>", "", caption)
    return (
        f'<figure style="width:{width}px"><img src="data:image/svg+xml;base64,{svg}" alt="{alt}">'
        f"<figcaption><b>图 {num}</b>　{caption}</figcaption></figure>"
    )


html = re.sub(r"\{\{fig\|([^|]+)\|(\d+)\|(.+?)\}\}", figure, html)
available = {p.stem for p in FIGS.glob("*.svg")}
assert set(used) == available and len(used) == len(available), available ^ set(used)
assert "{{" not in html.split("<script>")[0]
out = ROOT / "dram_free_academic_slides.html"
out.write_text(html, "utf-8")
print(f"{out.name}: {len(used)} figures, {out.stat().st_size / 1e6:.2f} MB")
