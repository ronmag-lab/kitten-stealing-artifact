"""Build the seven fixed OR-64 filters and headed viewers for the codebook."""
from __future__ import annotations

import html
import json
from pathlib import Path

import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"compiler"))
from wordsearch_graph import full28_filter
import wordsearch_pages as detector
from wordsearch_pages import build_full28_page


HERE = Path(__file__).resolve().parents[1]
DATASET = HERE / "artifacts" / "canonical_600x800"
OUT = HERE / "artifacts" / "fixed_codebook127"




def main() -> None:
    manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    specs = json.loads((OUT / "split7x9_kernels.json").read_text(encoding="utf-8"))
    threshold_data = json.loads((OUT / "per_word_thresholds.json").read_text(encoding="utf-8"))
    thresholds = {word: float(value) for word, value in threshold_data["thresholds"].items()}
    pages = [(DATASET / page["image"]).resolve() for page in manifest["pages"]]
    page_source = {"pages": pages}

    rows = []
    old_out = detector.OUT
    detector.OUT = OUT
    try:
        for bit, words in enumerate(manifest["bit_groups"]):
            base, convolutions = build_full28_page(bit, words, specs, thresholds, pages)
            viewer = detector.build_backdrop_viewer(
                base, len(pages), output_name=f"bit_{bit}_viewer.html",
                label=f"Fixed codebook bit {bit} OR-64")
            rows.append((bit, convolutions, viewer.name))
    finally:
        detector.OUT = old_out

    table = "\n".join(
        f'<tr><td>{bit}</td><td>{convolutions}</td>'
        f'<td><a href="{html.escape(viewer)}" target="_blank">Open bit {bit}</a></td></tr>'
        for bit, convolutions, viewer in rows)
    (OUT / "index.html").write_text(f'''<!doctype html><meta charset="utf-8">
<title>Fixed 127-word encoder</title>
<style>body{{font:16px system-ui;max-width:850px;margin:32px auto}}td,th{{padding:8px 14px;
border:1px solid #bbb}}table{{border-collapse:collapse}}</style>
<h1>Fixed 127-word / 7-bit encoder</h1>
<p>The same seven OR-64 filters apply to all 329 canonical pages. Open and close one
viewer at a time. Enter the same page number in every viewer and collect bits 0--6.</p>
<p>Ground truth: 254 pages contain exactly one codebook word; 75 contain none;
no page contains multiple codebook words.</p>
<table><tr><th>Bit (LSB=0)</th><th>28x9 convolutions</th><th>Viewer</th></tr>{table}</table>
''', encoding="utf-8")
    print(OUT / "index.html")


if __name__ == "__main__":
    main()
