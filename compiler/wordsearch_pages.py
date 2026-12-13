"""Compute-only Word Search HTML page builders."""
from __future__ import annotations
import html
import json
from pathlib import Path
from wordsearch_graph import full28_filter
OUT=Path(__file__).resolve().parents[1]/"models/wordsearch/artifacts/fixed_codebook127"

def build_full28_page(bit: int, words: list[str], specs: dict,
                      thresholds: dict[str, float], pages: list[Path]) -> tuple[Path, int]:
    """Write the operational 28x9 SOTA graph and its readable SVG."""
    filter_xml = full28_filter(words, specs, thresholds)
    page_uris = [path.resolve().as_uri() for path in pages]
    document = f'''<!doctype html>
<html><head><meta charset="utf-8"><title>Fixed bit {bit} (28x9)</title>
<style>html,body{{margin:0;background:#000;overflow:hidden}}
#target{{display:block;width:600px;height:800px;filter:url(#bank)}}</style></head>
<body><svg width="0" height="0"><defs>{filter_xml}</defs></svg><img id="target">
<script>window.PAGES={json.dumps(page_uris)};
window.setPage=async i=>{{const im=document.getElementById('target');im.src=PAGES[i];
await im.decode();await new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)));
return true;}};</script></body></html>'''
    base = OUT / f"bit_{bit}.html"
    base.write_text(document, encoding="utf-8")
    (OUT / f"bit_{bit}_filter.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg">\n  <defs>\n    '
        + filter_xml + '\n  </defs>\n</svg>\n', encoding="utf-8")
    convolutions = sum(len(specs[word]["blocks"]) for word in words)
    return base, convolutions


def build_backdrop_viewer(base_path: Path, n_pages: int,
                          output_name: str, label: str) -> Path:
    """Use the published CNN compositor shape with the same SVG filter graph."""
    document = base_path.read_text(encoding="utf-8")
    # The base benchmark applies the bank directly to the IMG.  A backdrop
    # viewer must have exactly one inference path, so remove that declaration
    # before adding the sibling compositor layer below.
    document = document.replace("filter:url(#bank)", "filter:none", 1)
    controls = f'''<div id="controls">
  <strong>{label} — published CNN backdrop path</strong>
  <label>Page <input id="page" type="number" min="0" max="{n_pages - 1}" value="0"></label>
  <button id="previous" type="button">Previous</button>
  <button id="run" type="button">Run {label}</button>
  <button id="next" type="button">Next</button>
  <button id="toggle" type="button" disabled>Show original</button>
  <span id="status">Choose a page and press Run</span>
  <small>Same OR graph; only the rendering path changes from IMG filter to sibling backdrop-filter.</small>
</div>'''
    css = '''
#controls{position:relative;z-index:2;box-sizing:border-box;min-height:82px;padding:12px 14px;
  background:#141820;color:#fff;border-bottom:1px solid #667;font:14px system-ui,sans-serif}
#controls input{width:65px}#controls button{margin-left:6px;cursor:pointer}
#status{margin-left:12px;color:#9fd3ff;font-weight:600}#controls small{display:block;margin-top:7px;color:#c8ced8}
#source-stage{position:relative;width:600px;height:800px;overflow:hidden;background:#000}
#target{display:block;width:600px;height:800px;filter:none}
#pipeline-layer{position:absolute;inset:0;width:600px;height:800px;background:transparent;
  pointer-events:none;isolation:isolate;contain:layout paint;will-change:transform;
  -webkit-backdrop-filter:none;backdrop-filter:none}
body.filter-active:not(.original) #pipeline-layer{
  -webkit-backdrop-filter:url(#bank);backdrop-filter:url(#bank)}
'''
    document = document.replace("</style>", css + "</style>")
    document = document.replace('<img id="target">',
                                controls + '<div id="source-stage"><img id="target"><div id="pipeline-layer"></div></div>')
    interaction = '''<script>
const pageInput=document.getElementById('page'),status=document.getElementById('status');
const nextPaint=()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));
async function previewSelected(){
  const id=Math.max(0,Math.min(PAGES.length-1,Number(pageInput.value)||0));pageInput.value=id;
  document.body.classList.remove('filter-active');document.body.classList.add('original');
  document.getElementById('toggle').disabled=true;
  status.textContent='Loading original page '+id+'…';await window.setPage(id);
  status.textContent='Page '+id+' ready. Press Run to start backdrop inference.';
}
async function runSelected(){
  const id=Math.max(0,Math.min(PAGES.length-1,Number(pageInput.value)||0));pageInput.value=id;
  const button=document.getElementById('run');button.disabled=true;
  document.body.classList.remove('filter-active');document.body.classList.add('original');
  status.textContent='Loading page '+id+'…';await window.setPage(id);await nextPaint();
  status.textContent='Running backdrop OR-127…';
  const started=performance.now();document.body.classList.remove('original');
  document.body.classList.add('filter-active');await nextPaint();
  status.textContent='Page '+id+': two-RAF UI settle '+((performance.now()-started)/1000).toFixed(3)+' s';
  button.disabled=false;document.getElementById('toggle').disabled=false;
}
document.getElementById('run').onclick=runSelected;
document.getElementById('previous').onclick=()=>{pageInput.value=Math.max(0,(Number(pageInput.value)||0)-1);previewSelected()};
document.getElementById('next').onclick=()=>{pageInput.value=Math.min(PAGES.length-1,(Number(pageInput.value)||0)+1);previewSelected()};
document.getElementById('toggle').onclick=()=>{const original=document.body.classList.toggle('original');
  document.getElementById('toggle').textContent=original?'Show OR output':'Show original'};
</script>'''
    path = OUT / output_name
    path.write_text(document + interaction, encoding="utf-8")
    return path

