"""
eval_page.py
============
The evaluator: one page that runs the compiled filter graph over a whole
validation set and reads the result out of a canvas.

WHAT THIS MEASURES, AND WHAT IT DOES NOT. This is browser fidelity -- does the
browser evaluate the compiled SVG network the way PyTorch evaluates the INT8
model. It is NOT the attack: a cross-origin `<iframe>` cannot go inside an SVG
`<image>`, so this page cannot represent cross-origin sourcing, and it never
claims to. The attack arrangement is measured separately by `run_xo_100.py`,
which renders the SAME graph through `backdrop-filter` over a real cross-origin
frame, on a seeded N=100 sample, and reports the agreement between the two.

WHY NOT THE CSS PATH FOR EVERYTHING. Measured: tiling `backdrop-filter` chains
costs 62-99 s per image at every tile count, because each screenshot
re-rasterizes the whole page and nothing is cached between captures. The blob
path costs 12.1 s/img on the face chain (400 images in 4833.7 s) and under 4.9 s/img on cup. Same graph,
7-20x the throughput.

MECHANISM, per image, sequentially, all in the browser:

    fetch(png) -> FileReader data URI
      -> <svg width=W height=H><defs>DEFS</defs>
           <image href="data:..." width=W height=H
                  style="image-rendering:pixelated" filter="CHAIN"/></svg>
      -> Blob -> createObjectURL -> new Image() -> drawImage -> getImageData

Generalized from the cup batch-inference routine (proven on
cup) with the readback the cats/dogs notebook used for the recorded 97.12%
(`KittenStealingGeneric.ipynb:5798-5819`).

TWO READBACK MODES:

  'logits'  the two class logit tiles, at (0,0) and (cols,0), R channel,
            dequantized in-page as `(pixel - out_zp) * out_scale`. The terminal
            decision filter is deliberately NOT in the chain: the rendered
            binary decision is measured in the cross-origin runs, and reading
            logits here gives both the argmax agreement and a continuous
            per-image comparison against PyTorch.
  'grid'    the whole cols x rows pooled grid (face), 3 values per pack as
            R,G,B -- the input to the offline pair scoring.

LOAD-BEARING DETAILS, each of which was a bug once:

  * every backbone filter carries its own large `userSpaceOnUse` region
    (`fw x fh`, falling back to `global_max`). Applying the chain without those
    regions clipped the intermediate pack grids and gave 53% accuracy.
  * `${N/dpr}` is resolved against the observed DPR. The SVG viewBox and
    geometry are scaled by the same factor, keeping the graph on the same
    integer device-pixel grid at fractional desktop scaling.
  * `image-rendering:pixelated`, or the rasterizer resamples the source.
"""
import json
import re


def resolve_dpr(xml, dpr):
    """Resolve the generators' `${.../dpr}` placeholders for a numeric DPR.

    A blob-rendered SVG document has no CSS context, so unlike the interactive
    pages these sometimes need to be resolved before the string reaches the
    browser. Passing ``None`` preserves the JavaScript template expressions for
    runtime resolution in a headed page.
    """
    if dpr is None:
        return xml
    dpr = float(dpr)
    if not dpr > 0:
        raise ValueError(f'dpr must be positive, got {dpr!r}')

    def _ev(m):
        expr = m.group(1).replace('dpr', repr(dpr))
        try:
            return str(eval(expr, {'__builtins__': {}}, {}))
        except Exception:
            return m.group(0)

    return re.sub(r'\$\{([^}]*)\}', _ev, xml)


def bake_dpr1(xml):
    """Backward-compatible resolver for frozen DPR-1 evidence paths."""
    return resolve_dpr(xml, 1)


def build_defs(gen, extra_prefix_xml='', *, dpr=1):
    """Every filter, each with its own declared region. Order is chain order."""
    if not gen._filters:
        raise AssertionError('call gen.generate(head) before building the page')
    defs = resolve_dpr(extra_prefix_xml, dpr)
    for fid, body, fw, fh in gen._filters:
        if not fw or not fh:
            fw, fh = gen.global_max_w, gen.global_max_h
        width = f'${{{fw}/dpr}}' if dpr is None else str(fw / float(dpr))
        height = f'${{{fh}/dpr}}' if dpr is None else str(fh / float(dpr))
        defs += (f'<filter id="{fid}" x="0" y="0" width="{width}" height="{height}" '
                 f'filterUnits="userSpaceOnUse" color-interpolation-filters="sRGB">'
                 f'{resolve_dpr(body, dpr)}</filter>')
    return defs


def build_eval_page(gen, image_paths, *, mode, defs, chain_ids,
                    canvas_w, canvas_h, tiles=None, cols=None, rows=None,
                    out_scale=None, out_zp=None, source_w=None, source_h=None,
                    title='SVG evaluator', show_results=False):
    """The page. Returns HTML.

    mode        'logits' -> `tiles`, `out_scale`, `out_zp` required
                'grid'   -> `cols`, `rows` required
    chain_ids   filter ids in application order; a resize filter, if any, is
                simply the first id in this list
    canvas_w/h  the SVG viewport and the canvas drawn from it
    source_w/h  the `<image>` box; defaults to the canvas
    """
    if mode == 'logits':
        if not tiles or out_scale is None or out_zp is None:
            raise ValueError("mode 'logits' needs tiles, out_scale and out_zp")
    elif mode == 'grid':
        if not cols or not rows:
            raise ValueError("mode 'grid' needs cols and rows")
    else:
        raise ValueError(f'unknown mode {mode!r}')

    src_w = source_w or canvas_w
    src_h = source_h or canvas_h
    chain = ' '.join(f'url(#{fid})' for fid in chain_ids)
    defs_js = defs.replace('\\', '\\\\').replace('`', '\\`')

    cfg = json.dumps({
        'mode': mode, 'canvasW': canvas_w, 'canvasH': canvas_h,
        'srcW': src_w, 'srcH': src_h,
        'tiles': tiles or [], 'cols': cols or 0, 'rows': rows or 0,
        'outScale': out_scale, 'outZp': out_zp, 'showResults': show_results,
    })

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>{title}</title>
<style>
 body {{ background:#111; color:#eee; font:14px/1.5 monospace; padding:16px; }}
 #log {{ white-space:pre; color:#0f0; }}
 #err {{ white-space:pre; color:#f66; }}
</style>
</head>
<body>
<h3>{title}</h3>
<div id="log">idle</div>
<pre id="results"></pre>
<div id="err"></div>
<script>
const CFG   = {cfg};
const dpr   = window.devicePixelRatio || 1;
const DEFS  = `{defs_js}`;
const CHAIN = "{chain}";
const PATHS = {json.dumps(list(image_paths))};

const canvas = document.createElement('canvas');
canvas.width = CFG.canvasW; canvas.height = CFG.canvasH;
const ctx = canvas.getContext('2d', {{ willReadFrequently: true }});

async function imageData(src) {{
    if (src.startsWith('data:')) return src;
    const resp = await fetch(src + '?t=' + Date.now());
    if (!resp.ok) throw new Error('fetch failed: ' + resp.status);
    const blob = await resp.blob();
    return new Promise((res, rej) => {{
        const r = new FileReader();
        r.onloadend = () => res(r.result);
        r.onerror = rej;
        r.readAsDataURL(blob);
    }});
}}

async function renderOne(src) {{
    const b64 = await imageData(src);
    const svg = '<svg xmlns="http://www.w3.org/2000/svg" '
              + 'width="' + CFG.canvasW + '" height="' + CFG.canvasH + '" '
              + 'viewBox="0 0 ' + (CFG.canvasW / dpr) + ' ' + (CFG.canvasH / dpr) + '">'
              + '<defs>' + DEFS + '</defs>'
              + '<image href="' + b64 + '" width="' + (CFG.srcW / dpr) + '" '
              + 'height="' + (CFG.srcH / dpr) + '" '
              + 'style="image-rendering:pixelated" filter="' + CHAIN + '"/></svg>';
    const url = URL.createObjectURL(new Blob([svg], {{type: 'image/svg+xml;charset=utf-8'}}));
    try {{
        const img = await new Promise((res, rej) => {{
            const i = new Image();
            i.onload = () => res(i);
            i.onerror = () => rej(new Error('SVG render failed'));
            i.src = url;
        }});
        ctx.clearRect(0, 0, CFG.canvasW, CFG.canvasH);
        ctx.drawImage(img, 0, 0);
        if (CFG.mode === 'logits') {{
            // Class 0 at (0,0), class 1 at (cols,0); R channel holds the
            // quantized logit, folded zero-point and all.
            const raw = CFG.tiles.map(t => ctx.getImageData(t[0], t[1], 1, 1).data[0]);
            return {{
                raw: raw,
                logits: raw.map(v => (v - CFG.outZp) * CFG.outScale),
            }};
        }}
        const px = ctx.getImageData(0, 0, CFG.cols, CFG.rows).data;
        const vals = [];
        for (let p = 0; p < CFG.cols * CFG.rows; p++) {{
            const gx = p % CFG.cols, gy = (p / CFG.cols) | 0;
            const i = (gy * CFG.cols + gx) * 4;
            vals.push(px[i], px[i + 1], px[i + 2]);
        }}
        return {{ values: vals }};
    }} finally {{ URL.revokeObjectURL(url); }}
}}

window.__rows = [];
window.__done = false;
window.__progress = '';

(async () => {{
    if (window.__fatal) {{ window.__done = true; return; }}
    const logEl = document.getElementById('log');
    const t0 = performance.now();
    for (let k = 0; k < PATHS.length; k++) {{
        try {{
            const r = await renderOne(PATHS[k]);
            window.__rows.push(Object.assign({{image: PATHS[k]}}, r));
            if (CFG.showResults && r.logits) {{
                document.getElementById('results').textContent =
                    'SVG output tiles (in order): ' + r.logits.map(v => v.toFixed(6)).join(', ');
            }}
        }} catch (e) {{
            window.__rows.push({{image: PATHS[k], error: String(e)}});
            const label = PATHS[k].startsWith('data:') ? 'Embedded image' : PATHS[k];
            document.getElementById('err').textContent += label + ': ' + e + '\\n';
        }}
        const el = (performance.now() - t0) / 1000;
        window.__progress = (k + 1) + '/' + PATHS.length + '  '
                          + el.toFixed(1) + 's  ' + (el / (k + 1)).toFixed(3) + 's/img';
        if ((k + 1) % 5 === 0 || k + 1 === PATHS.length) logEl.textContent = window.__progress;
    }}
    window.__elapsed_s = (performance.now() - t0) / 1000;
    window.__done = true;
}})();
</script>
</body>
</html>
"""
