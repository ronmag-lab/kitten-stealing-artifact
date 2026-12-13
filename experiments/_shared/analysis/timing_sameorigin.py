"""
timing_sameorigin.py
====================
SAME-ORIGIN inference time: how long the browser takes to evaluate the compiled
network once, when the page may simply look at its own pixels.

    same-origin inference time = performance.now() around

        decode(<blob SVG carrying the whole filter chain>)
        -> ctx.drawImage(decoded)
        -> ctx.getImageData(the logit tiles)

MECHANISM. Deliberately the one the repo's validated same-origin oracles use --
`compiler/eval_page.py:renderOne`, driven by `fidelity/run_eval.py` and
`fidelity/run_face_onepass.py` -- with a stopwatch around the render:

  * SVG viewport and canvas are the SOURCE size (face 178x218, cup 96x96,
    cats/dogs the JPEG's own size), not the stage. Filter regions are
    `userSpaceOnUse` and carry their own extents; the canvas does not need to
    cover them.
  * the chain is prefix (resize, where present) + backbone + head, and STOPS
    THERE. The terminal decision filter (`head.final_filter_xml`,
    `neural-logic-pipeline`) belongs to the cross-origin arrangement, where a
    screenshot of a flooded tile is the only readback available. Same-origin
    reads the logit tiles directly, so flooding a decision tile is work the
    same-origin attacker never does. `--with-terminal` measures it anyway, for
    the A/B.
  * readback is the two logit tiles at (0,0) and (cols,0), dequantized in-page as
    `(pixel - out_zp) * out_scale`, exactly as `eval_page` does.

DECISIONS, per model, the way that model's own driver decides:

  * cup / cats-dogs: argmax over the two dequantized logits, compared against
    `chain.reference(path)['pred']` -- `run_eval.py`'s svg_pred vs pt_pred.
  * face: `score = pos - neg + bias`, at the protocol's `scaled_svg_threshold`,
    compared against `run_face_onepass.torch_score` -- the comparison onepass
    reports as 14/15.

NOT the same quantity as anything else in this tree:

  * cross-origin inference time (`analysis/timing.py`, `bench_xo.py`,
    `xo/run_xo_face.py`) is a requestAnimationFrame settle measurement -- the
    attacker cannot read cross-origin pixels, so it times the browser being busy,
    and the graph runs as a `backdrop-filter` on the compositor. Same graph,
    different observable AND a different rasterizer. Never average or subtract.
  * `fidelity/run_eval.py`'s `s_per_img` is harness THROUGHPUT (fetch, FileReader,
    render, canvas readback, driver polling, per image), and the column is empty
    on every row anyway. It is not an inference time.

WHICH DECODE, AND WHY NOT `createImageBitmap`. Chrome 151 cannot decode an SVG
blob with `createImageBitmap`: it rejects with
`InvalidStateError: The source image could not be decoded`, on the first call and
every call. The same-origin demo page tries it and falls back to `new Image()` +
`URL.createObjectURL`, so every number that page has produced -- including the
platform table's published same-origin column -- came from the HTMLImageElement
path. This driver takes the same two paths in the same order and records which one
ran (`decode_path`); a run whose rows disagree about the path is rejected.

OTHER RULES, each of which otherwise yields a plausible wrong number:

  * headed real Chrome, no rendering flags. The observed desktop DPR is applied
    to the SVG and DOM geometry; `--force-device-scale-factor` remains forbidden.
  * the first render of a page is a WARM-UP: recorded with warmup=1 and excluded
    from the summary, never silently dropped.
  * EVERY RENDER GETS A FRESH CANVAS ELEMENT. Chrome demotes an accelerated 2d
    canvas to software once it has been read back, permanently, and the graphs
    differ wildly in what that costs: cup 785 ms -> 1417 ms, face ~1.8 s -> ~7 s.
    Reusing one canvas across a batch therefore reports cup's accelerated number
    and face's SOFTWARE number, and face lands ABOVE its own cross-origin time --
    which is how the defect was found. Idle does not recover it; replacing the
    element does. See `freshCanvas` in the page for the measured sequences.
  * a face probe image appears under several target identities, so the identity
    travels with the job and grades the row. Keying truth by filename alone grades
    against the wrong identity's head and threshold.

    python experiments/_shared/analysis/timing_sameorigin.py --model cup --n 122
    python experiments/_shared/analysis/timing_sameorigin.py --model catsdogs_nearest --n 100
    python experiments/_shared/analysis/timing_sameorigin.py --model face \
        --protocol <face fixed-FPR results .zip> \
        --manifest <face attack manifest .json>
"""
import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'compiler'))
sys.path.insert(0, str(PAPER / 'xo'))
sys.path.insert(0, str(PAPER / 'fidelity'))

import chains                        # noqa: E402
import eval_page                     # noqa: E402
import origins                       # noqa: E402

TILE = 200                           # bench_xo.TILE; only used by --with-terminal
TERMINAL_FID = 'neural-logic-pipeline'
VIEWPORT = 800                       # bench_xo.FIXED_VIEWPORT

FIELDS = ['model', 'image', 'identity', 'arm', 'gpu_canvas', 'repeat', 'warmup',
          'sop_ms', 'decode_ms', 'draw_ms', 'readback_ms', 'logit0', 'logit1',
          'score', 'svg_dec', 'true_dec', 'agree', 'decode_path', 'src_w', 'src_h',
          'readback']

# The in-page measurement. `t0` sits immediately before the decode and the span
# closes after getImageData, matching the same-origin demo's classify().
PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><title>%(title)s</title>
<style>body{background:#111;color:#eee;font:13px monospace;padding:12px}</style></head>
<body><div id="log">idle</div>
<!-- Defs in the document, exactly as xo_page.build_backdrop_page places them, so
     `ctx.filter = "url(#...) ..."` can resolve the chain. -->
<svg width="0" height="0" xmlns="http://www.w3.org/2000/svg"><defs id="runtime-defs"></defs></svg>
<canvas id="cv"></canvas>
<script>
const dpr = window.devicePixelRatio || 1;
const DEFS = `%(defs)s`;
const CHAIN = "%(chain)s";
const JOBS = %(jobs)s;
const REPEATS = %(repeats)d;
const TILES = %(tiles)s;
const OUT_SCALE = %(out_scale)r;
const OUT_ZP = %(out_zp)r;
const ARM = "%(arm)s";                       // 'ctx-filter' | 'blob-svg'
const READ_FREQUENTLY = %(read_frequently)s; // true forces a SOFTWARE canvas in Chrome

document.getElementById('runtime-defs').innerHTML = DEFS;

// `willReadFrequently: true` is Chrome's opt-out of GPU-backed canvas. eval_page.py
// sets it because it reads back thousands of times and times nothing; a timing page
// must not, or it measures Skia on the CPU.
const CTX_OPTS = READ_FREQUENTLY ? { willReadFrequently: true } : {};
let canvas = document.getElementById('cv');
let ctx = canvas.getContext('2d', CTX_OPTS);

// A FRESH canvas element per render, and the reason is the whole measurement.
//
// Chrome demotes an accelerated 2d canvas to SOFTWARE once it has seen the canvas
// read back, and the demotion sticks to that element for the rest of its life. On
// cup the two paths are 785 ms vs 1417 ms, so reusing one canvas cost little and the
// run looked flat. On face they are ~1.8 s vs ~7 s, so every render after the first
// measured the CPU rasterizer. Measured on this machine, one page, eight renders:
//   reused canvas   2244, 6439, 7650, 9200, 9383, 7335, 6890, 6545 ms
//   fresh canvas    2552, 1784, 1925, 1897, 1977, 2427, 1784, 1773 ms
// Idle time does not recover it (10 s between renders: still ~6.7 s) and it is not
// the document's second copy of the defs (dropping those: still ~7.1 s). Replacing
// the element is what escapes it.
//
// This is also what the attacker page does: it creates a canvas, renders once, reads
// once. A hot canvas on its Nth readback is an artifact of batching probes, not a
// property of the attack.
function freshCanvas(job) {
  const old = canvas;
  canvas = document.createElement('canvas');
  canvas.id = 'cv';
  old.parentNode.replaceChild(canvas, old);
  ctx = canvas.getContext('2d', CTX_OPTS);
  // Setting width/height RESETS the 2d context state, `filter` included, so the
  // chain has to be assigned after the resize, never before.
  canvas.width = job.w; canvas.height = job.h;
  canvas.style.width = (job.w / dpr) + 'px';
  canvas.style.height = (job.h / dpr) + 'px';
  ctx.clearRect(0, 0, job.w, job.h);
}

async function loadImage(src) {
  const im = new Image();
  im.src = src + '?t=' + Date.now();
  await im.decode();            // decode BEFORE the stopwatch: it is not inference
  return im;
}

async function dataUri(src) {
  const resp = await fetch(src + '?t=' + Date.now());
  if (!resp.ok) throw new Error('fetch failed: ' + resp.status);
  const blob = await resp.blob();
  return await new Promise((res, rej) => {
    const r = new FileReader();
    r.onloadend = () => res(r.result); r.onerror = rej;
    r.readAsDataURL(blob);
  });
}

// ARM 'ctx-filter': the cross-origin arrangement done on a canvas. The defs live in
// the document (as in xo_page.build_backdrop_page) and the SAME chain string is
// applied to the drawing surface, so the browser evaluates the graph during
// drawImage. This is what "applying the filter effect directly to a canvas" means.
async function timeCtxFilter(job, img) {
  freshCanvas(job);
  ctx.filter = CHAIN;
  if (ctx.filter !== CHAIN && ctx.filter.indexOf('url(') === -1) {
    throw new Error('ctx.filter rejected the chain list (got ' + ctx.filter + ')');
  }
  ctx.imageSmoothingEnabled = false;          // nearest, as image-rendering:pixelated
  const t0 = performance.now();
  ctx.drawImage(img, 0, 0, job.w, job.h);
  const t1 = performance.now();
  const raw = TILES.map(t => ctx.getImageData(t[0], t[1], 1, 1).data[0]);
  const t2 = performance.now();
  return { sop_ms: t2 - t0, decode_ms: 0, draw_ms: t1 - t0, readback_ms: t2 - t1,
           raw: raw, logits: raw.map(v => (v - OUT_ZP) * OUT_SCALE),
           decode_path: 'ctx.filter' };
}

// ARM 'blob-svg': filter inside an SVG image, then draw the finished raster in --
// eval_page.js:renderOne's mechanism. Kept for the A/B that shows what this arm
// costs relative to filtering the canvas itself.
async function timeBlobSvg(job, uri) {
  const svg = '<svg xmlns="http://www.w3.org/2000/svg" width="' + job.w + '" height="' + job.h + '" '
            + 'viewBox="0 0 ' + (job.w / dpr) + ' ' + (job.h / dpr) + '">'
            + '<defs>' + DEFS + '</defs>'
            + '<image href="' + uri + '" width="' + (job.w / dpr) + '" '
            + 'height="' + (job.h / dpr) + '" '
            + 'style="image-rendering:pixelated" filter="' + CHAIN + '"/></svg>';
  const blob = new Blob([svg], { type: 'image/svg+xml;charset=utf-8' });
  freshCanvas(job);

  // Chrome 151 rejects an SVG blob in createImageBitmap (InvalidStateError), so
  // the <img> branch is the one that runs -- same order the same-origin demo uses.
  let path = 'createImageBitmap', url = null, bmp;
  const t0 = performance.now();
  try {
    bmp = await createImageBitmap(blob);
  } catch (e) {
    path = 'img';
    window.__bitmap_error = String(e);
    url = URL.createObjectURL(blob);
    bmp = await new Promise((res, rej) => {
      const im = new Image();
      im.onload = () => res(im);
      im.onerror = () => rej(new Error('SVG render failed'));
      im.src = url;
    });
  }
  const t1 = performance.now();
  ctx.drawImage(bmp, 0, 0);
  const t2 = performance.now();
  const raw = TILES.map(t => ctx.getImageData(t[0], t[1], 1, 1).data[0]);
  const t3 = performance.now();
  if (url) URL.revokeObjectURL(url);
  return { sop_ms: t3 - t0, decode_ms: t1 - t0, draw_ms: t2 - t1, readback_ms: t3 - t2,
           raw: raw, logits: raw.map(v => (v - OUT_ZP) * OUT_SCALE), decode_path: path };
}

function envInfo() {
  let renderer = 'n/a', vendor = 'n/a';
  try {
    const c = document.createElement('canvas');
    const gl = c.getContext('webgl') || c.getContext('experimental-webgl');
    const dbg = gl && gl.getExtension('WEBGL_debug_renderer_info');
    if (dbg) {
      renderer = gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL);
      vendor = gl.getParameter(dbg.UNMASKED_VENDOR_WEBGL);
    }
  } catch (e) {}
  return { dpr: window.devicePixelRatio || 1, renderer: renderer, vendor: vendor,
           ua: navigator.userAgent, hw_concurrency: navigator.hardwareConcurrency || null,
           screen: screen.width + 'x' + screen.height };
}

window.__rows = [];
window.__done = false;
window.__env = envInfo();

(async () => {
  if (window.__fatal) { window.__done = true; return; }
  const logEl = document.getElementById('log');
  for (let j = 0; j < JOBS.length; j++) {
    const job = JOBS[j];
    let uri = null, img = null;
    try {
      if (ARM === 'ctx-filter') { img = await loadImage(job.name); }
      else { uri = await dataUri(job.name); }
    }
    catch (e) { window.__rows.push({ image: job.name, error: String(e) }); continue; }
    // repeat 0 is the warm-up: the first raster of a freshly parsed graph pays
    // one-off decode/compile costs that no later evaluation pays.
    for (let k = 0; k <= REPEATS; k++) {
      try {
        const r = ARM === 'ctx-filter' ? await timeCtxFilter(job, img)
                                       : await timeBlobSvg(job, uri);
        window.__rows.push(Object.assign({ image: job.name, repeat: k, warmup: k === 0 ? 1 : 0,
                                           src_w: job.w, src_h: job.h,
                                           identity: job.identity || '' }, r));
      } catch (e) {
        window.__rows.push({ image: job.name, repeat: k, error: String(e) });
      }
    }
    logEl.textContent = (j + 1) + '/' + JOBS.length;
  }
  window.__done = true;
})();
</script></body></html>
"""


def build_page(batch, repeats, title, arm, read_frequently):
    return PAGE % {
        'title': title,
        # The runtime template resolves every `${.../dpr}` expression once, then
        # installs the same defs for ctx.filter and the blob-SVG arm.
        'defs': batch['defs'].replace('\\', '\\\\').replace('`', '\\`'),
        'chain': ' '.join('url(#%s)' % fid for fid in batch['chain_ids']),
        'jobs': json.dumps(batch['jobs']),
        'repeats': repeats,
        'tiles': json.dumps(batch['tiles']),
        'out_scale': batch['out_scale'],
        'out_zp': batch['out_zp'],
        'arm': arm,
        'read_frequently': 'true' if read_frequently else 'false',
    }


def drain(page, timeout_ms):
    """Run one page to completion and return (rows, env).

    BOUNDED. `timeout=0` here used to mean "wait forever", and a page whose GPU
    process dies or whose chain wedges never sets `__done` -- the run then sat
    idle indefinitely with no output. The cap is sized from the batch's own render
    count by the caller; blowing it is a failed batch, not a slow one.
    """
    page.wait_for_function('window.__done === true', timeout=timeout_ms)
    fatal = page.evaluate('window.__fatal || null')
    if fatal:
        raise SystemExit(f'{fatal} (observed DPR: '
                         f'{page.evaluate("window.devicePixelRatio || 1")})')
    err = page.evaluate('window.__bitmap_error || null')
    if err:
        print(f'  createImageBitmap unavailable ({err}) -- decoding through <img>')
    return page.evaluate('window.__rows'), page.evaluate('window.__env')


def classify_batches(model, n, with_terminal):
    """cup / catsdogs_nearest, through the chain the fidelity driver uses.

    Population is `samples/<model>_100.csv` when present -- the same probe list
    `bench_xo.py` renders cross-origin, so the two time columns describe the same
    images.
    """
    chain = chains.load(model)
    gen, head = chain.gen, chain.head
    sample_csv = PAPER / 'samples' / f'{model}_100.csv'
    if sample_csv.exists():
        names = [r['image'] for r in csv.DictReader(open(sample_csv, encoding='utf-8'))]
        names = (names * (n // len(names) + 1))[:n]
    else:
        names = [p.name for p in chain.images(limit=n)]

    terminal_xml = head.final_filter_xml(TILE, TILE) if with_terminal else ''
    extra_ids = [TERMINAL_FID] if with_terminal else []
    tiles = [[0, 0]] if with_terminal else [list(t) for t in chain.logit_tiles]
    image_dir = Path(chain.image_dir)

    def one(defs, ids, jobs):
        return {'defs': defs, 'chain_ids': ids, 'jobs': jobs, 'tiles': tiles,
                'out_scale': chain.out_scale, 'out_zp': chain.out_zp}

    batches = []
    if chain.has_per_probe_geometry:
        # Each probe's resize filter is built for that JPEG's size, and its defs
        # are ~900 KB, so one page per probe rather than a defs map.
        for name in names:
            w, h = chain.source_size_for(name)
            defs = eval_page.build_defs(
                gen, extra_prefix_xml=chain.prefix_defs_for(name), dpr=None)
            batches.append(one(defs + terminal_xml, list(chain.chain_ids) + extra_ids,
                               [{'name': name, 'w': w, 'h': h}]))
    else:
        defs = eval_page.build_defs(gen, extra_prefix_xml=chain.prefix_defs, dpr=None)
        jobs = [{'name': nm, 'w': chain.source_w, 'h': chain.source_h} for nm in names]
        batches.append(one(defs + terminal_xml, list(chain.chain_ids) + extra_ids, jobs))

    white = chain.white_class

    def decide(row):
        """svg decision vs the INT8 model's, exactly as run_eval.py compares them."""
        ref = chain.reference(image_dir / row['image'])
        true_dec = int(ref['pred'] == white)
        if with_terminal:
            svg_dec = int(row['raw'][0] >= 128)
        else:
            lg = row['logits']
            svg_dec = int(chain.class_names[0 if lg[0] >= lg[1] else 1] == white)
        return svg_dec, true_dec, ''

    return image_dir, batches, decide


def face_batches(args):
    """face: the frozen fixed-FPR manifest, per-identity head, as run_face_onepass renders it."""
    import run_xo_face as rxf
    import run_face_onepass as onepass

    protocol, manifest = rxf.load_zip_artifacts(args.protocol)
    if args.manifest:
        external = json.loads(Path(args.manifest).read_text(encoding='utf-8'))
        if float(external['target_fpr']) != float(protocol['target_fpr']):
            raise SystemExit('external manifest targets a different FPR than the protocol')
        manifest = external
    scenarios = list(manifest['scenarios'])
    if args.n:
        scenarios = scenarios[:args.n]

    ctx = onepass.build_face_context(calibration_count=args.calibration_count,
                                     protocol_path=args.protocol)
    image_dir = Path(ctx.K.DEMO_FACES_DIR)

    grouped = {}
    for row in scenarios:
        grouped.setdefault(str(row['target_identity']), []).append(row)

    batches, scored = [], {}
    for identity, rows in grouped.items():
        gen, head, kpv, knv, bias, resize_xml, K = onepass.build_scored_gen(ctx, identity)
        defs = eval_page.build_defs(gen, extra_prefix_xml=resize_xml, dpr=None)
        chain_ids = ['resize-and-gray'] + list(gen.filter_chain_ids)
        protocol_head = ctx.protocol_heads.get(identity)
        threshold = float(protocol_head['scaled_svg_threshold']) if protocol_head else 0.0
        tiles = [[0, 0], [head.cols, 0]]
        if args.with_terminal:
            terminal_threshold = (float(protocol_head['final_filter_threshold'])
                                  if protocol_head else 0.5)
            defs += head.final_filter_xml(TILE, TILE, terminal_threshold)
            chain_ids = chain_ids + [TERMINAL_FID]
            tiles = [[0, 0]]
        # The same probe image is scored against several target identities, so the
        # identity travels with the job -- it selects the head AND the threshold.
        jobs = [{'name': r['probe_export_name'], 'w': rxf.SRC_W, 'h': rxf.SRC_H,
                 'identity': identity} for r in rows]
        batches.append({'defs': defs, 'chain_ids': chain_ids, 'jobs': jobs, 'tiles': tiles,
                        'out_scale': 1.0 / 255.0, 'out_zp': 0})
        for r in rows:
            tor, _p, _n = onepass.torch_score(ctx, K, image_dir / r['probe_export_name'],
                                              kpv, knv, bias)
            scored[(r['probe_export_name'], identity)] = (float(tor), float(bias), threshold)
        print(f'  identity {identity}: {len(jobs)} scenario(s) compiled', flush=True)

    def decide(row):
        """score = pos - neg + bias at the protocol threshold: run_face_onepass's formula."""
        key = (row['image'], row.get('identity') or None)
        tor, bias, threshold = scored[key]
        if args.with_terminal:
            return int(row['raw'][0] >= 128), int(tor >= threshold), ''
        pos, neg = row['logits'][0], row['logits'][1]
        score = pos - neg + bias
        return int(score >= threshold), int(tor >= threshold), round(score, 6)

    return image_dir, batches, decide


def summarize(rows, model, env, out_json, meta):
    """Medians over the measured (non-warm-up) rows."""
    measured = [r for r in rows if not int(r['warmup'])]
    paths = {r['decode_path'] for r in rows}
    if len(paths) > 1:
        raise SystemExit(f'rows disagree about the decode path ({sorted(paths)}): two '
                         f'mechanisms in one population, do not report it')
    if not measured:
        raise SystemExit('no measured rows (everything was warm-up?)')

    def stats(col):
        vals = sorted(float(r[col]) for r in measured)
        if len(vals) >= 4:
            q1, _med, q3 = statistics.quantiles(vals, n=4)
        else:
            q1, q3 = vals[0], vals[-1]
        return {'median': round(statistics.median(vals), 2),
                'q1': round(q1, 2), 'q3': round(q3, 2),
                'min': round(vals[0], 2), 'max': round(vals[-1], 2)}

    agree = sum(int(r['agree']) for r in measured)
    distinct = len({(r['logit0'], r['logit1']) for r in measured})
    summary = {
        'model': model,
        'n_probes': len({(r['image'], r['identity']) for r in measured}),
        'n_measurements': len(measured),
        'sop_ms': stats('sop_ms'),
        'decode_ms': stats('decode_ms'),
        'draw_ms': stats('draw_ms'),
        'readback_ms': stats('readback_ms'),
        'decode_path': paths.pop(),
        'readback': meta['readback'],
        'arm': meta['arm'],
        'gpu_canvas': meta['gpu_canvas'],
        'decision_agreement': f'{agree}/{len(measured)}',
        'distinct_logit_pairs': distinct,
        'metric': ('performance.now() around decode -> drawImage -> getImageData, over the '
                   'same page mechanism as compiler/eval_page.py:renderOne. Chrome cannot '
                   'decode an SVG blob with createImageBitmap, so the decode is the '
                   'HTMLImageElement path -- see decode_path.'),
        'env': env,
    }
    Path(out_json).write_text(json.dumps(summary, indent=2), encoding='utf-8')
    s, d = summary['sop_ms'], summary['decode_ms']
    print(f'\n--- same-origin inference time, {model} '
          f'({meta["arm"]}, {"GPU" if meta["gpu_canvas"] else "SOFTWARE"} canvas, '
          f'{meta["readback"]}) ---')
    print(f"  probes {summary['n_probes']}  measurements {summary['n_measurements']} "
          f'(warm-ups excluded)')
    print(f"  sop_ms      median {s['median']:8.2f}  IQR {s['q1']:.2f}-{s['q3']:.2f}  "
          f"min {s['min']:.2f}  max {s['max']:.2f}")
    print(f"  decode_ms   median {d['median']:8.2f}   draw {summary['draw_ms']['median']:.2f}"
          f"   readback {summary['readback_ms']['median']:.2f}   "
          f"(path: {summary['decode_path']})")
    print(f"  decision vs model: {summary['decision_agreement']}  "
          f"distinct logit pairs: {distinct}")
    print(f"  renderer: {env.get('renderer')}   dpr {env.get('dpr')}")
    print(f'  saved -> {out_json}')
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', required=True,
                    choices=['cup', 'catsdogs_nearest', 'face'])
    ap.add_argument('--n', type=int, default=0, help='probes (0 = the chain default)')
    ap.add_argument('--repeats', type=int, default=3,
                    help='timed renders per probe AFTER the warm-up')
    ap.add_argument('--out', default='')
    ap.add_argument('--protocol', type=Path, default=None, help='face: fixed-FPR ZIP')
    ap.add_argument('--manifest', type=Path, default=None, help='face: manifest JSON')
    ap.add_argument('--calibration-count', type=int, default=200)
    ap.add_argument('--arm', choices=['ctx-filter', 'blob-svg'], default='ctx-filter',
                    help="'ctx-filter' applies the chain to the canvas itself, the "
                         "cross-origin arrangement done on a canvas. 'blob-svg' filters "
                         "inside an SVG image and draws the result (eval_page's "
                         "mechanism) -- kept for the A/B, not for the reported number.")
    ap.add_argument('--read-frequently', action='store_true',
                    help='create the canvas with willReadFrequently, which makes Chrome '
                         'rasterize it in SOFTWARE. Only for showing what that costs.')
    ap.add_argument('--with-terminal', action='store_true',
                    help='append the cross-origin decision terminal and read one flooded '
                         'pixel instead of the logit tiles. NOT the same-origin '
                         'arrangement -- for measuring what that terminal costs.')
    # The selected display's native DPR is measured and applied by the page.
    ap.add_argument('--window-x', type=int, default=0)
    ap.add_argument('--window-y', type=int, default=0)
    ap.add_argument('--test-dpr', type=float, default=None, help=argparse.SUPPRESS)
    ap.add_argument('--render-budget-s', type=float, default=40.0,
                    help='per-render ceiling used to size each batch wait. A batch that '
                         'exceeds renders x this is declared wedged, not slow: the page '
                         'is abandoned and the browser relaunched. Face renders ~7.5 s.')
    ap.add_argument('--recycle', type=int, default=20,
                    help='relaunch Chrome every N pages; long runs otherwise hit '
                         'net::ERR_INSUFFICIENT_RESOURCES')
    args = ap.parse_args()

    if args.model == 'face':
        if not args.protocol:
            raise SystemExit('--protocol is required for face')
        image_dir, batches, decide = face_batches(args)
    else:
        image_dir, batches, decide = classify_batches(args.model, args.n or 100,
                                                      args.with_terminal)
    meta = {'readback': 'terminal-flood' if args.with_terminal else 'logit-tiles',
            'arm': args.arm, 'gpu_canvas': not args.read_frequently}

    suffix = '_terminal' if args.with_terminal else ''
    if args.arm != 'ctx-filter':
        suffix += '_blobsvg'
    if args.read_frequently:
        suffix += '_swcanvas'
    out_csv = Path(args.out or PAPER / f'sameorigin_timing_{args.model}{suffix}.csv')
    out_json = out_csv.with_suffix('.json')
    page_name = f'_sotime_{args.model}.html'
    page_path = Path(image_dir) / page_name
    n_jobs = sum(len(b['jobs']) for b in batches)
    print(f'{args.model}: {n_jobs} probes in {len(batches)} page(s), '
          f'{args.repeats} timed render(s) each after a warm-up, '
          f'arm {args.arm}, canvas '
          f'{"GPU" if not args.read_frequently else "SOFTWARE (willReadFrequently)"}, '
          f'readback {meta["readback"]}', flush=True)

    from playwright.sync_api import sync_playwright
    from playwright.sync_api import TimeoutError as PlaywrightTimeout
    rows, env, failed_batches = [], {}, []
    # Written as the run goes: a face run is 100 identity compilations and a
    # browser-per-batch, and a crash must not throw away what was measured.
    fh = open(out_csv, 'w', newline='', encoding='utf-8')
    writer = csv.DictWriter(fh, fieldnames=FIELDS)
    writer.writeheader()
    try:
        with origins.serve(attacker_dir=image_dir, victim_dir=image_dir), sync_playwright() as p:
            def launch():
                # Headed real Chrome, no rendering flags: this number describes what
                # a real browser does.
                br = p.chromium.launch(
                    headless=False, channel='chrome',
                    args=[f'--window-position={args.window_x},{args.window_y}',
                          '--window-size=1000,1000'])
                # Do not create a Playwright-emulated viewport: its default DPR is
                # 1 even when the selected desktop display is scaled. no_viewport
                # exposes Chrome's real window geometry and devicePixelRatio.
                if args.test_dpr is None:
                    ctx = br.new_context(no_viewport=True)
                else:
                    if args.test_dpr <= 0:
                        br.close()
                        raise SystemExit('--test-dpr must be positive')
                    print(f'TEST ONLY: emulating DPR {args.test_dpr}; timing is diagnostic',
                          flush=True)
                    ctx = br.new_context(viewport={'width': 800, 'height': 800},
                                         device_scale_factor=args.test_dpr)
                pg = ctx.new_page()
                pg.set_default_timeout(0)
                return br, pg

            browser, page = launch()
            attacker = f'http://{origins.ATTACKER_HOST}:{origins.ATTACKER_PORT}/'
            for i, batch in enumerate(batches):
                # Each page carries ~900 KB of defs plus a full-size data URI, and
                # the per-probe-geometry arm loads one page per probe. Held in a
                # single long-lived browser, that reached
                # net::ERR_INSUFFICIENT_RESOURCES around the 68th load.
                if i and i % args.recycle == 0:
                    browser.close()
                    browser, page = launch()
                page_path.write_text(
                    build_page(batch, args.repeats, f'{args.model} same-origin timing',
                               args.arm, args.read_frequently),
                    encoding='utf-8')
                page.goto(attacker + page_name + f'?b={i}')
                # Budget from this batch's own work: renders x a generous per-render
                # ceiling. Face's render is ~7.5 s, cup's ~0.8 s, so a flat cap would
                # either strangle face or let cup hang for an hour.
                n_renders = len(batch['jobs']) * (args.repeats + 1)
                budget_ms = int(60_000 + n_renders * args.render_budget_s * 1000)
                try:
                    batch_rows, env = drain(page, budget_ms)
                except PlaywrightTimeout:
                    # A wedged page does not come back; the browser goes with it so
                    # the next batch starts clean instead of inheriting the stall.
                    print(f'\n  batch {i+1}/{len(batches)} TIMED OUT after '
                          f'{budget_ms/1000:.0f}s ({n_renders} render(s) budgeted) -- '
                          f'browser relaunched, batch recorded as failed', flush=True)
                    failed_batches.append(i)
                    try:
                        browser.close()
                    except Exception:
                        pass
                    browser, page = launch()
                    continue
                batch_out = []
                for r in batch_rows:
                    if 'error' in r:
                        print(f"\n  {r['image']}: {r['error']}")
                        continue
                    svg_dec, true_dec, score = decide(r)
                    batch_out.append({
                        'model': args.model, 'image': r['image'],
                        'identity': r.get('identity', ''),
                        'arm': args.arm, 'gpu_canvas': int(not args.read_frequently),
                        'repeat': r['repeat'], 'warmup': r['warmup'],
                        'sop_ms': round(r['sop_ms'], 3),
                        'decode_ms': round(r['decode_ms'], 3),
                        'draw_ms': round(r['draw_ms'], 3),
                        'readback_ms': round(r['readback_ms'], 3),
                        'logit0': round(r['logits'][0], 6),
                        'logit1': round(r['logits'][1], 6) if len(r['logits']) > 1 else '',
                        'score': score,
                        'svg_dec': svg_dec, 'true_dec': true_dec,
                        'agree': int(svg_dec == true_dec),
                        'decode_path': r['decode_path'],
                        'src_w': r['src_w'], 'src_h': r['src_h'],
                        'readback': meta['readback'],
                    })
                writer.writerows(batch_out)
                fh.flush()
                rows.extend(batch_out)
                print(f'\r  page {i+1}/{len(batches)}  rows {len(rows)}', end='', flush=True)
            browser.close()
    finally:
        fh.close()
        # The image directories are populations, not scratch space: a generated
        # page left behind there gets copied into the artifact repo next time.
        page_path.unlink(missing_ok=True)
    print()
    print(f'  saved -> {out_csv}')
    if failed_batches:
        raise SystemExit(f'Incomplete timing run: {len(failed_batches)} of {len(batches)} batches '
                         f'timed out ({failed_batches}). See the partial CSV at {out_csv}.')
    expected_rows = sum(len(batch['jobs']) for batch in batches) * (args.repeats + 1)
    if len(rows) != expected_rows:
        raise SystemExit(f'Incomplete timing run: {len(rows)} of {expected_rows} render rows. '
                         f'See the partial CSV at {out_csv}.')
    summarize(rows, args.model, env, out_json, meta)


if __name__ == '__main__':
    main()
