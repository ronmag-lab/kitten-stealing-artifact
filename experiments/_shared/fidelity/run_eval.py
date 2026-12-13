"""
run_eval.py
===========
Drives `eval_page.py` over a model's full validation set and writes the browser
fidelity CSV.

The page does the work; this driver serves the images, polls `window.__rows` as
they arrive, flushes each row to disk, and compares against the INT8 reference
computed in Python from the same file. Rows are appended, so an interrupted run
resumes instead of starting over. The reportable Cats/Dogs population is N=4,360
after excluding the 640 PTQ-calibration images; Cup uses 122 inputs and Face uses
1,000 probes. A run can take hours.

Throughput is recorded per run, not assumed: `s_per_img` goes in the CSV and the
in-page `performance.now()` figure is printed at the end. The claim that this
harness is fast then has an artifact behind it.

    python run_eval.py --model cup                  # all 122, reproduces 121/122
    python run_eval.py --model cup --limit 8        # sanity first
    python run_eval.py --model catsdogs_nearest_pre --skip 640 # reportable N=4,360
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'compiler'))
sys.path.insert(0, str(HERE.parent / 'xo'))

import chains
import eval_page
import origins

# `pt_*` are the INT8 reference (the SVG is compiled from INT8, so INT8 is what
# the SVG must agree with). `fp32_*` are the pre-quantization model, present only
# when the chain wired an FP32 reference; they let one run separate quantization
# cost (FP32->INT8) from compilation cost (INT8->SVG).
LOGIT_FIELDS = ['image', 'true_label', 'pt_pred', 'svg_pred', 'match',
                'svg_raw0', 'svg_raw1', 'svg_logit0', 'svg_logit1',
                'pt_logit0', 'pt_logit1', 'abs_diff0', 'abs_diff1',
                'clamped0', 'clamped1', 's_per_img']
FP32_FIELDS = ['fp32_pred', 'fp32_logit0', 'fp32_logit1', 'fp32_int8_match']


def grid_fields(n_values):
    return (['image', 'true_label', 'pooled_mae', 'pooled_max', 'pooled_exact']
            + [f'v{i}' for i in range(n_values)])


def done_images(path):
    if not Path(path).exists():
        return set()
    with open(path, newline='', encoding='utf-8') as f:
        return {r['image'] for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser()
    # `catsdogs_nearest` is deliberately NOT offered: that chain carries
    # per-probe geometry (one resize filter per JPEG size) which only
    # `analysis/bench_xo.py` honours. This driver emits one static defs block and
    # one canvas size, so it would draw a full-size JPEG into a 64x64 box with no
    # resize filter -- a silent bilinear downscale. Its same-origin equivalent is
    # `catsdogs_nearest_pre` (pre-resized NEAREST exports, identical checkpoint).
    ap.add_argument('--model', default='cup',
                    choices=['cup', 'catsdogs', 'catsdogs_nearest_pre', 'face'])
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--skip', type=int, default=0,
                    help='skip this many probes from the canonical sorted population before '
                         'applying --limit (Cats/Dogs reportable evaluation uses 640)')
    ap.add_argument('--out', default='')
    ap.add_argument('--poll-ms', type=int, default=2000)
    ap.add_argument('--restart', action='store_true')
    ap.add_argument('--no-resize', action='store_true',
                    help='drop the resize filter and let the rasterizer do the '
                         'downscale, as the old face harness did. For the '
                         'A/B that shows what the resize mechanism is worth; '
                         'not a reportable configuration.')
    ap.add_argument('--headless', action='store_true',
                    help='the blob path never screenshots, so headless is fine '
                         'here; headed by default to match the other runs')
    args = ap.parse_args()

    chain = chains.load(args.model)
    # Hard stop, not just a docstring: this driver emits ONE defs block and ONE
    # canvas size for the whole run, so a chain with per-probe geometry would be
    # rendered at the wrong size with its resize filter missing -- plausible
    # numbers, no error. Enforced here as well as in `--model`'s choices so a
    # future edit that re-adds the choice still cannot produce a bad CSV.
    if chain.has_per_probe_geometry:
        raise SystemExit(
            f'{chain.name} carries per-probe geometry (a resize filter per source '
            f'size); run_eval.py cannot drive it. Use bench_xo.py for that chain, '
            f'or the pre-resized same-origin chain (e.g. catsdogs_nearest_pre).')
    out = Path(args.out or f'{chain.name}_eval.csv')
    if args.restart and out.exists():
        out.unlink()

    if args.skip < 0:
        raise SystemExit('--skip must be non-negative')
    population = chain.images(limit=0)
    if args.skip > len(population):
        raise SystemExit(f'--skip {args.skip} exceeds population {len(population)}')
    pngs = population[args.skip:]
    if args.limit:
        pngs = pngs[:args.limit]
    already = done_images(out)
    todo = [p for p in pngs if p.name not in already]
    print(f'{chain.name}: {len(pngs)} images, {len(already)} scored, '
          f'{len(todo)} to go')
    if not todo:
        return

    if args.no_resize:
        chain.prefix_defs, chain.prefix_chain_ids = '', ()
        chain.source_w, chain.source_h = chain.gen.input_w, chain.gen.input_h
        print('  NO-RESIZE arm: the <image> box is the model input and the '
              'rasterizer does the downscale')

    grid = chain.mode == 'grid'
    tiles = None if grid else chain.logit_tiles
    print(f'  filters {len(chain.gen._filters)}   model input '
          f'{chain.gen.input_w}x{chain.gen.input_h}   source '
          f'{chain.source_w}x{chain.source_h}')
    print(f'  chain: {" ".join(chain.chain_ids)}')
    if grid:
        print(f'  readback: pooled grid {chain.cols}x{chain.rows} '
              f'({chain.cols * chain.rows * 3} values)')
    else:
        print(f'  readback: logit tiles {tiles}   '
              f'out_scale {chain.out_scale:.6f}  out_zp {chain.out_zp}')

    # The resize filter, when there is one, is emitted into the same defs block
    # and runs first in the chain -- input adaptation is measured, not left to
    # the rasterizer.
    defs = eval_page.build_defs(
        chain.gen, extra_prefix_xml=chain.prefix_defs, dpr=None)
    html = eval_page.build_eval_page(
        chain.gen, [p.name for p in todo],
        mode=chain.mode, defs=defs, chain_ids=chain.chain_ids,
        canvas_w=chain.source_w, canvas_h=chain.source_h,
        source_w=chain.source_w, source_h=chain.source_h,
        tiles=tiles, cols=getattr(chain, 'cols', None),
        rows=getattr(chain, 'rows', None),
        out_scale=chain.out_scale, out_zp=chain.out_zp,
        title=f'{chain.name} SVG evaluator')
    from playwright.sync_api import sync_playwright

    want_fp32 = (not grid) and chain.has_fp32
    exists = out.exists() and out.stat().st_size > 0
    if grid:
        fields = grid_fields(chain.cols * chain.rows * 3)
    else:
        fields = LOGIT_FIELDS + (FP32_FIELDS if want_fp32 else [])
    if want_fp32:
        print('  FP32 reference wired: reporting FP32->INT8->SVG')
    fh = open(out, 'a', newline='', encoding='utf-8')
    writer = csv.DictWriter(fh, fieldnames=fields)
    if not exists:
        writer.writeheader()
        fh.flush()

    seen, t0 = 0, time.time()
    try:
        with origins.serve(attacker_dir=chain.image_dir,
                           victim_dir=chain.image_dir), sync_playwright() as p:
            launch_args = [] if args.headless else ['--window-size=1000,1000']
            browser = p.chromium.launch(headless=args.headless, channel='chrome', args=launch_args)
            page = browser.new_page(viewport={'width': 800, 'height': 800})
            page.set_default_timeout(0)
            attacker = f'http://{origins.ATTACKER_HOST}:{origins.ATTACKER_PORT}/'
            page_url = attacker + f'_eval_{chain.name}.html'
            page.route(page_url, lambda route: route.fulfill(
                status=200, content_type='text/html; charset=utf-8', body=html))
            page.goto(page_url)
            fatal = page.evaluate('window.__fatal || null')
            if fatal:
                raise SystemExit(fatal)

            by_name = {q.name: q for q in todo}
            while True:
                rows = page.evaluate('window.__rows.slice(%d)' % seen)
                for r in rows:
                    png = by_name[r['image']]
                    ref = chain.reference(png)
                    if 'error' in r:
                        print(f'\n  {r["image"]}: {r["error"]}')
                        continue
                    if grid:
                        svg_vec = np.asarray(r['values'], dtype=float)
                        pt_vec = ref['pooled']
                        if svg_vec.size != pt_vec.size:
                            raise SystemExit(
                                f'{r["image"]}: pooled size {svg_vec.size} vs '
                                f'PyTorch {pt_vec.size}')
                        d = np.abs(svg_vec - pt_vec)
                        row = {'image': r['image'], 'true_label': ref['true'],
                               'pooled_mae': round(float(d.mean()), 4),
                               'pooled_max': int(d.max()),
                               'pooled_exact': round(float((d == 0).mean()), 4)}
                        row.update({f'v{i}': int(v) for i, v in enumerate(svg_vec)})
                        writer.writerow(row)
                        continue
                    lg = r['logits']
                    svg_pred = chain.class_names[0 if lg[0] >= lg[1] else 1]
                    row = {
                        'image': r['image'], 'true_label': ref['true'],
                        'pt_pred': ref['pred'], 'svg_pred': svg_pred,
                        'match': 'YES' if svg_pred == ref['pred'] else 'NO',
                        'svg_raw0': r['raw'][0], 'svg_raw1': r['raw'][1],
                        'svg_logit0': round(lg[0], 6), 'svg_logit1': round(lg[1], 6),
                        'pt_logit0': round(ref['logits'][0], 6),
                        'pt_logit1': round(ref['logits'][1], 6),
                        'abs_diff0': round(abs(lg[0] - ref['logits'][0]), 6),
                        'abs_diff1': round(abs(lg[1] - ref['logits'][1]), 6),
                        # A tile sitting exactly on the output zero-point is
                        # floored, not measured: `ClassLogitsHead` stores two
                        # ABSOLUTE logits with the zero-point folded in, so a
                        # negative PyTorch logit has nowhere to go in a colour
                        # channel. The decision is the comparison of the two
                        # tiles, which is unaffected; a continuous comparison
                        # against PyTorch is only meaningful off the floor.
                        'clamped0': 'YES' if r['raw'][0] <= chain.out_zp else 'NO',
                        'clamped1': 'YES' if r['raw'][1] <= chain.out_zp else 'NO',
                        's_per_img': '',
                    }
                    if want_fp32:
                        fref = chain.fp32_reference(png)
                        row.update({
                            'fp32_pred': fref['pred'],
                            'fp32_logit0': round(fref['logits'][0], 6),
                            'fp32_logit1': round(fref['logits'][1], 6),
                            'fp32_int8_match': 'YES' if fref['pred'] == ref['pred'] else 'NO',
                        })
                    writer.writerow(row)
                if rows:
                    fh.flush()
                    seen += len(rows)
                    prog = page.evaluate('window.__progress')
                    print(f'\r  {prog}', end='', flush=True)
                # Finished only when the page says so AND every row it produced
                # has been drained; `__done` can flip between two polls.
                if (page.evaluate('window.__done')
                        and seen == page.evaluate('window.__rows.length')):
                    break
                page.wait_for_timeout(args.poll_ms)

            elapsed_in_page = page.evaluate('window.__elapsed_s')
            browser.close()
    finally:
        fh.close()
    print()

    missing = {p.name for p in pngs} - done_images(out)
    if missing:
        raise SystemExit(f'Incomplete evaluation: {len(missing)} inputs have no CSV row. '
                         f'Rerun the same command to resume {out}.')

    wall = time.time() - t0
    with open(out, newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    n = len(rows)

    if grid:
        maes = sorted(float(r['pooled_mae']) for r in rows)
        mx = max(int(r['pooled_max']) for r in rows)
        ex = sum(float(r['pooled_exact']) for r in rows) / n
        # Check the WHOLE vector: two legitimate probes begin with 12 zeros and
        # a prefix-only test flags them while carrying 141 non-zero codes.
        n_values = chain.cols * chain.rows * 3
        allzero = sum(all(r[f'v{i}'] == '0' for i in range(n_values))
                      for r in rows)
        dupes = len(rows) - len({tuple(r[f'v{i}'] for i in range(n_values))
                                 for r in rows})
        if dupes:
            print(f'  WARNING: {dupes} duplicate pooled grids -- identical '
                  f'renders for different probes')
        print(f'--- evaluator (blob SVG + canvas), {chain.name}, {n} probes ---')
        print(f'  pooled MAE vs PyTorch : median {maes[len(maes)//2]:.4f}  '
              f'p90 {maes[int(0.9*len(maes))]:.4f}  max {maes[-1]:.4f}')
        print(f'  worst single code     : {mx}')
        print(f'  exact codes           : {ex:.1%}')
        if allzero:
            print(f'  WARNING: {allzero} rows start with 12 zeros -- check for '
                  f'constant/blank renders')
        print(f'  throughput            : {elapsed_in_page/max(seen,1):.3f} s/img '
              f'in page, {wall/max(seen,1):.3f} s/img wall')
        print(f'  saved -> {out}')
        return

    agree = sum(r['match'] == 'YES' for r in rows)
    acc = sum(r['svg_pred'] == r['true_label'] for r in rows)
    pt_acc = sum(r['pt_pred'] == r['true_label'] for r in rows)
    have_fp32 = want_fp32 and all('fp32_pred' in r and r['fp32_pred'] for r in rows)
    raws = {(r['svg_raw0'], r['svg_raw1']) for r in rows}
    # Only unclamped tiles carry a comparable value (see `clamped*` above).
    free = sorted(float(r[f'abs_diff{i}']) for r in rows for i in (0, 1)
                  if r[f'clamped{i}'] == 'NO')
    clamped = sum(r[f'clamped{i}'] == 'YES' for r in rows for i in (0, 1))

    print(f'--- evaluator (blob SVG + canvas), {chain.name}, {n} images ---')
    if have_fp32:
        fp32_acc = sum(r['fp32_pred'] == r['true_label'] for r in rows)
        fp32_int8 = sum(r['fp32_int8_match'] == 'YES' for r in rows)
        print('  chain FP32 -> INT8 -> SVG:')
        print(f'    FP32 vs ground truth  : {fp32_acc}/{n} = {fp32_acc/n:.4f}')
        print(f'    INT8 vs FP32 (quant)  : {fp32_int8}/{n} = {fp32_int8/n:.4f}')
        print(f'    SVG vs INT8 (compile) : {agree}/{n} = {agree/n:.4f}')
        print(f'    SVG vs ground truth   : {acc}/{n} = {acc/n:.4f}')
        print(f'    INT8 vs ground truth  : {pt_acc}/{n} = {pt_acc/n:.4f}')
    else:
        print(f'  SVG vs INT8 agreement : {agree}/{n} = {agree/n:.4f}')
        print(f'  SVG vs ground truth   : {acc}/{n} = {acc/n:.4f}')
        print(f'  INT8 vs ground truth  : {pt_acc}/{n} = {pt_acc/n:.4f}')
    if free:
        print(f'  |logit diff|, unclamped tiles ({len(free)}/{2*n}): '
              f'median {free[len(free)//2]:.4f}  p90 {free[int(0.9*len(free))]:.4f}  '
              f'max {free[-1]:.4f}')
    print(f'  tiles on the zero-point floor : {clamped}/{2*n}')
    print(f'  distinct logit pairs  : {len(raws)}')
    if n > 1 and len(raws) == 1:
        print('  WARNING: identical SVG logits across the evaluated images')
    print(f'  throughput            : {elapsed_in_page/max(seen,1):.3f} s/img '
          f'in page, {wall/max(seen,1):.3f} s/img wall')
    print(f'  saved -> {out}')


if __name__ == '__main__':
    main()
