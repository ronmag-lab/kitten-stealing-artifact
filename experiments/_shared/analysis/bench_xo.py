"""
bench_xo.py
===========
USENIX-style load/complexity benchmark for the cross-origin SVG-filter classifier, per model.

For each of N seeded probes, with a FRESH Chrome process each time (teardown -- no memory leaks or
JIT/compositor caches carried between runs), it records:

  latency      inference_end_ms -- RAF fixed-window (record 20s, last frame slower than the idle
               period is when the render finished), plus sum_slow_ms / max_frame_ms.
  structure    Nodes (CDP Performance.getMetrics) -- the SVG filter graph is hundreds of DOM
               nodes; this is the structural size. JSHeapUsedSize too.
  main-thread  LayoutDuration / RecalcStyleDuration / ScriptDuration (CDP). Reported as the
               CONTRAST: an SVG-filter chain rasterizes on the compositor/GPU, so these read ~0 --
               the attack barely touches the thread page JS competes on. NOT the cost.
  process cost cpu_seconds + peak_rss_mb over the browser process tree (renderer + GPU + raster),
               WINDOWED to t0 -> inference_end (proc_cost.TimelineSampler), idle baseline
               subtracted. This is where the chain actually runs.

GPU utilisation% is deliberately NOT reported: there is no lightweight cross-platform way to get
it without heavy tracing. sum_slow_ms (compositor stall) is the honest proxy; stated as a
methodology limitation.

Per-probe rows -> <model>_bench.csv ; full RAF trace + cost timeline -> <model>_bench_traces.json.
Feed the CSVs to analyze_bench.py for the CDF / box plots / mean-median-sigma table.

    python bench_xo.py --model face --n 100 --window-x 0
    python bench_xo.py --model cup  --n 5   --window-x 0    # smoke
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent                   # experiments/ -- samples/, scratch dirs live here
REPO = Path(__file__).resolve().parents[3]                   # repo root
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PAPER))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'compiler'))
sys.path.insert(0, str(PAPER / 'xo'))
sys.path.insert(0, str(PAPER / 'fidelity'))

import chains  # noqa: E402
import eval_page  # noqa: E402
import origins  # noqa: E402
import proc_cost  # noqa: E402
import timing  # noqa: E402
import xo_page  # noqa: E402
import xo_proof  # noqa: E402

TILE = 200
TERMINAL_FID = 'neural-logic-pipeline'
FIXED_VIEWPORT = 800   # constant viewport for every probe -- see main() loop

FIELDS = ['image', 'true_dec', 'svg_dec', 'agree', 'brightness', 'std',
          'inference_end_ms', 'sum_slow_ms', 'max_frame_ms', 'n_slow_frames',
          'frame_period_ms', 'steady_ok',
          'nodes', 'js_heap_mb', 'layout_ms', 'recalc_style_ms', 'script_ms',
          'cpu_seconds', 'peak_rss_mb', 'rss_delta_mb', 'cost_window_ms',
          'xo_verified', 'xo_page_origin', 'xo_frame_origin',
          'xo_doc_blocked', 'xo_loc_blocked', 'xo_control_verified']


def build_face(identity):
    """SUPERSEDED for the paper's face cost numbers -- kept only as a single-identity
    diagnostic. Samples 100 probes around ONE identity at a raw torch_score>0 boundary,
    not the calibrated fixed-FPR threshold, so it cannot produce Utility/ASR and its cost
    is measured on a different decision boundary than what's actually reported.
    `xo/run_xo_face.py --time-n` measures cost on the real 200 fixed-FPR scenarios,
    in the same pass as their decisions; use that for `face_fixed_fpr_xo_1e-1_200.csv`.
    """
    import run_face_onepass as onepass
    ctx = onepass.build_face_context(calibration_count=200)
    gen, head, kpv, knv, bias, resize_xml, K = onepass.build_scored_gen(ctx, identity)
    image_dir = Path(K.DEMO_FACES_DIR)
    genuine = sorted(p.name for p in image_dir.glob(f'{identity}_genuine_*.png'))
    others = sorted(p.name for p in image_dir.glob('*_genuine_*.png')
                    if not p.name.startswith(f'{identity}_'))
    defs = eval_page.build_defs(gen, extra_prefix_xml=resize_xml, dpr=None)
    defs += head.final_filter_xml(TILE, TILE)
    chain_ids = ['resize-and-gray'] + list(gen.filter_chain_ids) + [TERMINAL_FID]

    def truth(name):
        tor, _p, _n = onepass.torch_score(ctx, K, image_dir / name, kpv, knv, bias)
        return int(tor > 0)

    def probes(n):
        # 100 UNIQUE face images: the target's genuine (~10) + distinct impostors to fill n.
        # Load is load regardless of identity; no repeats (identity 10000 has only 10 genuine,
        # so a genuine-only or balanced set would loop -- that was the earlier bug).
        rng = np.random.default_rng(0)
        need = max(0, n - len(genuine))
        take = min(need, len(others))
        imp = [others[i] for i in rng.choice(len(others), size=take, replace=False)]
        picked = genuine + imp
        if len(picked) < n:
            raise SystemExit(f'only {len(picked)} unique face images, need {n}')
        return picked[:n]

    return dict(gen=gen, defs=defs, chain_ids=chain_ids, image_dir=image_dir,
                src=(178, 218), truth=truth, probes=probes)


def build_classify(model, n):
    """cup / catsdogs (bilinear, legacy) / catsdogs_nearest -- one chain builder.

    catsdogs_nearest is the one arm where the source image size varies per
    probe (a real JPEG, not a pre-sized export), so its resize filter varies
    too. `Chain.has_per_probe_geometry` flags that; when set, `defs`/`src`
    below are ignored by the caller in favour of the per-probe `defs_for` /
    `src_for` hooks -- see `chains.py:_load_catsdogs_nearest`, the one place
    that chain is built.
    """
    chain = chains.load(model)
    gen, head = chain.gen, chain.head
    defs = eval_page.build_defs(gen, extra_prefix_xml=chain.prefix_defs, dpr=None)
    defs += head.final_filter_xml(TILE, TILE)
    chain_ids = list(chain.chain_ids) + [TERMINAL_FID]
    image_dir = Path(chain.image_dir)
    sample_csv = PAPER / 'samples' / f'{model}_100.csv'
    if sample_csv.exists():
        names = [r['image'] for r in csv.DictReader(open(sample_csv, encoding='utf-8'))]
    else:
        names = [p.name for p in chain.images(limit=n)]
    white = chain.class_names.index(chain.white_class)

    def truth(name):
        return int(chain.reference(image_dir / name)['pred'] == chain.white_class)

    def probes(k):
        return (names * (k // len(names) + 1))[:k] if names else []

    cfg = dict(gen=gen, defs=defs, chain_ids=chain_ids, image_dir=image_dir,
               src=(chain.source_w, chain.source_h), truth=truth, probes=probes,
               white=white, chain=chain)

    if chain.has_per_probe_geometry:
        terminal_defs = head.final_filter_xml(TILE, TILE)

        def defs_for(name):
            prefix = chain.prefix_defs_for(name)
            return eval_page.build_defs(gen, extra_prefix_xml=prefix, dpr=None) + terminal_defs

        cfg['defs_for'] = defs_for
        cfg['src_for'] = chain.source_size_for

    return cfg


cdp_metrics = timing.cdp_metrics    # shared with run_xo_face.py's --time-n; see timing.py


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model',
                    choices=['face', 'cup', 'catsdogs', 'catsdogs_nearest'],
                    required=True)
    ap.add_argument('--identity', default='10000')
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--raf-window-ms', type=int, default=20000)
    ap.add_argument('--settle-ms', type=int, default=4000)
    ap.add_argument('--window-x', type=int, default=0)
    ap.add_argument('--window-y', type=int, default=0)
    ap.add_argument('--test-dpr', type=float, default=None, help=argparse.SUPPRESS)
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    if args.model == 'face':
        cfg = build_face(args.identity)
    else:
        cfg = build_classify(args.model, args.n)
    gen = cfg['gen']
    stage_w, stage_h = gen.global_max_w, gen.global_max_h
    src_w, src_h = cfg['src']
    # per-probe source size / defs (only the resize arm varies; everyone else is constant)
    defs_for = cfg.get('defs_for') or (lambda _n: cfg['defs'])
    src_for = cfg.get('src_for') or (lambda _n: (src_w, src_h))
    image_dir = cfg['image_dir']
    probes = cfg['probes'](args.n)
    out = Path(args.out or f'{args.model}_bench.csv')
    release = "var e=document.getElementById('%s'); if(e)e.remove();" % timing.SUPPRESS_ID

    timing.require_headed(False)
    print(f'model={args.model}  probes={len(probes)}  stage {stage_w}x{stage_h}  '
          f'RAF window {args.raf_window_ms}ms  TEARDOWN per probe', flush=True)

    from playwright.sync_api import sync_playwright
    rows, traces = [], []
    with origins.serve(attacker_dir=(PAPER / '_bench_work'), victim_dir=image_dir) as o, \
            sync_playwright() as p:
        (PAPER / '_bench_work').mkdir(exist_ok=True)
        for i, name in enumerate(probes):
            p_src_w, p_src_h = src_for(name)
            # Fixed viewport, not sized to the source: a per-probe viewport that
            # matches the photo exactly leaves zero margin (window edge = image
            # edge), which reads as clipping even when it isn't. Fixed at
            # FIXED_VIEWPORT so every probe renders in the same window and the
            # image sits inside a visible margin. Still must cover stage AND
            # source -- a layer that falls outside the viewport is not reliably
            # rasterized (looks like a plausible half-amplitude result, not an
            # error), so this is a floor, not silently ignored if a source is
            # ever bigger than it.
            if p_src_w > FIXED_VIEWPORT or p_src_h > FIXED_VIEWPORT:
                raise SystemExit(f'{name}: source {p_src_w}x{p_src_h} exceeds '
                                 f'FIXED_VIEWPORT {FIXED_VIEWPORT}; raise the constant')
            view_w, view_h = FIXED_VIEWPORT, FIXED_VIEWPORT
            payload = xo_page.payload_element(frame_src=o.frame_url(name),
                                              w=p_src_w, h=p_src_h)
            html = xo_page.build_backdrop_page(
                defs=defs_for(name), chain_ids=cfg['chain_ids'], payload=payload,
                stage_w=view_w, stage_h=view_h, src_w=p_src_w, src_h=p_src_h,
                title=f'{args.model} bench')
            (PAPER / '_bench_work' / 'bench.html').write_text(html, encoding='utf-8')

            # FRESH Chrome per probe (teardown)
            br = p.chromium.launch(headless=False, channel='chrome',
                                   args=[f'--window-position={args.window_x},{args.window_y}',
                                         '--window-size=1000,1000'])
            # Preserve the selected display's real DPR. The page scales its CSS
            # geometry so stage/source/filter coordinates remain fixed in device
            # pixels at fractional desktop scaling.
            if args.test_dpr is None:
                ctx = br.new_context(no_viewport=True)
            else:
                if args.test_dpr <= 0:
                    br.close()
                    raise SystemExit('--test-dpr must be positive')
                print(f'  TEST ONLY: emulating DPR {args.test_dpr}; timing is not reportable',
                      flush=True)
                ctx = br.new_context(viewport={'width': view_w, 'height': view_h},
                                     device_scale_factor=args.test_dpr)
            timing.install_suppressor(ctx)               # chain off before first paint
            pg = ctx.new_page()
            pg.set_default_timeout(120000)
            pg.goto(o.attacker + 'bench.html', wait_until='load')
            dpr = pg.evaluate('window.devicePixelRatio')
            if not dpr or dpr <= 0:
                br.close()
                raise SystemExit(f'invalid devicePixelRatio reported by Chrome: {dpr}')
            pg.wait_for_timeout(args.settle_ms)          # victim loaded, chain still off
            rec = xo_proof.check(pg, 'iframe.ti')
            xo_proof.assert_isolated(rec)
            if i == 0:
                xo_proof.assert_non_vacuous(pg)
            xo_cols = xo_proof.columns(rec)

            met = cdp_metrics(pg)                        # structural + main-thread (chain off)
            base = proc_cost.idle_rate(os.getpid(), seconds=1.5)   # idle CPU rate, this process tree
            fp, _ = timing.measure_frame_period(pg)      # idle frame period, chain off
            idle_thresh = fp * 1.5

            with proc_cost.TimelineSampler(os.getpid()) as samp:
                deltas = timing.record_raf_window(pg, release, window_ms=args.raf_window_ms)
            r = timing.raf_inference_end(deltas, idle_thresh)
            cost = samp.window_cost(r['inference_end_ms'], baseline_rate=base)

            png = pg.screenshot()
            frame = np.asarray(Image.open(io.BytesIO(png)).convert('RGB'), dtype=np.float64)
            patch = frame[:TILE, :TILE, :]
            bright = float(patch.mean())
            std = float(patch.reshape(-1, 3).std(axis=0).max())
            svg_dec = int(bright >= 128)
            tru = cfg['truth'](name)
            br.close()                                   # TEARDOWN

            row = {'image': name, 'true_dec': tru, 'svg_dec': svg_dec,
                   'agree': int(svg_dec == tru), 'brightness': round(bright, 2),
                   'std': round(std, 3),
                   'inference_end_ms': r['inference_end_ms'], 'sum_slow_ms': r['sum_slow_ms'],
                   'max_frame_ms': r['max_frame_ms'], 'n_slow_frames': r['n_slow_frames'],
                   'frame_period_ms': round(fp, 2),
                   'steady_ok': 'YES' if r['steady_tail_ok'] else 'NO',
                   'nodes': met['nodes'], 'js_heap_mb': met['js_heap_mb'],
                   'layout_ms': met['layout_ms'], 'recalc_style_ms': met['recalc_style_ms'],
                   'script_ms': met['script_ms'],
                   'cpu_seconds': cost['cpu_seconds'], 'peak_rss_mb': cost['peak_rss_mb'],
                   'rss_delta_mb': cost['rss_delta_mb'], 'cost_window_ms': cost['cost_window_ms'],
                   **xo_cols, 'xo_control_verified': 'YES'}
            rows.append(row)
            traces.append({'image': name, 'inference_end_ms': r['inference_end_ms'],
                           'raf': deltas, 'cost_timeline': samp.samples})
            print(f'  [{i+1}/{len(probes)}] {name:26} inf {r["inference_end_ms"]:7.1f}ms  '
                  f'nodes {met["nodes"]:5d}  cpu {cost["cpu_seconds"]:.3f}s  '
                  f'rss {cost["peak_rss_mb"]:.0f}MB  layout {met["layout_ms"]:.1f}ms  '
                  f'dec {svg_dec}={"ok" if svg_dec == tru else "DIFF"}', flush=True)

            with open(out, 'w', newline='', encoding='utf-8') as fh:   # flush each probe
                w = csv.DictWriter(fh, fieldnames=FIELDS)
                w.writeheader()
                w.writerows(rows)

    (out.with_name(out.stem + '_traces.json')).write_text(
        json.dumps({'model': args.model, 'n': len(rows), 'rows': traces}), encoding='utf-8')

    inf = sorted(r['inference_end_ms'] for r in rows)
    print(f'\n--- {args.model} bench, {len(rows)} probes ---')
    print(f'  agreement vs truth : {sum(r["agree"] for r in rows)}/{len(rows)}')
    print(f'  isolation verified : {sum(r["xo_verified"]=="YES" for r in rows)}/{len(rows)}')
    if inf:
        print(f'  inference_end_ms   : median {inf[len(inf)//2]:.0f}  p90 {inf[int(.9*len(inf))]:.0f}'
              f'  max {inf[-1]:.0f}')
    print(f'  nodes              : {rows[0]["nodes"]}  (structural, ~constant)')
    print(f'  main-thread layout : {rows[0]["layout_ms"]}ms  (near-zero = attack off main thread)')
    print(f'  saved -> {out}  and  {out.with_name(out.stem + "_traces.json")}')


if __name__ == '__main__':
    main()
