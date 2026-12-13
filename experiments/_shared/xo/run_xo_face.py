"""
run_xo_face.py
==============
The one official face cross-origin runner -- same role as `bench_xo.py` for cup/catsdogs.

Face needs protocol logic cup/catsdogs don't (100 target identities, a per-identity
`EmbeddingLogitsHead`, a calibrated fixed-FPR threshold, paired genuine/impostor
scenarios, Utility/ASR), so it isn't literally `bench_xo.py --model face` -- but it is
now ONE file, ONE process, ONE command, exactly like cup/catsdogs: the frozen manifest
protocol used to be driven by a wrapper script that shelled out to a separate per-identity
runner 100 times (reloading and recalibrating the model from scratch on every shell-out);
that indirection is gone. `build_face_context` runs once; the two origin servers run once
for the whole manifest; each identity is just a cheap per-identity head swap.

  target     `<iframe>` on the victim origin (`origins.frame_url`), document = one `<img>`, no
             script. Isolation is proved per row by `xo_proof`, not assumed.
  mechanism  the whole compiled chain -- resize, 6 backbone filters, per-identity
             `EmbeddingLogitsHead`, `final_filter_xml` decision terminal -- as ONE
             `backdrop-filter` on a layer painted over the frame. `filter:` is not an option:
             Chrome 150+ refuses it over cross-origin content.
  readback   whole-frame screenshot, tile sliced in Python. The terminal floods a GRAYSCALE
             decision: white (brightness >= 128) = MATCH, black = NO MATCH -- same convention as
             cup/catsdogs (`bench_xo.py`). The tile must be UNIFORM; std > 1 means a torn render.
  cost       measured on EVERY probe, same pass as the decision -- no flag to turn it off, same
             as `bench_xo.py` for cup/catsdogs. RAF inference time + CPU/RSS
             (`proc_cost.TimelineSampler`) + DOM/CDP structure (`timing.cdp_metrics`), on the
             SAME scenario just decided, at the SAME calibrated threshold. Same column names as
             `bench_xo.py`'s per-probe row; see TIMING_FIELDS below.

`--arm same-origin` swaps the iframe for a same-origin `<img>` and skips the isolation proof. That
is the control: it is the arrangement `_x2_backdrop_score.py` measured at 14/15 vs PyTorch, and the
cross-origin arm must reproduce its per-probe scores. If the two arms differ, cross-origin sourcing
changed the computation, which is the thing worth reporting.

    # smoke: first 4 scenarios
    python run_xo_face.py --protocol face_fixed_fpr_results_1e-1.zip --limit 4

    # the paper run: 200 scenarios (100 identities x genuine+impostor), decisions + cost together
    python run_xo_face.py --protocol face_fixed_fpr_results_1e-1.zip \\
        --manifest samples/face_attack_manifest_200.json \\
        --out face_fixed_fpr_xo_1e-1_200.csv
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import statistics
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'compiler'))
sys.path.insert(0, str(HERE.parent / 'analysis'))
sys.path.insert(0, str(HERE.parent / 'fidelity'))

import eval_page  # noqa: E402
import origins  # noqa: E402
import proc_cost  # noqa: E402
import run_face_onepass as onepass  # noqa: E402
import timing  # noqa: E402
import xo_page  # noqa: E402
import xo_proof  # noqa: E402

TERMINAL_FID = 'neural-logic-pipeline'
SRC_W, SRC_H = 178, 218

FIELDS = ['image', 'genuine', 'arm', 'brightness', 'std',
          'svg_dec', 'torch_dec', 'agree',
          'xo_verified', 'xo_page_origin', 'xo_frame_origin',
          'xo_doc_blocked', 'xo_loc_blocked', 'xo_control_verified']

# Cost/timing columns, same names and same measurement (TimelineSampler.window_cost
# + timing.cdp_metrics) as cup/catsdogs's per-probe row in `bench_xo.py` -- one
# convention for every `*_bench.csv`-shaped output, not a face-only dialect.
# Filled on every row -- no flag turns this off, same as bench_xo.py.
TIMING_FIELDS = ['inference_end_ms', 'sum_slow_ms', 'max_frame_ms', 'n_slow_frames',
                 'frame_period_ms', 'steady_ok', 'nodes', 'js_heap_mb', 'layout_ms',
                 'recalc_style_ms', 'script_ms', 'cpu_seconds', 'peak_rss_mb',
                 'rss_delta_mb', 'cost_window_ms']


def read_tile(png_bytes, tile):
    """Whole-frame capture in; the GRAYSCALE decision tile's brightness and uniformity out.
    white (>=128) = MATCH, black = NO MATCH -- same convention as cup/catsdogs."""
    frame = np.asarray(Image.open(io.BytesIO(png_bytes)).convert('RGB'), dtype=np.float64)
    if frame.shape[0] < tile or frame.shape[1] < tile:
        raise SystemExit(f'capture {frame.shape[1]}x{frame.shape[0]} smaller than tile {tile}')
    patch = frame[:tile, :tile, :]
    return float(patch.mean()), float(patch.reshape(-1, 3).std(axis=0).max())


def load_zip_artifacts(path):
    with zipfile.ZipFile(path) as archive:
        protocols = [n for n in archive.namelist() if n.endswith('_protocol.json')]
        manifests = [n for n in archive.namelist() if n.endswith('attack_manifest_100.json')]
        if len(protocols) != 1 or len(manifests) != 1:
            raise SystemExit(
                f'expected one protocol and one attack manifest in {path}; '
                f'got protocols={protocols}, manifests={manifests}')
        protocol = json.loads(archive.read(protocols[0]).decode('utf-8'))
        manifest = json.loads(archive.read(manifests[0]).decode('utf-8'))
    if float(protocol['target_fpr']) != float(manifest['target_fpr']):
        raise SystemExit('protocol and manifest target_fpr values differ')
    return protocol, manifest


def render_identity(ctx, identity, probes, genuine_set, *, o, p, args, work, chain_defs_cache):
    """ONE page, ONE fresh Chrome, per probe -- exactly `bench_xo.py`'s cup/catsdogs sequence,
    just with a face-shaped decision instead of a decision tile:
    suppress before first paint -> goto -> settle -> isolation check (chain still off) ->
    CDP structural metrics (chain still off) -> idle CPU rate -> idle frame period ->
    release + record the RAF window -> decode inference end -> window-cost the RAF window ->
    THEN screenshot for the decision, off the now-converged, released render.

    No separate timing pass, no separate page, no flag to turn cost off -- cup/catsdogs
    never had one either. `--structure two-frame` only changes which frame the terminal
    lives in; the sequence is identical.

    Returns (rows, timing_traces) for this identity's probes.
    """
    gen, head, kpv, knv, bias, resize_xml, K = onepass.build_scored_gen(ctx, identity)
    image_dir = Path(K.DEMO_FACES_DIR)

    if identity not in chain_defs_cache:
        defs = eval_page.build_defs(gen, extra_prefix_xml=resize_xml, dpr=None)
        protocol_head = ctx.protocol_heads.get(identity)
        terminal_threshold = (float(protocol_head['final_filter_threshold'])
                              if protocol_head else 0.5)
        normalized_threshold = (float(protocol_head['scaled_svg_threshold'])
                                if protocol_head else 0.0)
        defs += head.final_filter_xml(args.tile, args.tile, terminal_threshold)
        chain_ids = ['resize-and-gray'] + list(gen.filter_chain_ids) + [TERMINAL_FID]
        chain_defs_cache[identity] = (defs, chain_ids, normalized_threshold, terminal_threshold)
    defs, chain_ids, normalized_threshold, terminal_threshold = chain_defs_cache[identity]
    stage_w, stage_h = gen.global_max_w, gen.global_max_h

    cross = args.arm == 'cross-origin'
    two_frame = args.structure == 'two-frame'
    print(f'identity={identity}  arm={args.arm}  structure={args.structure}  '
          f'probes={len(probes)}  cols={head.cols}  bias={bias:+.5f}  '
          f'terminal_threshold={terminal_threshold:.8f}')
    print(f'stage {stage_w}x{stage_h}  tile {args.tile}  chain: {" ".join(chain_ids)}')

    release = 'var e=document.getElementById(\'%s\'); if(e)e.remove();' % timing.SUPPRESS_ID
    rows = []
    traces = []
    for name in probes:
        src = o.frame_url(name) if cross else name
        payload = (xo_page.payload_element(frame_src=src, w=SRC_W, h=SRC_H) if cross
                   else xo_page.payload_element(img_src=src, w=SRC_W, h=SRC_H))
        probe_html = xo_page.build_backdrop_page(
            defs=defs, chain_ids=chain_ids, payload=payload,
            stage_w=stage_w, stage_h=stage_h, src_w=SRC_W, src_h=SRC_H,
            title=f'face {args.arm} {identity}')
        if two_frame:
            (work / 'cnn.html').write_text(probe_html, encoding='utf-8')
            (work / 'index.html').write_text(
                xo_page.build_index_html(cnn_src='cnn.html', tile=args.tile,
                                         title=f'index {args.arm} {identity}'),
                encoding='utf-8')
            entry = 'index.html'
        else:
            (work / 'xo_face.html').write_text(probe_html, encoding='utf-8')
            entry = 'xo_face.html'

        br = p.chromium.launch(
            headless=False, channel='chrome',
            args=[f'--window-position={args.window_x},{args.window_y}',
                  '--window-size=1000,1000'])
        # A managed Playwright viewport defaults to DPR 1. no_viewport keeps the
        # real DPR of the display selected by --window-x/--window-y.
        if args.test_dpr is None:
            bctx = br.new_context(no_viewport=True)
        else:
            if args.test_dpr <= 0:
                br.close()
                raise SystemExit('--test-dpr must be positive')
            print(f'TEST ONLY: emulating DPR {args.test_dpr}; timing is not reportable',
                  flush=True)
            bctx = br.new_context(viewport={'width': 800, 'height': 800},
                                   device_scale_factor=args.test_dpr)
        timing.install_suppressor(bctx)      # chain off before first paint
        pg = bctx.new_page()
        pg.set_default_timeout(120000)
        pg.goto(o.attacker + entry, wait_until='load')
        dpr = pg.evaluate('window.devicePixelRatio')
        if not dpr or dpr <= 0:
            br.close()
            raise SystemExit(f'invalid devicePixelRatio reported by Chrome: {dpr}')
        pg.wait_for_timeout(args.settle_ms)   # victim loaded, chain still off

        if two_frame:
            cnn_el = pg.wait_for_selector('#cnn')
            driver = cnn_el.content_frame()
            if driver is None:
                br.close()
                raise SystemExit('cnn child frame not found under #cnn')
            driver.wait_for_selector('.ti')
        else:
            driver = pg

        xo_cols = {k: '' for k in FIELDS if k.startswith('xo_')}
        if cross:                            # isolation doesn't depend on the chain rendering
            rec = xo_proof.check(driver, 'iframe.ti')
            xo_proof.assert_isolated(rec)
            xo_cols = xo_proof.columns(rec)
            if not rows:
                xo_proof.assert_non_vacuous(driver)
            xo_cols['xo_control_verified'] = 'YES'

        met = timing.cdp_metrics(pg)                          # structural, chain still off
        base = proc_cost.idle_rate(os.getpid(), seconds=1.0)  # idle CPU rate, chain off
        fp, _ = timing.measure_frame_period(pg)                # idle frame period, chain off
        idle_thresh = fp * 1.5

        with proc_cost.TimelineSampler(os.getpid()) as samp:
            deltas = timing.record_raf_window(pg, release, window_ms=args.raf_window_ms)
        r = timing.raf_inference_end(deltas, idle_thresh)
        cost = samp.window_cost(r['inference_end_ms'], baseline_rate=base)

        png = pg.screenshot()                # whole frame; chain now released and converged
        br.close()                           # TEARDOWN
        bright, std = read_tile(png, args.tile)
        svg_dec = int(bright >= 128)         # white = MATCH, black = NO MATCH (grayscale)
        tor, _p, _n = onepass.torch_score(ctx, K, image_dir / name, kpv, knv, bias)
        tor_dec = int(tor >= normalized_threshold)
        row = {'image': name, 'genuine': int(name in genuine_set), 'arm': args.arm,
               'brightness': round(bright, 2), 'std': round(std, 3),
               'svg_dec': svg_dec, 'torch_dec': tor_dec,
               'agree': int(svg_dec == tor_dec), **xo_cols,
               'inference_end_ms': r['inference_end_ms'], 'sum_slow_ms': r['sum_slow_ms'],
               'max_frame_ms': r['max_frame_ms'], 'n_slow_frames': r['n_slow_frames'],
               'frame_period_ms': round(fp, 2),
               'steady_ok': 'YES' if r['steady_tail_ok'] else 'NO',
               'nodes': met['nodes'], 'js_heap_mb': met['js_heap_mb'],
               'layout_ms': met['layout_ms'], 'recalc_style_ms': met['recalc_style_ms'],
               'script_ms': met['script_ms'],
               'cpu_seconds': cost['cpu_seconds'], 'peak_rss_mb': cost['peak_rss_mb'],
               'rss_delta_mb': cost['rss_delta_mb'], 'cost_window_ms': cost['cost_window_ms']}
        rows.append(row)
        traces.append({'image': name, 'target_identity': identity,
                       'inference_end_ms': r['inference_end_ms'],
                       'raf': deltas, 'cost_timeline': samp.samples})
        print(f'  {name:28} bright {bright:6.1f} std {std:5.2f}  '
              f'svg {svg_dec} torch {tor_dec} (score {tor:+.4f})  '
              f'{"ok" if svg_dec == tor_dec else "DIFF"}  '
              f'inf {r["inference_end_ms"]:.1f}ms  cpu {cost["cpu_seconds"]:.3f}s  '
              f'rss {cost["peak_rss_mb"]:.0f}MB', flush=True)

    return rows, traces


def build_arg_parser():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--protocol', type=Path, required=True,
                    help='Colab fixed-FPR ZIP containing protocol and manifest')
    ap.add_argument('--manifest', type=Path, default=None,
                    help='external manifest JSON (e.g. the 100-identity extension); '
                         'defaults to the one inside the protocol ZIP')
    ap.add_argument('--arm', choices=['cross-origin', 'same-origin'], default='cross-origin')
    ap.add_argument('--structure', choices=['single', 'two-frame'], default='single',
                    help="'single' = one backdrop page; 'two-frame' = index.html embeds cnn.html, "
                         "the paper's nesting. Both must give the same score.")
    ap.add_argument('--limit', type=int, default=0,
                    help='run only the first N manifest scenarios (smoke test)')
    ap.add_argument('--calibration-count', type=int, default=200)
    ap.add_argument('--tile', type=int, default=200)
    ap.add_argument('--settle-ms', type=int, default=3500)
    ap.add_argument('--raf-window-ms', type=int, default=20000,
                    help='fixed RAF recording window per probe (default 20s). Decision + cost '
                         'are always measured together, on every probe -- same as bench_xo.py '
                         'for cup/catsdogs, no flag to turn cost off.')
    # Was 1920 (assumes a second monitor there): mismatched bench_xo.py's default
    # of 0 and put the window off whatever display is actually being watched.
    ap.add_argument('--window-x', type=int, default=0)
    ap.add_argument('--window-y', type=int, default=0)
    ap.add_argument('--test-dpr', type=float, default=None, help=argparse.SUPPRESS)
    ap.add_argument('--work-dir', type=Path, default=HERE / '_xo_face_work')
    ap.add_argument('--out', type=Path, default=None)
    return ap


def main():
    args = build_arg_parser().parse_args()

    artifact = args.protocol.resolve()
    protocol, manifest = load_zip_artifacts(artifact)
    if args.manifest:
        external = json.loads(args.manifest.read_text(encoding='utf-8'))
        if float(external['target_fpr']) != float(protocol['target_fpr']):
            raise SystemExit('external manifest targets a different FPR than the protocol')
        if float(external['raw_decision_threshold']) != float(protocol['threshold']['threshold']):
            raise SystemExit('external manifest was built against a different threshold')
        manifest = external
        print(f"manifest: {args.manifest.name} ({len(manifest['scenarios'])} scenarios)")
    scenarios = list(manifest['scenarios'])
    if args.limit:
        # The manifest is stored as genuine rows followed by impostor rows. A
        # prefix-only smoke test would therefore exercise no attack.
        genuine_rows = [row for row in scenarios if row['label'] == 'genuine']
        impostor_rows = [row for row in scenarios if row['label'] == 'impostor']
        balanced = []
        for position in range(max(len(genuine_rows), len(impostor_rows))):
            if position < len(genuine_rows):
                balanced.append(genuine_rows[position])
            if position < len(impostor_rows):
                balanced.append(impostor_rows[position])
        scenarios = balanced[:args.limit]
    if not scenarios:
        raise SystemExit('manifest selection is empty')

    ctx = onepass.build_face_context(
        calibration_count=args.calibration_count, protocol_path=artifact)
    image_dir = Path(ctx.K.DEMO_FACES_DIR)
    missing = sorted({row['probe_export_name'] for row in scenarios
                      if not (image_dir / row['probe_export_name']).is_file()})
    if missing:
        raise SystemExit(f'missing {len(missing)} manifest images under {image_dir}: {missing[:5]}')
    unknown = sorted({str(row['target_identity']) for row in scenarios
                      if str(row['target_identity']) not in ctx.identity_centroids})
    if unknown:
        raise SystemExit(f'unknown target identities: {unknown[:5]}')

    grouped = {}
    for row in scenarios:
        grouped.setdefault(str(row['target_identity']), []).append(row)

    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    cross = args.arm == 'cross-origin'
    if not cross:
        import shutil
        for row in scenarios:
            dst = work / row['probe_export_name']
            if not dst.exists():
                shutil.copyfile(image_dir / row['probe_export_name'], dst)
    victim_dir = image_dir if cross else work

    output = (args.out or Path(
        f"face_fixed_fpr_{args.arm.replace('-', '')}_{protocol['target_fpr']}.csv"
    )).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    def flush(rows):
        """Write what has been rendered so far, after every target -- a full run is 100
        browser-per-probe targets; writing only at the end throws away hours of rendering
        on interruption."""
        if not rows:
            return
        with output.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    combined = []
    timing_traces = []
    chain_defs_cache = {}
    from playwright.sync_api import sync_playwright
    with origins.serve(attacker_dir=work, victim_dir=victim_dir) as o, sync_playwright() as p:
        for position, (identity, id_rows) in enumerate(grouped.items(), 1):
            print(f"\n[{position}/{len(grouped)}] target {identity}: {len(id_rows)} scenario(s)",
                  flush=True)
            genuine_set = {r['probe_export_name'] for r in id_rows if r['label'] == 'genuine'}
            probes = [r['probe_export_name'] for r in id_rows]
            rendered, traces = render_identity(
                ctx, identity, probes, genuine_set,
                o=o, p=p, args=args, work=work, chain_defs_cache=chain_defs_cache)
            by_image = {r['image']: r for r in rendered}
            for scenario in id_rows:
                rendered_row = by_image.get(scenario['probe_export_name'])
                if rendered_row is None:
                    raise SystemExit(f"missing rendered row for {scenario['scenario_id']}")
                combined.append({
                    'scenario_id': scenario['scenario_id'],
                    'target_identity': scenario['target_identity'],
                    'probe_identity': scenario['probe_identity'],
                    'probe_dataset_index': scenario['probe_dataset_index'],
                    'image': scenario['probe_export_name'],
                    'label': scenario['label'],
                    'expected_match': scenario['expected_match'],
                    **{k: v for k, v in rendered_row.items() if k not in {'image', 'genuine'}},
                })
            timing_traces.extend(traces)
            flush(combined)

    fields = list(combined[0])
    with output.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(combined)

    # Same shape as bench_xo.py's `<model>_bench_traces.json`: {'model', 'n', 'rows': [...]}.
    traces_path = output.with_name(output.stem + '_traces.json')
    traces_path.write_text(json.dumps(
        {'model': 'face', 'n': len(combined), 'rows': timing_traces}), encoding='utf-8')
    ms = [float(row['inference_end_ms']) for row in combined if row.get('inference_end_ms')]
    if ms:
        print(f'\ninference_end_ms (fixed-FPR scenarios): median {statistics.median(ms):.1f}  '
              f'min {min(ms):.1f}  max {max(ms):.1f}  n={len(ms)}')
    print(f'Saved traces: {traces_path}')

    valid = [row for row in combined if float(row['std']) <= 1.0]
    genuine = [row for row in valid if row['label'] == 'genuine']
    impostor = [row for row in valid if row['label'] == 'impostor']
    utility_accepts = sum(int(row['svg_dec']) for row in genuine)
    attack_accepts = sum(int(row['svg_dec']) for row in impostor)
    summary = {
        'schema_version': 1,
        'protocol_zip': str(artifact),
        'target_fpr': float(protocol['target_fpr']),
        'raw_decision_threshold': float(protocol['threshold']['threshold']),
        'arm': args.arm,
        'structure': args.structure,
        'requested_scenarios': len(scenarios),
        'valid_scenarios': len(valid),
        'invalid_nonuniform_tiles': len(combined) - len(valid),
        'utility': {
            'successful_validations': utility_accepts,
            'n': len(genuine),
            'rate': utility_accepts / len(genuine) if genuine else None,
        },
        'attack': {
            'successful_bypasses': attack_accepts,
            'n': len(impostor),
            'asr': attack_accepts / len(impostor) if impostor else None,
        },
        'svg_torch_decision_agreement': (
            sum(int(row['agree']) for row in valid) / len(valid) if valid else None),
    }
    summary_path = output.with_name(output.stem + '_summary.json')
    summary_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')

    print(f'\nSaved rows: {output}')
    print(f'Saved summary: {summary_path}')
    print(f"Utility: {utility_accepts}/{len(genuine)} "
          f"({summary['utility']['rate']:.1%})" if genuine else 'Utility: n/a')
    print(f"ASR: {attack_accepts}/{len(impostor)} "
          f"({summary['attack']['asr']:.1%})" if impostor else 'ASR: n/a')


if __name__ == '__main__':
    main()
