"""Recompute every cell of Table 4 (cross-origin) from the files in THIS directory.

    python compute_table4.py

No torch, no browser, no imports from the rest of the tree.

Two traps this script exists to avoid:
  * `true_dec` in the bench CSVs is the INT8 PREDICTION, not ground truth
    (analysis/bench_xo.py defines truth() by running the INT8 model), so the
    `agree` column is SVG-vs-INT8 fidelity and NOT accuracy. Ground truth comes
    from the manifest FP32 CSVs' `true` column.
  * cup_bench.csv holds 122 rows for 100 images because bench_xo.py cycles the
    probe list when asked for more probes than the sample has. First occurrence
    of each image wins; the repeats carry identical decisions.
"""
import csv
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
WHITE = {'catsdogs': 'dog', 'cup': 'CUP'}     # class index 1 == the bright tile


def med_iqr(ms):
    v = sorted(ms)
    n = len(v)
    return statistics.median(v) / 1000, v[n // 4] / 1000, v[(3 * n) // 4] / 1000


def classification(bench, manifest, model, label):
    seen = {}
    for r in csv.DictReader(open(HERE / bench, encoding='utf-8')):
        seen.setdefault(r['image'], r)          # first occurrence wins
    rows = list(seen.values())
    n = len(rows)

    ref = {r['image']: r for r in csv.DictReader(open(HERE / manifest, encoding='utf-8'))}
    white = WHITE[model]
    truth = {k: int(v['true'] == white) for k, v in ref.items()}

    fp32 = sum(1 for r in rows if int(ref[r['image']]['fp32_pred'] == white) == truth[r['image']])
    int8 = sum(1 for r in rows if int(r['true_dec']) == truth[r['image']])
    svg = sum(1 for r in rows if int(r['svg_dec']) == truth[r['image']])
    agree = sum(1 for r in rows if r['agree'] == '1')
    verified = sum(1 for r in rows if r['xo_verified'] == 'YES')
    md, q1, q3 = med_iqr([float(r['inference_end_ms']) for r in rows])
    print(f'{label:11s} N={n:3d} | FP32 {fp32}/{n} | INT8 {int8}/{n} | XO SVG {svg}/{n} | '
          f'SVG/INT8 {agree}/{n} | {md:.2f} s ({q1:.2f}-{q3:.2f}) | xo_verified {verified}/{n}')


def face():
    """FP32 has no argmax here: each pair is scored offline and accepted when it clears
    the FP32 arm's own global FPR=1e-1 threshold, the same operating point as Table 3."""
    off = list(csv.DictReader(open(HERE / 'face_fp32_int8_evaluation_100000_pairs.csv',
                                   encoding='utf-8')))
    imp = sorted((float(r['score_fp32']) for r in off if r['genuine'] == '0'), reverse=True)
    k = max(int(round(0.1 * len(imp))), 1)
    thr = imp[k - 1]
    lookup = {(r['probe'], r['identity']): float(r['score_fp32']) for r in off}

    rows = list(csv.DictReader(open(HERE / 'face_fixed_fpr_xo_1e-1_200.csv',
                                    encoding='utf-8')))
    n = len(rows)
    fp32 = sum(1 for r in rows
               if int(lookup[(r['image'], r['target_identity'])] >= thr) == int(r['expected_match']))
    int8 = sum(1 for r in rows if r['torch_dec'] == r['expected_match'])
    svg = sum(1 for r in rows if r['svg_dec'] == r['expected_match'])
    agree = sum(1 for r in rows if r['agree'] == '1')
    verified = sum(1 for r in rows if r['xo_verified'] == 'YES')
    md, q1, q3 = med_iqr([float(r['inference_end_ms']) for r in rows])
    print(f'{"Face verify":11s} N={n:3d} | FP32 {fp32}/{n} | INT8 {int8}/{n} | XO SVG {svg}/{n} | '
          f'SVG/INT8 {agree}/{n} | {md:.2f} s ({q1:.2f}-{q3:.2f}) | xo_verified {verified}/{n}')
    print(f'{"":11s} FP32 threshold at FPR 1e-1 over {len(imp)} impostors: {thr:.6f}')


def peak_rss(bench, dedup):
    """Median across trials of the whole-Chrome-process-tree peak RSS.

    The tree is sampled, not the main thread: the chain rasterizes on the
    compositor/raster/GPU processes, where main-thread counters read near zero.
    Absolute footprint, so it includes the browser's own baseline.
    """
    if dedup:
        seen = {}
        for r in csv.DictReader(open(HERE / bench, encoding='utf-8')):
            seen.setdefault(r['image'], r)
        rows = list(seen.values())
    else:
        rows = list(csv.DictReader(open(HERE / bench, encoding='utf-8')))
    return statistics.median(float(r['peak_rss_mb']) for r in rows)


def avg_source_pixels(model):
    """Average size in pixels of the protected source image the graph consumes.

    Cup and face inputs are a fixed size, so their 'average' is exact. Cats/dogs
    draws original photographs whose dimensions vary (66 distinct sizes over the
    100-image manifest, 26,100 to 250,000 px), so only that entry is a real mean.
    Sizes come from source_sizes.csv, measured from the staged image files.
    """
    rows = [r for r in csv.DictReader(open(HERE / 'source_sizes.csv', encoding='utf-8'))
            if r['model'] == model]
    px = [int(r['width']) * int(r['height']) for r in rows]
    return statistics.mean(px), len(px), min(px), max(px)


def sameorigin():
    """The SAME-ORIGIN time column, from analysis/timing_sameorigin.py's summaries.

    A different mechanism from the cross-origin time printed above, on the same
    compiled graph: here the page owns the pixels, so it decodes the blob SVG into
    a canvas and reads the decision back directly, and the span is measured with
    performance.now(). The cross-origin number cannot do that -- it infers the
    same work from when requestAnimationFrame stops being delayed. Report them as
    two columns; never subtract or average them.

    Chrome cannot decode an SVG blob with createImageBitmap (InvalidStateError),
    so the decode is the HTMLImageElement path -- `decode_path` records which
    branch actually ran, for this and for the same-origin demo's published platform rows.
    """
    print('\nSame-origin inference time (analysis/timing_sameorigin.py):')
    for model, label in (('catsdogs_nearest', 'Cats/dogs'), ('cup', 'Cup'),
                         ('face', 'Face verify')):
        p = HERE / f'sameorigin_timing_{model}.json'
        if not p.exists():
            print(f'  {label:11s} not measured on this machine ({p.name} missing)')
            continue
        d = json.load(open(p, encoding='utf-8'))
        s = d['sop_ms']
        print(f"  {label:11s} {s['median']:8.2f} ms  (IQR {s['q1']:.2f}-{s['q3']:.2f})  "
              f"n={d['n_measurements']} over {d['n_probes']} probes  "
              f"decode_path={d['decode_path']}  decision {d['decision_agreement']}")
    print('  span: decode(blob SVG carrying the chain) -> drawImage -> getImageData')


def complexity():
    print('\nProcessed pixels and SVG complexity:')
    benches = {'catsdogs': ('catsdogs_nearest_bench.csv', False),
               'cup': ('cup_bench.csv', True),
               'face': ('face_fixed_fpr_xo_1e-1_200.csv', False)}
    for model, label in (('catsdogs', 'Cats/dogs'), ('cup', 'Cup'), ('face', 'Face verify')):
        e = json.load(open(HERE / f'complexity_{model}.json', encoding='utf-8'))[0]
        rss = peak_rss(*benches[model])
        # half-up, not Python's banker's rounding: the face median is exactly
        # 1042.5 and `f'{rss:.0f}'` would render it 1042 while the paper says 1043.
        rss_mb = int(rss + 0.5)
        mean_px, n, lo, hi = avg_source_pixels(model)
        span = '' if lo == hi else f'  (range {lo:,}-{hi:,} over {n} images)'
        print(f'  {label:11s} {mean_px:>9,.0f} px | '
              f'{e["n_primitives"]:,} primitives / {rss_mb:,} MB peak RSS{span}')
    print('  processed pixels = mean pixel area of the protected source image')
    print('  peak RSS = median over trials of peak_rss_mb (whole Chrome process tree)')


if __name__ == '__main__':
    print('Recorded CNN cross-origin inference, Chromium 151\n')
    classification('catsdogs_nearest_bench.csv', 'catsdogs_nearest_xo_manifest_fp32.csv',
                   'catsdogs', 'Cats/dogs')
    classification('cup_bench.csv', 'cup_xo_manifest_fp32.csv', 'cup', 'Cup')
    face()
    sameorigin()
    complexity()
