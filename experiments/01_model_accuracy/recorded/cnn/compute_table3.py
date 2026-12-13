"""Recompute every cell of Table 3 (same-origin fidelity) from the CSVs in THIS directory.

    python compute_table3.py

No torch, no browser, no imports from the rest of the tree: if the numbers in the
paper ever disagree with this script's output, the paper is wrong.

Column meanings (mirrors the paper's prose):
  FP32 metric        reference float model, evaluated against the ground-truth label
  INT8 metric        quantized deployment model; FP32->INT8 is the cost of quantization
  Browser SVG metric compiled filter graph rendered same-origin, read back from a canvas;
                     INT8->SVG is the cost of compilation + the browser rasterizer
  SVG-INT8 agreement fraction where graph and quantized model agree, right or wrong

The cats/dogs rows EXCLUDE the PTQ calibration images. `KittenStealingGeneric.ipynb`
cell 5 calibrated with `num_calibration_batches = 10` over `val_loader`
(`BATCH_SIZE = 64`, `shuffle = False`), i.e. the first 640 validation images, so
those images are not held-out data and cannot be scored as if they were. The
exports are written in that same loader order, bit-exact at all 5,000 positions
(`models/catsdogs/export_val_nearest.py --verify`), so a row's own filename index
is the membership test: `img_0000..img_0639` calibrated, `img_0640..` did not.
Cup and face are untouched -- cup's whole val set went into calibration and is
being handled by a retrain, and face is QAT on training identities with no
post-training calibration at all.
"""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent


REQUIRED = ('true_label', 'fp32_pred', 'pt_pred', 'svg_pred')

# Row counts the paper prints. A CSV that has been truncated, half-appended or
# swapped for another arm shows up here rather than as a quietly different
# percentage: `run_eval.py` APPENDS and resumes, so a partial file is a normal
# intermediate state and must never be read as a finished population.
# The first `CALIB_N` validation images, in loader order, are the ones the
# notebook fed to the observers. Dropped from the cats/dogs populations.
CALIB_N = 640

EXPECTED_N = {
    'catsdogs_nearest_test_4360_calibration_640.csv': 5000,
    'catsdogs_eval_5000_with_fp32.csv': 5000,
    'cup_validation_122_images.csv': 122,
}


def val_index(image):
    """`img_0055_cat.png` -> 55, the image's position in the val loader."""
    return int(image.split('_')[1])


def classification(fname, label, strict=True, calib_n=0):
    rows = list(csv.DictReader(open(HERE / fname, encoding='utf-8')))
    n = len(rows)
    if strict:
        missing = [c for c in REQUIRED if not rows or c not in rows[0]]
        if missing:
            raise SystemExit(f'{fname}: missing column(s) {missing} -- this is not '
                             f'a FP32/INT8/SVG fidelity CSV')
        want = EXPECTED_N.get(fname)
        if want is not None and n != want:
            raise SystemExit(f'{fname}: {n} rows, expected {want}. An unfinished or '
                             f'truncated run is not a population -- rerun to '
                             f'completion (run_eval.py resumes) before citing it.')
        if len({r['svg_pred'] for r in rows}) < 2:
            raise SystemExit(f'{fname}: svg_pred is constant -- the render is '
                             f'input-independent, the numbers are meaningless')
    if calib_n:
        dropped = {val_index(r['image']) for r in rows if val_index(r['image']) < calib_n}
        if dropped != set(range(calib_n)):
            raise SystemExit(f'{fname}: the rows below index {calib_n} are not exactly '
                             f'positions 0..{calib_n - 1} ({len(dropped)} found). The '
                             f'filename index is no longer the val-loader position -- do '
                             f'NOT report this as a calibration-free population.')
        rows = [r for r in rows if val_index(r['image']) >= calib_n]
        n = len(rows)
    fp32 = sum(1 for r in rows if r['fp32_pred'] == r['true_label'])
    int8 = sum(1 for r in rows if r['pt_pred'] == r['true_label'])
    svg = sum(1 for r in rows if r['svg_pred'] == r['true_label'])
    agree = sum(1 for r in rows if r['svg_pred'] == r['pt_pred'])
    print(f'{label:12s} N={n:6d} | FP32 {fp32/n*100:6.2f}% | INT8 {int8/n*100:6.2f}% | '
          f'SVG {svg/n*100:6.2f}% | SVG-INT8 {agree/n*100:6.2f}%')


def tpr_at_fpr(scored, fpr=0.1):
    """One global threshold: the k-th highest impostor score, k = round(fpr * N_impostor).
    Chosen on the pooled impostor distribution, not per identity."""
    genuine = [s for s, y in scored if y]
    imp = sorted((s for s, y in scored if not y), reverse=True)
    k = max(int(round(fpr * len(imp))), 1)
    thr = imp[k - 1]
    return sum(1 for s in genuine if s >= thr), len(genuine), thr


def face():
    off = list(csv.DictReader(open(HERE / 'face_fp32_int8_evaluation_100000_pairs.csv',
                                   encoding='utf-8')))
    browser = {(r['probe'], r['identity']): float(r['score'])
               for r in csv.DictReader(open(HERE / 'face_svg_evaluation_100000_pairs.csv',
                                            encoding='utf-8'))}
    arms = {'FP32': [], 'INT8': [], 'SVG': []}
    for r in off:
        y = int(r['genuine'])
        arms['FP32'].append((float(r['score_fp32']), y))
        arms['INT8'].append((float(r['score_int8']), y))
        arms['SVG'].append((browser[(r['probe'], r['identity'])], y))

    n = len(off)
    n_gen = sum(1 for r in off if r['genuine'] == '1')
    cells, thr = [], {}
    for arm in ('FP32', 'INT8', 'SVG'):
        t, ng, th = tpr_at_fpr(arms[arm])
        thr[arm] = th
        cells.append(f'{arm} {t/ng*100:6.2f}%')
    d_int8 = [s >= thr['INT8'] for s, _ in arms['INT8']]
    d_svg = [s >= thr['SVG'] for s, _ in arms['SVG']]
    agree = sum(1 for a, b in zip(d_int8, d_svg) if a == b)
    print(f'{"Face verify":12s} N={n:6d} | ' + ' | '.join(cells) +
          f' | SVG-INT8 {agree/n*100:6.2f}%')
    print(f'{"":12s} population: {n_gen} genuine + {n - n_gen} impostor pairs, '
          f'TPR at global FPR 1e-1')


if __name__ == '__main__':
    print('Classification accuracy and same-origin fidelity\n')
    print(f'cats/dogs: the first {CALIB_N} val images went into PTQ calibration '
          f'and are excluded\n')
    # The DEPLOYED cats/dogs checkpoint is the nearest one (85%_18K_nearest.pth);
    # it is the only one the paper cites, so it is the only one that prints as a
    # table row. Population: the val originals resized NEAREST to 64x64
    # (`val_svg_batch_nearest/`, built by models/catsdogs/export_val_nearest.py,
    # bit-exact vs load_original_nearest at all 5,000 positions), scored through
    # chain `catsdogs_nearest_pre` -- minus the CALIB_N calibration images, leaving
    # 4,360 genuinely held-out images.
    classification('catsdogs_nearest_test_4360_calibration_640.csv', 'Cats/dogs', calib_n=CALIB_N)
    classification('cup_validation_122_images.csv', 'Cup')
    face()
