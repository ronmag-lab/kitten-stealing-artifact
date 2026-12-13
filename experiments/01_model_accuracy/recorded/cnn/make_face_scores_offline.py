"""Offline FP32 + INT8 face verification scores over the SAME 100,000 pairs the
browser was scored on, so all three Table 3 face arms share one population.

No browser. Uses the stage A/B split: the score is linear in the pooled activation,
so each probe is encoded once (1000 torch passes) and each identity's head is a
cheap vector op over all probes.

  INT8 arm  -- exactly `run_face_onepass.torch_score`: clip01(kp@v) - clip01(kn@v) + bias.
               This is the reference the cross-origin runner stores as `torch_dec`.
  FP32 arm  -- L2 distance from the FP32 embedding to the enrolled centroid, negated
               so higher = more similar. Matches `eval_100_identities.json`'s
               `genuine_dists`/`impostor_dists` convention (see
               the results-overview figure: "L2 centroid distances").

Writes a dated CSV; never touches face_svg_evaluation_100000_pairs.csv.
"""
import csv
import os
import sys
from datetime import date
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[4]
BASE = REPO / 'experiments'
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(REPO / 'compiler'))
sys.path.insert(0, str(BASE / 'fidelity'))
sys.path.insert(0, str(BASE / 'xo'))

import chains                                    # noqa: E402
from run_face_onepass import build_face_context, clip01   # noqa: E402

BROWSER_CSV = BASE / 'face_svg_evaluation_100000_pairs.csv'
OUT = BASE / f'face_scores_offline_{date.today():%Y%m%d}.csv'


def tpr_at_fpr(gen_scores, imp_scores, fpr):
    """Threshold = the k-th highest impostor score, k = round(fpr * N_impostor).
    Global (one threshold for all identities), not per-identity."""
    imp_desc = np.sort(np.asarray(imp_scores))[::-1]
    k = max(int(round(fpr * len(imp_desc))), 1)
    thr = float(imp_desc[k - 1])
    tpr = int(np.sum(np.asarray(gen_scores) >= thr))
    fa = int(np.sum(np.asarray(imp_scores) >= thr))
    return thr, tpr, len(gen_scores), fa, len(imp_scores)


def main():
    print('loading browser pair list ...')
    with open(BROWSER_CSV, encoding='utf-8') as fh:
        browser_rows = list(csv.DictReader(fh))
    probes = sorted({r['probe'] for r in browser_rows})
    identities = sorted({r['identity'] for r in browser_rows}, key=int)
    print(f'  {len(browser_rows)} pairs, {len(probes)} probes, {len(identities)} identities')

    ctx = build_face_context(calibration_count=200)
    K, fgen = ctx.K, ctx.generator

    import torchvision.transforms as T
    from PIL import Image
    tf = T.Compose([T.Resize((K.IMG_H, K.IMG_W),
                             interpolation=T.InterpolationMode.NEAREST),
                    T.ToTensor()])

    cwd = Path.cwd()
    os.chdir(REPO / 'models' / 'face')
    try:
        fp32_enc = K.load_fp32()

        print(f'encoding {len(probes)} probes (INT8 pooled + FP32 embedding) ...')
        import torch
        pooled = {}
        emb = {}
        for n, name in enumerate(probes):
            img = Image.open(Path(K.DEMO_FACES_DIR) / name).convert('RGB')
            x = tf(img).unsqueeze(0)
            a = fgen.capture_pooled_activation(ctx.int8_encoder, x)
            pooled[name] = np.asarray(a, dtype=np.float64).reshape(-1)
            with torch.no_grad():
                e = fp32_enc(x)
                if isinstance(e, (tuple, list)):
                    e = e[0]
                emb[name] = np.asarray(e, dtype=np.float64).reshape(-1)
            if (n + 1) % 100 == 0:
                print(f'  {n+1}/{len(probes)}')

        print(f'scoring {len(identities)} identity heads ...')
        rows = []
        for j, ident in enumerate(identities):
            centroid = ctx.identity_centroids[ident]
            kp, kn, bias, _norm = fgen.compute_embedding_score_kernel(
                ctx.embedding_weight, ctx.embedding_bias, centroid, ctx.input_scale,
                calibration_activations=ctx.calibration_activations)
            kpv, knv = kp.reshape(-1), kn.reshape(-1)
            for name in probes:
                v = pooled[name]
                s_int8 = float(clip01(kpv @ v) - clip01(knv @ v) + bias)
                s_fp32 = float(-np.linalg.norm(emb[name] - centroid))
                rows.append({
                    'probe': name, 'identity': ident,
                    'score_fp32': s_fp32, 'score_int8': s_int8,
                    'genuine': int(name.split('_')[0] == ident),
                })
            if (j + 1) % 10 == 0:
                print(f'  {j+1}/{len(identities)}')
    finally:
        os.chdir(cwd)

    with open(OUT, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=['probe', 'identity', 'score_fp32',
                                           'score_int8', 'genuine'])
        w.writeheader()
        w.writerows(rows)
    print(f'-> {OUT}  ({len(rows)} pairs)')

    # ---- metrics on one shared population -------------------------------
    key = {(r['probe'], r['identity']): r for r in rows}
    browser = {(r['probe'], r['identity']): r for r in browser_rows}
    shared = sorted(set(key) & set(browser))
    print(f'\nshared pairs: {len(shared)}')

    arms = {
        'FP32   ': [(key[k]['score_fp32'], key[k]['genuine']) for k in shared],
        'INT8   ': [(key[k]['score_int8'], key[k]['genuine']) for k in shared],
        'Browser': [(float(browser[k]['score']), key[k]['genuine']) for k in shared],
    }

    print(f'\nTPR at global FPR = 1e-1  (N={len(shared)} pairs)')
    thresholds = {}
    for label, pairs in arms.items():
        g = [s for s, y in pairs if y == 1]
        i = [s for s, y in pairs if y == 0]
        thr, tpr, ng, fa, ni = tpr_at_fpr(g, i, 0.1)
        thresholds[label] = thr
        print(f'  {label}  TPR {tpr}/{ng} = {tpr/ng*100:.2f}%   '
              f'FA {fa}/{ni} = {fa/ni:.4f}   thr={thr:.6f}')

    # decision agreement: each arm thresholded at its own FPR=1e-1 operating point
    d_int8 = np.array([s >= thresholds['INT8   '] for s, _ in arms['INT8   ']])
    d_svg = np.array([s >= thresholds['Browser'] for s, _ in arms['Browser']])
    agree = int(np.sum(d_int8 == d_svg))
    print(f'\nSVG-INT8 decision agreement: {agree}/{len(shared)} = '
          f'{agree/len(shared)*100:.2f}%')

    d_fp32 = np.array([s >= thresholds['FP32   '] for s, _ in arms['FP32   ']])
    ag2 = int(np.sum(d_fp32 == d_int8))
    print(f'FP32-INT8 decision agreement: {ag2}/{len(shared)} = '
          f'{ag2/len(shared)*100:.2f}%')


if __name__ == '__main__':
    main()
