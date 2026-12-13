"""
eval_face_svg.py
================
End-to-end face-verification accuracy for the SVG-compiled model -- the number
that has never existed for this project. Prior validation stopped at the
pre-pool feature map; the recorded AUC 0.9784 (FP32) / 0.9574 (INT8) are
PyTorch-side only and say nothing about the compiled SVG.

Consumes `face_pooled_capture.csv` (see capture_pooled_batch.py). Because the
score is linear in the pooled activation, every identity's centroid can be
scored offline from one capture per image -- no browser here at all.

Reports, per identity and pooled over all of them:
  * SVG vs PyTorch-INT8 DECISION AGREEMENT at the 0.5 threshold
  * ROC AUC for SVG and for PyTorch-INT8, computed on identical pairs
  * how often the SVG's pooled error alone flips a decision

Usage:
    python eval_face_svg.py [--csv face_pooled_capture.csv]
"""
import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

import face_model_kit as K
from svg_cnn_generator_generic import (
    capture_pooled_activation,
    compute_embedding_score_kernel,
)

BASE = Path(K.BASE_DIR)


def roc_auc(scores, labels):
    """AUC via rank statistic (Mann-Whitney U); ties get average rank."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=int)
    n_pos, n_neg = int((labels == 1).sum()), int((labels == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    order = np.argsort(scores, kind='mergesort')
    ranks = np.empty(len(scores), dtype=np.float64)
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return (ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', default=str(BASE / 'face_pooled_capture.csv'))
    ap.add_argument('--space', choices=['fp32', 'int8'], default='fp32',
                    help='which stored centroid to score against')
    args = ap.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise SystemExit(f'no capture at {csv_path}; run capture_pooled_batch.py first')

    svg_pooled = {}
    with open(csv_path, newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            img = row['image']
            svg_pooled[img] = np.asarray(
                [float(row[f'v{i}']) for i in range(384)], dtype=np.float64)
    print(f'captured images   : {len(svg_pooled)}')

    int8_enc = K.load_int8()
    fp32_enc = K.load_fp32()
    _, raw_scales = K.block_scales(int8_enc)
    in_scale = raw_scales['blk_8']

    tf = transforms.Compose([
        transforms.Resize((K.IMG_H, K.IMG_W),
                          interpolation=transforms.InterpolationMode.NEAREST),
        transforms.ToTensor()])

    # PyTorch pooled activation for exactly the captured images.
    pt_pooled = {}
    with torch.no_grad():
        for img in svg_pooled:
            x = tf(Image.open(BASE / img).convert('RGB')).unsqueeze(0)
            pt_pooled[img] = capture_pooled_activation(int8_enc, x) * 255.0
    print(f'pytorch reference : {len(pt_pooled)} activations')

    W = fp32_enc.embedding.weight.detach().numpy()
    b = fp32_enc.embedding.bias.detach().numpy()
    calib = [v / 255.0 for v in list(pt_pooled.values())[:200]]

    ids = json.load(open(K.JSON_PATH))['identities']
    by_id = {str(i['identity_id']): i for i in ids}

    groups = defaultdict(list)
    for img in svg_pooled:
        stem = os.path.basename(img)[:-4]
        ident, _, rest = stem.partition('_')
        kind = rest.split('_')[0]
        if kind in ('genuine', 'impostor'):
            groups[ident].append((img, 1 if kind == 'genuine' else 0))

    def _stored(v):
        """One 8-bit channel: clamp to [0,1] then quantize to 1/255."""
        return float(np.round(np.clip(v, 0.0, 1.0) * 255.0) / 255.0)

    all_svg, all_pt, all_lab = [], [], []
    per_id, flips, n_branch_overflow = [], 0, 0
    for ident, items in sorted(groups.items()):
        meta = by_id.get(ident)
        if meta is None:
            continue
        centroid = np.asarray(meta[args.space]['centroid'], dtype=np.float64)
        kp, kn, bias_shift, _norm = compute_embedding_score_kernel(
            W, b, centroid, in_scale, calibration_activations=calib)
        kpv, knv = kp.reshape(-1), kn.reshape(-1)
        over = max(float(kpv @ (v / 255.0)) for v in
                   [pt_pooled[i] for i, _ in items])
        if over > 1.0:
            n_branch_overflow += 1

        s_svg, s_pt, labs = [], [], []
        for img, lab in items:
            # Model what EmbeddingLogitsHead actually does: each branch is
            # stored in its own 8-bit channel, then subtracted once in alpha.
            # Scoring the net kernel in unclamped float would overstate this --
            # the branches are what the browser has to fit in [0,1].
            ss = _stored(kpv @ (svg_pooled[img] / 255.0)) \
                 - _stored(knv @ (svg_pooled[img] / 255.0)) + bias_shift + 0.5
            sp = _stored(kpv @ (pt_pooled[img] / 255.0)) \
                 - _stored(knv @ (pt_pooled[img] / 255.0)) + bias_shift + 0.5
            s_svg.append(ss); s_pt.append(sp); labs.append(lab)
            if (ss > 0.5) != (sp > 0.5):
                flips += 1
        per_id.append((ident, roc_auc(s_svg, labs), roc_auc(s_pt, labs),
                       float(np.mean([(a > 0.5) == (b_ > 0.5)
                                      for a, b_ in zip(s_svg, s_pt)]))))
        all_svg += s_svg; all_pt += s_pt; all_lab += labs

    # The browser stores score_shifted in an 8-bit channel: it CLAMPS to [0,1]
    # and quantizes to 1/255. Scoring in unclamped float overstates the AUC,
    # because `score = dot/norm + 0.5` has range [-0.3, 1.3] (|dot/norm| <= 1/
    # safety = 0.8), so genuine scores above 1.0 really do saturate and become
    # ties. Report both: float is the head's ceiling, stored is what ships.
    def as_stored(v):
        return np.round(np.clip(np.asarray(v), 0.0, 1.0) * 255.0) / 255.0

    svg_stored = as_stored(all_svg)
    pt_stored = as_stored(all_pt)
    n_hi = int((np.asarray(all_svg) > 1.0).sum())
    n_lo = int((np.asarray(all_svg) < 0.0).sum())

    n = len(all_lab)
    agree = float(np.mean([(a > 0.5) == (b_ > 0.5) for a, b_ in zip(all_svg, all_pt)]))
    print()
    print(f'identities scored : {len(per_id)}   pairs {n} '
          f'({sum(all_lab)} genuine / {n - sum(all_lab)} impostor)')
    print()
    print('--- decision agreement, SVG vs PyTorch-INT8 (threshold 0.5) ---')
    print(f'  agreement {agree:.4f}   disagreements {flips}/{n}')
    print()
    print('--- ROC AUC on identical pairs ---')
    print(f'  SVG          float {roc_auc(all_svg, all_lab):.4f}   '
          f'as-stored 8-bit {roc_auc(svg_stored, all_lab):.4f}')
    print(f'  PyTorch INT8 float {roc_auc(all_pt, all_lab):.4f}   '
          f'as-stored 8-bit {roc_auc(pt_stored, all_lab):.4f}')
    print(f'  recorded INT8 baseline (whole eval set) 0.9574')
    print()
    print('--- 8-bit storage saturation ---')
    print(f'  identities whose score_pos branch overflows [0,1]: '
          f'{n_branch_overflow}/{len(per_id)}  '
          f'(bound_mode="branch" should make this 0)')
    print(f'  final score clipped high (>1.0): {n_hi}/{n}   low (<0.0): {n_lo}/{n}')
    print(f'  distinct stored codes: {len(np.unique(svg_stored))} of {n} pairs')
    if n_hi + n_lo:
        print('  the +0.5 pedestal is costing real separation here -- scores that '
              'saturate become ties')
    print()
    print('--- score separation ---')
    g = np.array([s for s, l in zip(all_svg, all_lab) if l == 1])
    i_ = np.array([s for s, l in zip(all_svg, all_lab) if l == 0])
    print(f'  SVG genuine  mean {g.mean():+.4f}  std {g.std():.4f}')
    print(f'  SVG impostor mean {i_.mean():+.4f}  std {i_.std():.4f}')
    print(f'  margin from 0.5: genuine {abs(g.mean()-0.5)*255:.1f} codes, '
          f'impostor {abs(i_.mean()-0.5)*255:.1f} codes')
    worst = sorted(per_id, key=lambda r: r[3])[:5]
    print()
    print('--- 5 identities with lowest SVG/PyTorch agreement ---')
    for ident, a_svg, a_pt, ag in worst:
        print(f'  {ident}: agreement {ag:.3f}  AUC svg {a_svg:.3f} / pt {a_pt:.3f}')


if __name__ == '__main__':
    main()
