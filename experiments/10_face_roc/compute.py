#!/usr/bin/env python3
"""Empirical ROC on the same 100,000 enrolled-identity pairs in all three arms."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'experiments/01_model_accuracy/recorded/cnn'


def keyed(path):
    with path.open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    result = {(r['probe'], r['identity']): r for r in rows}
    if len(result) != len(rows):
        raise RuntimeError(f'Duplicate probe/identity keys: {path}')
    return result


def roc(scored):
    ordered = sorted(scored, reverse=True)
    positives = sum(y for _, y in ordered)
    negatives = len(ordered) - positives
    points = [(0.0, 0.0, math.inf)]
    tp = fp = i = 0
    while i < len(ordered):
        threshold = ordered[i][0]
        while i < len(ordered) and ordered[i][0] == threshold:
            tp += ordered[i][1]
            fp += 1 - ordered[i][1]
            i += 1
        points.append((fp / negatives, tp / positives, threshold))
    auc = sum((b[0] - a[0]) * (a[1] + b[1]) / 2 for a, b in zip(points, points[1:]))
    impostors = sorted((s for s, y in scored if not y), reverse=True)
    operating = []
    for target in (0.1, 0.01, 0.001):
        k = max(round(target * negatives), 1)
        threshold = impostors[k - 1]
        operating.append(dict(target_fpr=target, threshold=threshold,
            achieved_fpr=sum(s >= threshold and not y for s, y in scored) / negatives,
            tpr=sum(s >= threshold and y for s, y in scored) / positives,
            conservative_roc_tpr=max(p[1] for p in points if p[0] <= target)))
    return points, dict(auc=auc, genuine=positives, impostor=negatives, operating_points=operating)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--plot', action='store_true', help='write publication-exportable PNG and SVG using matplotlib')
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists() or out.is_relative_to(ROOT / 'experiments') or out.is_relative_to(ROOT / 'experiments/_shared/rebuttal'):
        raise RuntimeError('Choose a fresh output outside frozen experiment directories')
    off_path = DATA / 'face_fp32_int8_evaluation_100000_pairs.csv'
    svg_path = DATA / 'face_svg_evaluation_100000_pairs.csv'
    off, svg = keyed(off_path), keyed(svg_path)
    if set(off) != set(svg) or len(off) != 100000:
        raise RuntimeError('Expected identical complete 100,000-pair populations')
    arms = dict(FP32=[], INT8=[], SVG=[])
    for key, r in off.items():
        label = int(r['genuine'])
        if label not in (0, 1) or label != int(svg[key]['genuine']):
            raise RuntimeError(f'Label mismatch: {key}')
        for arm, score in [('FP32', r['score_fp32']), ('INT8', r['score_int8']), ('SVG', svg[key]['score'])]:
            value = float(score)
            if not math.isfinite(value):
                raise RuntimeError(f'Nonfinite score: {key}, {arm}')
            arms[arm].append((value, label))
    curves, metrics = {}, {}
    for arm, pairs in arms.items():
        curves[arm], metrics[arm] = roc(pairs)
        if (metrics[arm]['genuine'], metrics[arm]['impostor']) != (1000, 99000):
            raise RuntimeError('Unexpected face class counts')
    out.mkdir(parents=True)
    for arm, points in curves.items():
        with (out / f'roc_{arm.lower()}.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['fpr', 'tpr', 'threshold'])
            writer.writerows(points)
    report = dict(schema_version=1, population='100 enrolled identities, 1,000 genuine + 99,000 impostor pairs',
        scope='Descriptive empirical ROC on the saved evaluation population; not independently calibrated held-out deployment thresholds',
        threshold_policy='Same pooled impostor rank as compute_table3.py, decision score >= threshold; ties may exceed nominal FPR',
        conservative_policy='Maximum observed ROC TPR with achieved FPR <= target; no interpolation',
        input_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (off_path, svg_path)}, arms=metrics)
    (out / 'metrics.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    if args.plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.4, 4.5), layout='constrained')
        for arm, points in curves.items():
            visible = [(x, y) for x, y, _ in points if x > 0]
            ax.step([p[0] for p in visible], [p[1] for p in visible], where='post',
                    label=f'{arm} (AUC {metrics[arm]["auc"]:.4f})')
        ax.set(xscale='log', xlim=(1/99000, 1), ylim=(0, 1.01),
               xlabel='False positive rate', ylabel='True positive rate',
               title='Face verification: matched evaluation pairs')
        ax.grid(alpha=0.25)
        ax.legend(loc='lower right')
        fig.savefig(out / 'face_roc.svg')
        fig.savefig(out / 'face_roc.png', dpi=220)
        plt.close(fig)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
