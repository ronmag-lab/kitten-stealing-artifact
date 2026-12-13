"""FP32 decisions over the exact cross-origin manifests used by bench_xo.py.

Offline: torch only, no browser. Fills the `FP32 / truth` column of Table 4.

Ground truth comes from `chain.reference(...)['true']` (the chain's own label_fn),
not from filename guessing. INT8 comes from `chain.reference(...)['pred']`, which is
what bench_xo.py stores as `true_dec` -- so this also re-derives the INT8 column
from the same source the bench used.
"""
import csv
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parent
REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / 'experiments'))
sys.path.insert(0, str(REPO / 'compiler'))

import chains  # noqa: E402


def manifest(model, chain):
    """The same probe list bench_xo.py used: samples/<model>_100.csv, else the image dir."""
    sample_csv = REPO / 'experiments/_shared/samples' / f'{model}_100.csv'
    if sample_csv.exists():
        with open(sample_csv, encoding='utf-8') as fh:
            return [r['image'] for r in csv.DictReader(fh)]
    return [p.name for p in chain.images(limit=100)]


def run(model):
    chain = chains.load(model)
    image_dir = Path(chain.image_dir)
    names = manifest(model, chain)
    assert len(names) == 100, f'{model}: expected 100 probes, got {len(names)}'
    assert chain.has_fp32, f'{model}: no fp32_reference_fn wired'

    rows = []
    for name in names:
        path = image_dir / name
        ref = chain.reference(path)
        fp32 = chain.fp32_reference(path)
        rows.append({
            'image': name,
            'true': ref['true'],
            'int8_pred': ref['pred'],
            'fp32_pred': fp32['pred'],
        })

    n = len(rows)
    fp32_ok = sum(1 for r in rows if r['fp32_pred'] == r['true'])
    int8_ok = sum(1 for r in rows if r['int8_pred'] == r['true'])
    agree = sum(1 for r in rows if r['fp32_pred'] == r['int8_pred'])
    print(f'{model:18s} N={n}  FP32/truth {fp32_ok}/{n}  INT8/truth {int8_ok}/{n}  '
          f'FP32-INT8 agree {agree}/{n}')

    out = REPO / 'experiments' / f'{model}_xo_manifest_fp32.csv'
    with open(out, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=['image', 'true', 'int8_pred', 'fp32_pred'])
        w.writeheader()
        w.writerows(rows)
    print(f'  -> {out}')
    return rows


if __name__ == '__main__':
    for model in ('catsdogs_nearest', 'cup'):
        run(model)
