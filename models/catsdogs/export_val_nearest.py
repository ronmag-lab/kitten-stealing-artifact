"""
export_val_nearest.py
=====================
Exports the 5,000 validation originals as NEAREST-resized 64x64 grayscale PNGs,
the nearest-checkpoint twin of the legacy bilinear `val_svg_batch/`.

Why this exists: Table 3 is a SAME-ORIGIN fidelity table, and its browser arm is
driven by `fidelity/run_eval.py`, which builds ONE static defs block and ONE
canvas size for the whole run. The deployed `catsdogs_nearest` chain instead
carries per-probe geometry (a resize filter per JPEG size) that only
`analysis/bench_xo.py` honours, so pointing `run_eval.py` at it would silently
rasterize real JPEGs into a 64x64 box with no resize filter -- a bilinear
downscale, wrong numbers, no error. Pre-resizing here removes the resize stage
from the page entirely: the browser gets exactly the tensor the INT8 reference
gets, so the run measures compilation + rasterizer cost and nothing else.

The resize itself is not lost -- it is Table 4's (cross-origin) business, where
`bench_xo.py` does perform it in-browser per probe.

    python export_val_nearest.py                 # write all 5000
    python export_val_nearest.py --limit 20      # quick subset
    python export_val_nearest.py --verify        # bit-exactness over what exists

`--verify` compares every exported PNG, read back the way the evaluator reads it,
against `load_original_nearest()` on its source JPEG. It checks the WHOLE range,
never a prefix: `val_svg_batch/` looked nearest for its first ~50 files and is
bilinear everywhere else, and that sampling trap has cost two days already.
"""
import argparse
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

# The kit lives at the repo root in the research repo and next to this script in
# the standalone artifact repo -- and the research repo has a duplicate copy here
# whose BASE_DIR has no PetImages, so the root copy has to win. Probe outward-in.
_HERE = Path(__file__).resolve()
for _cand in (_HERE.parents[3], _HERE.parents[2], _HERE.parent):
    if (_cand / 'catsdogs_model_kit.py').exists():
        sys.path.insert(0, str(_cand))
        break
import catsdogs_model_kit as K                                  # noqa: E402

# Sibling of the kit that actually got imported, so the chain and this script
# always agree on where the export lives.
OUT_DIR = Path(K.__file__).resolve().parent / 'val_svg_batch_nearest'

# The first two ops of `catsdogs_model_kit._NEAREST_TF`, in the same order --
# resize on the RGB image, then grayscale. Reversing them changes the pixels.
_EXPORT_TF = transforms.Compose([
    transforms.Resize((K.IMG_SIZE, K.IMG_SIZE),
                      interpolation=transforms.InterpolationMode.NEAREST),
    transforms.Grayscale(num_output_channels=1)])

_TO_TENSOR = transforms.ToTensor()


def export_name(i, path):
    """Position in the val-loader order plus the label: `img_0007_dog.png`."""
    return f'img_{i:04d}_{K.original_label(path)}.png'


def export(limit=0, force=False):
    paths = K.val_originals(limit)
    OUT_DIR.mkdir(exist_ok=True)
    written = skipped = 0
    for i, path in enumerate(paths):
        out = OUT_DIR / export_name(i, path)
        if out.exists() and not force:
            skipped += 1
            continue
        try:
            with Image.open(path) as im:
                _EXPORT_TF(im.convert('RGB')).save(out)
        except Exception as exc:                       # a corrupt PetImages file
            raise SystemExit(f'{path}: {exc}\n'
                             f'position {i} in the val order -- do not skip it, '
                             f'the index has to stay aligned with '
                             f'catsdogs_model_kit.val_originals()')
        written += 1
        if (i + 1) % 250 == 0:
            print(f'\r  {i+1}/{len(paths)}', end='', flush=True)
    print(f'\r  {len(paths)} images: {written} written, {skipped} already there '
          f'-> {OUT_DIR}')


def verify(limit=0):
    """Every exported PNG must decode to the tensor the INT8 reference sees."""
    paths = K.val_originals(limit)
    checked = bad = 0
    worst = 0.0
    missing = []
    for i, path in enumerate(paths):
        png = OUT_DIR / export_name(i, path)
        if not png.exists():
            missing.append(png.name)
            continue
        with Image.open(png) as im:
            got = _TO_TENSOR(im.convert('L')).unsqueeze(0)
        want = K.load_original_nearest(path)
        d = float((got - want).abs().max())
        worst = max(worst, d)
        checked += 1
        bad += (d != 0.0)
        if (i + 1) % 250 == 0:
            print(f'\r  {i+1}/{len(paths)}  mismatches {bad}', end='', flush=True)
    print(f'\r  checked {checked} PNGs over val positions 0..{len(paths)-1}: '
          f'{bad} mismatches, worst |diff| {worst:.6g}')
    if missing:
        print(f'  {len(missing)} not exported yet, first: {missing[:3]}')
    if bad:
        raise SystemExit('NOT bit-exact -- the export does not match '
                         'load_original_nearest(); do not run the evaluator')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--force', action='store_true', help='re-write existing PNGs')
    ap.add_argument('--verify', action='store_true',
                    help='only verify what is already exported')
    args = ap.parse_args()

    if not args.verify:
        export(args.limit, args.force)
    verify(args.limit)


if __name__ == '__main__':
    main()
