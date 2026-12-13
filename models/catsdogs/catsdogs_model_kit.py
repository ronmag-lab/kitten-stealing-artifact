"""
catsdogs_model_kit.py
=====================
Reusable loader for the cats/dogs model and its INT8 quantization, so the
model can be built without running `KittenStealingGeneric.ipynb`.

`macos.py` cannot be imported for this: its module level (`macos.py:1517-1543`)
expects `val_loader` and `quantized_model` to already exist as notebook globals
and writes `index.html` as an import side effect. This module loads models and
nothing else, in the same spirit as the face model kit.

The architecture is restated here rather than imported, so nothing else has to
execute to get a model.

Calibration replays the notebook's: it calibrated on the first
`10 * BATCH_SIZE = 640` images of `val_loader` (nb cell 5), and
`export_val_loader_for_svg` wrote that same loader out, in order, as
`val_svg_batch/img_0000..`, with `shuffle=False`. Reading the first 640 PNGs in
filename order therefore replays the same calibration set. The export is
lossless for this purpose: the tensors came from `ToTensor()` of an 8-bit image,
so every value is already a multiple of 1/255 and the round-trip through
`ToPILImage` does not move it.

WHAT THIS DOES AND DOES NOT REPRODUCE. The calibration recipe and model
construction are reproduced. The individual quantized model is NOT reproduced
bit-for-bit -- predictions agree with the recorded ones on 382/400 diagnostic
images, mean |logit difference| 0.45 -- because the
notebook never saved the quantized model or its observer state, and PTQ scales
depend on it. So this rebuild is faithful to the RECIPE, not to that one
instance. That is sufficient here: the SVG chain is compiled from whichever INT8
model this returns, so "SVG vs INT8 agreement" stays a self-consistent pairing.
It does mean per-image comparison against `svg_vs_pytorch_results.csv` is
meaningless, which is moot -- that file came from the banned blob-SVG mechanism
and is superseded, not a baseline to hit.

`load_int8()` is deterministic: the observers are min/max over a fixed image
list, and `example_inputs` is only traced for shape, so repeated calls give the
same model.

    from catsdogs_model_kit import load_int8, VAL_DIR, IMG_SIZE
"""
import hashlib
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torch.ao.quantization.qconfig_mapping import get_default_qconfig_mapping
from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx
from torchvision import transforms

BASE_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
VAL_DIR = BASE_DIR / 'val_svg_batch'          # held-out export; includes calibration images
CKPT_NEAREST = BASE_DIR / '85%_18K_nearest.pth'
CKPT_BILINEAR = BASE_DIR / '85%_18K.pth'

IMG_SIZE = 64
CHANNELS = 1
NUM_CLASSES = 2

# nb cell 5: num_calibration_batches = 10, BATCH_SIZE = 64
CALIB_N = 640
BACKEND = 'fbgemm'

# Frozen INT8 instance for the NEAREST model.  PTQ uses HistogramObserver, whose
# bin choice is sensitive to CPU float rounding, so rebuilding the model on a
# different machine yields slightly different scales (one-step logit changes on
# near-tie images).  When this file is present with the pinned hash it is loaded
# instead of re-running PTQ; `freeze_int8_nearest.py` creates it and only accepts
# an instance that reproduces every frozen INT8 logit.
CKPT_NEAREST_INT8 = BASE_DIR / '85%_18K_nearest_int8.pth'
CKPT_NEAREST_INT8_SHA256 = '146b3d6fc0e45fb4bfe1d3bc9ebfefbd6ace5201b8f93b59064d043e4a301d4d'
_REBUILD_WARNED = False

# Which checkpoint produced the recorded results. The notebook's config cell
# reads `NEAREST = True`, but that is stale with respect to the run that wrote
# `svg_vs_pytorch_results.csv` and `val_svg_batch/`: scored against the recorded
# per-image logits over the first 300 images,
#     85%_18K.pth          acc 0.8500   mean|logit diff| 0.56  (vs INT8 record)
#     85%_18K_nearest.pth  acc 0.7900   mean|logit diff| 1.70
# The historical raw validation capture includes all 5,000 rows, but reportable
# metrics exclude the first 640 PTQ-calibration rows and use N=4,360. The bilinear checkpoint is
# the one that was deployed, so it is the one rebuilt here.
NEAREST = False

CLASS_NAMES = ('cat', 'dog')          # index 0 = cat, 1 = dog


def channel_shuffle(x, groups):
    b, c, h, w = x.data.size()
    x = x.view(b, groups, c // groups, h, w)
    return torch.transpose(x, 1, 2).contiguous().view(b, -1, h, w)


class SVG_DepthwiseSeparableBlock_Residual(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=5, stride=1):
        super().__init__()
        padding = kernel_size // 2
        self.groups_in = in_channels // 3
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride,
                                   padding, groups=in_channels, bias=False)
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.act1 = nn.ReLU(inplace=True)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1,
                                   groups=self.groups_in, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.act2 = nn.ReLU(inplace=True)
        self.use_res_connect = (stride == 1 and in_channels == out_channels)

    def forward(self, x):
        residual = x
        out = self.act1(self.bn1(self.depthwise(x)))
        out = self.act2(self.bn2(self.pointwise(out)))
        if self.use_res_connect:
            out = 0.5 * out + 0.5 * residual
        return channel_shuffle(out, groups=out.size(1) // 3)


class SVG_DeepMicroStudent_Expanded(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.entry = nn.Sequential(
            nn.Conv2d(1, 24, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True))
        self.features = nn.Sequential(
            SVG_DepthwiseSeparableBlock_Residual(24, 48),
            nn.MaxPool2d(kernel_size=2, stride=2),
            SVG_DepthwiseSeparableBlock_Residual(48, 48),
            SVG_DepthwiseSeparableBlock_Residual(48, 96),
            nn.MaxPool2d(kernel_size=2, stride=2),
            SVG_DepthwiseSeparableBlock_Residual(96, 96),
            SVG_DepthwiseSeparableBlock_Residual(96, 192),
            nn.MaxPool2d(kernel_size=2, stride=2),
            SVG_DepthwiseSeparableBlock_Residual(192, 384))
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(384, num_classes)

    def forward(self, x):
        x = self.features(self.entry(x))
        return self.classifier(torch.flatten(self.pool(x), 1))


_TO_TENSOR = transforms.ToTensor()


def val_images(limit=0):
    """The exported validation set, in the loader order the notebook used."""
    names = sorted(p.name for p in VAL_DIR.glob('img_*.png'))
    return names[:limit] if limit else names


def load_image(name):
    """One val image as the tensor the model expects: 1x1x64x64, grayscale."""
    img = Image.open(VAL_DIR / name).convert('L')
    if img.size != (IMG_SIZE, IMG_SIZE):
        raise AssertionError(f'{name} is {img.size}, expected {IMG_SIZE}x{IMG_SIZE}')
    return _TO_TENSOR(img).unsqueeze(0)


def true_label(name):
    """`img_0007_dog.png` -> 'dog'."""
    return name.rsplit('_', 1)[1].rsplit('.', 1)[0]


def load_fp32():
    ckpt = CKPT_NEAREST if NEAREST else CKPT_BILINEAR
    model = SVG_DeepMicroStudent_Expanded().to('cpu')
    model.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True))
    model.eval()
    return model


def load_int8(calib_n=CALIB_N):
    """PTQ exactly as the notebook did it: fbgemm, 640 calibration images."""
    model = load_fp32()
    example_inputs = (torch.randn(1, CHANNELS, IMG_SIZE, IMG_SIZE),)
    prepared = prepare_fx(model, get_default_qconfig_mapping(BACKEND), example_inputs)
    with torch.no_grad():
        for name in val_images(calib_n):
            prepared(load_image(name))
    return convert_fx(prepared)


def dummy_input():
    return torch.randn(1, CHANNELS, IMG_SIZE, IMG_SIZE)


def logits(model, x):
    with torch.no_grad():
        out = model(x)
    if hasattr(out, 'dequantize'):
        out = out.dequantize()
    return out[0].numpy()


def evaluate(model, limit=0, progress=True):
    """Accuracy over the exported val set. Returns (correct, total)."""
    names = val_images(limit)
    correct = 0
    for i, name in enumerate(names):
        pred = CLASS_NAMES[int(logits(model, load_image(name)).argmax())]
        correct += (pred == true_label(name))
        if progress and (i + 1) % 250 == 0:
            print(f'\r  {i+1}/{len(names)}  acc {correct/(i+1):.4f}', end='', flush=True)
    if progress:
        print()
    return correct, len(names)


# ---------------------------------------------------------------------------
# NEAREST-from-original pipeline
#
# The cross-origin attack serves the victim a real PetImages JPEG and does the
# downscale in the browser, where the only resize available is nearest-neighbour
# (feDisplacementMap picks source pixels). So the deployed model has to be the
# NEAREST-trained checkpoint, fed originals resized with NEAREST -- not the
# bilinear 64x64 PNGs in `val_svg_batch`. Everything above is left untouched so
# the earlier bilinear runs stay reproducible.
# ---------------------------------------------------------------------------

PETIMAGES = BASE_DIR / 'PetImages'
SEED = 777                                    # KittenStealingGeneric.ipynb cell 3

_NEAREST_TF = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE),
                      interpolation=transforms.InterpolationMode.NEAREST),
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor()])


CALIB_MANIFEST = BASE_DIR / 'calib_manifest.csv'
CALIB_ORIGINALS = BASE_DIR / 'calib_originals'


def val_originals(limit=0):
    """Original JPEG paths in the notebook's val-loader order.

    Replays `ImageFolder(PetImages)` + `randperm(seed=777)` + 80/20 split, which
    `trace_catsdogs_origins.py` verified against the exported PNGs: the
    reconstruction agreed with a pixel-exact hash match on all 100 traced
    probes, so position i here is `img_%04d` there.
    """
    if not PETIMAGES.is_dir():
        if not CALIB_MANIFEST.exists():
            raise SystemExit(
                f'{PETIMAGES} not found and no {CALIB_MANIFEST} fallback -- '
                'the seeded validation/calibration split cannot be reconstructed '
                'from a partial dataset.')
        rels = [line.strip() for line in CALIB_MANIFEST.read_text(
            encoding='utf-8').splitlines()[1:] if line.strip()]
        paths = [CALIB_ORIGINALS / rel for rel in rels]
        if limit and limit > len(paths):
            raise SystemExit(
                f'val_originals({limit}) requested, but the artifact contains only '
                f'{len(paths)} frozen calibration images. Acquire the full PetImages '
                'dataset for a larger population.')
        return paths[:limit] if limit else paths

    from torchvision import datasets
    ds = datasets.ImageFolder(root=str(PETIMAGES))
    idx = torch.randperm(len(ds),
                         generator=torch.Generator().manual_seed(SEED)).tolist()
    val = idx[int(len(ds) * 0.8):]
    paths = [Path(ds.samples[j][0]) for j in val]
    return paths[:limit] if limit else paths


def load_original_nearest(path):
    """One ORIGINAL JPEG as the tensor the nearest model expects: 1x1x64x64."""
    with Image.open(path) as im:
        return _NEAREST_TF(im.convert('RGB')).unsqueeze(0)


def original_label(path):
    """`PetImages/Cat/10196.jpg` -> 'cat'."""
    return Path(path).parent.name.lower()


def load_fp32_nearest():
    model = SVG_DeepMicroStudent_Expanded().to('cpu')
    model.load_state_dict(torch.load(CKPT_NEAREST, map_location='cpu',
                                     weights_only=True))
    model.eval()
    return model


def _int8_nearest_shell():
    """The converted INT8 graph without calibration, ready for load_state_dict."""
    example_inputs = (torch.randn(1, CHANNELS, IMG_SIZE, IMG_SIZE),)
    return convert_fx(prepare_fx(load_fp32_nearest(), get_default_qconfig_mapping(BACKEND),
                                 example_inputs))


def load_int8_nearest(calib_n=CALIB_N, rebuild=False):
    """Frozen INT8 NEAREST model if shipped; otherwise the fbgemm PTQ recipe.

    Calibrating on the bilinear 64x64 exports would set the activation ranges
    from a different input distribution than the one the attack actually feeds.
    """
    global _REBUILD_WARNED
    if not rebuild and CKPT_NEAREST_INT8.exists():
        digest = hashlib.sha256(CKPT_NEAREST_INT8.read_bytes()).hexdigest()
        if CKPT_NEAREST_INT8_SHA256 is None or digest != CKPT_NEAREST_INT8_SHA256:
            raise SystemExit(f'{CKPT_NEAREST_INT8.name} has SHA-256 {digest}, which is not the '
                             f'pinned frozen instance ({CKPT_NEAREST_INT8_SHA256})')
        model = _int8_nearest_shell()
        model.load_state_dict(torch.load(CKPT_NEAREST_INT8, map_location='cpu', weights_only=False))
        return model
    if not rebuild and not _REBUILD_WARNED:
        print('[catsdogs] no frozen INT8 instance shipped: rebuilding by PTQ on this machine. '
              'Aggregate metrics are comparable, but per-image INT8/SVG decisions near ties may '
              'differ from the frozen records on a different CPU.', file=sys.stderr, flush=True)
        _REBUILD_WARNED = True
    model = load_fp32_nearest()
    example_inputs = (torch.randn(1, CHANNELS, IMG_SIZE, IMG_SIZE),)
    prepared = prepare_fx(model, get_default_qconfig_mapping(BACKEND), example_inputs)
    with torch.no_grad():
        for path in val_originals(calib_n):
            prepared(load_original_nearest(path))
    return convert_fx(prepared)


def evaluate_nearest(model, limit=0, progress=True):
    """Accuracy over the val originals, nearest-resized in torch."""
    paths = val_originals(limit)
    correct = 0
    for i, path in enumerate(paths):
        pred = CLASS_NAMES[int(logits(model, load_original_nearest(path)).argmax())]
        correct += (pred == original_label(path))
        if progress and (i + 1) % 250 == 0:
            print(f'\r  {i+1}/{len(paths)}  acc {correct/(i+1):.4f}', end='', flush=True)
    if progress:
        print()
    return correct, len(paths)


if __name__ == '__main__':
    import argparse

    ap = argparse.ArgumentParser(description='rebuild the INT8 model and check it')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--fp32', action='store_true', help='also score the FP32 model')
    ap.add_argument('--nearest', action='store_true',
                    help='score the NEAREST checkpoint on nearest-resized originals')
    args = ap.parse_args()

    if args.nearest:
        if args.fp32:
            c, n = evaluate_nearest(load_fp32_nearest(), args.limit)
            print(f'FP32-nearest  {c}/{n} = {c/n:.4f}')
        c, n = evaluate_nearest(load_int8_nearest(), args.limit)
        print(f'INT8-nearest  {c}/{n} = {c/n:.4f}')
    else:
        if args.fp32:
            c, n = evaluate(load_fp32(), args.limit)
            print(f'FP32  {c}/{n} = {c/n:.4f}')
        c, n = evaluate(load_int8(), args.limit)
        print(f'INT8  {c}/{n} = {c/n:.4f}')
