"""
chains.py
=========
One place that builds a model's INT8 reference, its compiled filter chain, and
its per-image reference prediction.

Every driver in this program (`gate_phase0.py`, the batch fidelity runner, the
N=100 cross-origin runner) must compile the SAME graph from the SAME checkpoint,
or "batch agrees with cross-origin" compares two different networks. Before this
file, the chain construction was copy-pasted in `run_cup_css_batch.py` and
`run_catsdogs_css_batch.py`; they agreed, but nothing enforced it.

    from chains import load
    c = load('cup')
    c.gen, c.head            -> pass straight to bare_page / batch_page
    c.images(limit=8)        -> [Path, ...] from that model's validation set
    c.reference(path)        -> {'pred': 'CUP', 'logits': [...], 'true': 'NOT_CUP'}
    c.decide(mean_brightness)-> the class the rendered decision tile encodes

Cup and cats/dogs are the same architecture at different input sizes and share
`ClassLogitsHead`; the difference is the checkpoint, the validation set, and the
class names. Face is not here yet -- it has a different head, a two-stage
protocol, and a resize stage, and it is added when its gate (G4) is reached.
"""
import csv
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np

# This copy lives one level deeper than the historical compiler.  Resolve the
# repository root so the external model/data packages keep their established
# locations while the artifact entry point remains runnable from any cwd.
BASE = Path(__file__).resolve().parents[1]
MODELS = BASE / 'models'
OBJ = MODELS / 'cup'
CATS = MODELS / 'catsdogs'


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.modules[name] = mod
    return mod


class Chain:
    """A compiled model: the graph, its reference, and its validation images."""

    def __init__(self, name, gen, head, int8_model, image_dir, class_names,
                 white_class, reference_fn, label_fn,
                 out_scale=None, out_zp=None, mode='logits',
                 prefix_defs='', prefix_chain_ids=(),
                 source_w=None, source_h=None, image_glob='img_*.png',
                 select_fn=None, fp32_reference_fn=None,
                 defs_for=None, src_for=None):
        self.name = name
        self.gen = gen
        self.head = head
        self.int8_model = int8_model
        # The top link of the chain. When set, a logit-mode fidelity run records
        # the FP32 decision too, so the run separates quantization cost
        # (FP32->INT8) from compilation cost (INT8->SVG). Face leaves this None:
        # its grid mode has no per-image decision, and the FP32 link is the AUC
        # gap measured in stage B, not a per-row logit.
        self._fp32_reference_fn = fp32_reference_fn
        self.image_dir = image_dir
        self.class_names = class_names
        self.white_class = white_class      # class index 1: the bright tile
        self._reference_fn = reference_fn
        self._label_fn = label_fn
        # The evaluator reads the two raw logit tiles and dequantizes them the
        # way the cats/dogs notebook did: logit = (pixel - out_zp) * out_scale.
        # `ClassLogitsHead` stores class 0 at (0,0) and class 1 at (cols,0),
        # each in [0,1] because `bias_svg` folds the quantized zero-point in.
        self.out_scale = out_scale
        self.out_zp = out_zp
        # 'logits' -> two class tiles; 'grid' -> the whole cols x rows pooled
        # grid, which is what the face protocol scores offline against 100
        # enrolled centroids.
        self.mode = mode
        # Filters that run BEFORE the backbone -- currently only face's
        # `resize-and-gray`. Emitted into the same defs block and prepended to
        # the chain, so input adaptation is part of what gets measured rather
        # than something the rasterizer does silently.
        self.prefix_defs = prefix_defs
        self.prefix_chain_ids = tuple(prefix_chain_ids)
        # The `<image>` box. Differs from the model input exactly when a resize
        # filter is in the chain.
        self.source_w = source_w or gen.input_w
        self.source_h = source_h or gen.input_h
        self.image_glob = image_glob
        self._select_fn = select_fn
        # Per-probe geometry override: cats/dogs-nearest is the one arm where the
        # source image size (and therefore the resize filter) differs per probe --
        # a real JPEG, not a pre-sized export. When set, callers must ask for the
        # resize prefix and source size PER IMAGE instead of using the static
        # `prefix_defs` / `source_w,h` above.
        self._defs_for = defs_for
        self._src_for = src_for

    @property
    def has_per_probe_geometry(self):
        return self._defs_for is not None or self._src_for is not None

    def prefix_defs_for(self, name):
        """Resize-filter prefix XML for one probe. Falls back to the static `prefix_defs`."""
        return self._defs_for(name) if self._defs_for else self.prefix_defs

    def source_size_for(self, name):
        """(w, h) of one probe's source image. Falls back to the static `source_w,h`."""
        return self._src_for(name) if self._src_for else (self.source_w, self.source_h)

    @property
    def chain_ids(self):
        return list(self.prefix_chain_ids) + list(self.gen.filter_chain_ids)

    @property
    def logit_tiles(self):
        """Pixel coordinates of the two class logit tiles in the rendered SVG."""
        cols = getattr(self.head, 'cols', None)
        if cols is None:
            raise AssertionError('head has no `cols`; call gen.generate(head) '
                                 'before asking for tile coordinates')
        return [(0, 0), (cols, 0)]

    def images(self, limit=0, stride=1):
        pngs = sorted(self.image_dir.glob(self.image_glob))
        if self._select_fn:
            pngs = self._select_fn(pngs)
        pngs = pngs[::stride]
        return pngs[:limit] if limit else pngs

    def reference(self, path):
        """The INT8 reference for one image file.

        'logits' mode returns the two class logits and the argmax; 'grid' mode
        returns the pooled activation vector, which is what the face protocol
        compares -- there is no per-image decision until a centroid is chosen.
        """
        out = self._reference_fn(Path(path))
        if self.mode == 'grid':
            return {'pooled': np.asarray(out, dtype=float).ravel(),
                    'true': self._label_fn(Path(path).name)}
        return {
            'logits': [float(v) for v in out],
            'pred': self.class_names[int(np.argmax(out))],
            'true': self._label_fn(Path(path).name),
        }

    @property
    def has_fp32(self):
        return self._fp32_reference_fn is not None

    def fp32_reference(self, path):
        """FP32 logits + argmax for one image, or None when no FP32 model is wired."""
        if self._fp32_reference_fn is None:
            return None
        out = self._fp32_reference_fn(Path(path))
        return {
            'logits': [float(v) for v in out],
            'pred': self.class_names[int(np.argmax(out))],
        }

    def decide(self, mean_brightness):
        """What the rendered decision tile says. White == class index 1."""
        return self.white_class if mean_brightness >= 128 else self.class_names[
            1 - self.class_names.index(self.white_class)]


def _generic_generator():
    """Import the cup-family compiler with its own directory as cwd.

    `svg_cnn_generator_generic` and its helpers resolve sibling paths
    relative to the process cwd, so they are imported from inside
    `models/cup/` and the cwd is restored afterwards.
    """
    cwd = Path.cwd()
    sys.path.insert(0, str(OBJ))
    os.chdir(OBJ)
    try:
        svg_gen = _load('svg_cnn_generator_generic', BASE / 'compiler/backends/cup_svg.py')
        cupker = _load('cup_score_kernel', BASE / 'compiler/backends/cup_score.py')
        cpk = _load('cup_probe_kit', BASE / 'compiler/backends/cup_probe.py')
        cps = _load('compare_pooled_single', './compare_pooled_single.py')
    finally:
        os.chdir(cwd)
    return svg_gen, cupker, cpk, cps


def _compile(svg_gen, cupker, cpk, int8_model, example_input):
    in_scale = cupker.probe_pool_scale(int8_model, example_input)
    w_svg, bias_svg = cupker.compute_classifier_logit_kernels(int8_model, in_scale)
    residual_scales = cpk.compute_residual_block_scales(int8_model, example_input)
    gen = svg_gen.GenericSVGCNNGenerator(
        int8_model, example_input, block_scales=residual_scales,
        split_after_depthwise_blocks={'blk_8'}, split_before_head=True)
    head = svg_gen.ClassLogitsHead(w_svg, bias_svg)
    gen.generate(head)
    return gen, head


def _load_cup():
    import torch
    import torchvision.transforms as T
    from PIL import Image

    svg_gen, cupker, cpk, cps = _generic_generator()
    cwd = Path.cwd()
    os.chdir(OBJ)
    try:
        int8_model, example_input = cps.build_int8_model()
        fp32_model = cps.build_fp32_model()
    finally:
        os.chdir(cwd)
    gen, head = _compile(svg_gen, cupker, cpk, int8_model, example_input)

    to_tensor = T.ToTensor()

    def reference_fn(path):
        x = to_tensor(Image.open(path).convert('L')).unsqueeze(0)
        with torch.no_grad():
            logits = int8_model(x)
        if hasattr(logits, 'dequantize'):
            logits = logits.dequantize()
        return logits[0].numpy()

    def fp32_reference_fn(path):
        x = to_tensor(Image.open(path).convert('L')).unsqueeze(0)
        with torch.no_grad():
            return fp32_model(x)[0].numpy()

    def label_fn(name):
        return 'CUP' if Path(name).stem.endswith('_cup') else 'NOT_CUP'

    return Chain('cup', gen, head, int8_model,
                 OBJ / 'val_svg_batch',
                 class_names=['NOT_CUP', 'CUP'], white_class='CUP',
                 reference_fn=reference_fn, label_fn=label_fn,
                 fp32_reference_fn=fp32_reference_fn,
                 out_scale=float(int8_model.classifier.scale),
                 out_zp=int(int8_model.classifier.zero_point))


def _load_catsdogs():
    """LEGACY bilinear-checkpoint chain (pre-resized 64x64 PNGs, no resize stage).

    Not the deployed model -- the attack serves real JPEGs and resizes them
    nearest-neighbour in the browser, so the correct checkpoint is
    `85%_18K_nearest.pth`. That path is `bench_xo.py:build_catsdogs_nearest`
    (`--model catsdogs_nearest`), used for both the paper's fidelity and attack
    numbers (`table1_final.md`). This loader is kept only so old bilinear runs
    stay reproducible; do not use it for new catsdogs numbers.
    """
    sys.path.insert(0, str(CATS))
    import catsdogs_model_kit as K

    svg_gen, cupker, cpk, _cps = _generic_generator()
    int8_model = K.load_int8()
    fp32_model = K.load_fp32()
    gen, head = _compile(svg_gen, cupker, cpk, int8_model, K.dummy_input())

    def reference_fn(path):
        return K.logits(int8_model, K.load_image(path.name))

    def fp32_reference_fn(path):
        return K.logits(fp32_model, K.load_image(path.name))

    return Chain('catsdogs', gen, head, int8_model, K.VAL_DIR,
                 class_names=list(K.CLASS_NAMES), white_class=K.CLASS_NAMES[1],
                 reference_fn=reference_fn, label_fn=K.true_label,
                 fp32_reference_fn=fp32_reference_fn,
                 out_scale=float(int8_model.classifier.scale),
                 out_zp=int(int8_model.classifier.zero_point))


def _load_catsdogs_nearest():
    """Deployed cats/dogs chain: NEAREST checkpoint, real JPEGs, real per-image resize.

    Every other chain feeds a pre-sized export, so one static `prefix_defs` /
    `source_w,h` covers every probe. Here the victim serves the original
    photograph -- source dimensions vary probe to probe, so the resize filter
    itself varies. `Chain.defs_for` / `source_size_for` carry that; this is the
    one place that builds this chain, so `run_xo`-style callers and
    `bench_xo.py` compile the identical graph instead of two copies drifting
    apart (which is exactly what happened before this fix).

    Kept separate from `_load_catsdogs` (bilinear) so a new E2E page can never
    silently inherit the wrong checkpoint.
    """
    import shutil

    sys.path.insert(0, str(CATS))
    import catsdogs_model_kit as K

    svg_gen, cupker, cpk, _cps = _generic_generator()
    build_resize_filter_xml = svg_gen.build_resize_filter_xml
    int8_model = K.load_int8_nearest()
    fp32_model = K.load_fp32_nearest()
    gen, head = _compile(svg_gen, cupker, cpk, int8_model, K.dummy_input())

    # The victim server rejects a name with a path separator (origins._SAFE_NAME),
    # so stage flat copies: PetImages/Cat/10196.jpg -> cat_10196.jpg. One shared
    # location regardless of caller cwd.
    origins_csv = BASE / 'experiments/_shared/samples/catsdogs_100_origins.csv'
    stage = BASE / 'experiments/_shared/catsdogs_originals'
    stage.mkdir(exist_ok=True)
    rows = list(csv.DictReader(open(origins_csv, encoding='utf-8')))
    meta = {}
    for r in rows:
        src = Path(r['original_path'])
        if not src.is_absolute():
            src = BASE / src
        flat = f'{src.parent.name.lower()}_{src.name}'
        if not (stage / flat).exists():
            shutil.copy2(src, stage / flat)
        meta[flat] = {'w': int(r['orig_w']), 'h': int(r['orig_h']), 'label': r['label']}

    resize_cache = {}

    def defs_for(name):
        w, h = meta[name]['w'], meta[name]['h']
        if (w, h) not in resize_cache:
            resize_cache[(w, h)] = build_resize_filter_xml(w, h, gen.input_w, gen.input_h)
        return resize_cache[(w, h)]

    def src_for(name):
        return meta[name]['w'], meta[name]['h']

    def reference_fn(path):
        return K.logits(int8_model, K.load_original_nearest(path))

    def fp32_reference_fn(path):
        return K.logits(fp32_model, K.load_original_nearest(path))

    def label_fn(name):
        return Path(name).stem.split('_', 1)[0]      # 'cat_10196' -> 'cat'

    return Chain('catsdogs_nearest', gen, head, int8_model, stage,
                 class_names=list(K.CLASS_NAMES), white_class=K.CLASS_NAMES[1],
                 reference_fn=reference_fn, label_fn=label_fn,
                 fp32_reference_fn=fp32_reference_fn,
                 out_scale=float(int8_model.classifier.scale),
                 out_zp=int(int8_model.classifier.zero_point),
                 prefix_chain_ids=('resize-and-gray',),
                 image_glob='*.jpg', defs_for=defs_for, src_for=src_for)


def _load_catsdogs_nearest_pre():
    """NEAREST checkpoint over a PRE-RESIZED population -- Table 3's same-origin arm.

    Same checkpoint and same INT8 recipe as `_load_catsdogs_nearest`, but the
    images are the 64x64 NEAREST exports written by
    `models/catsdogs/export_val_nearest.py`, so there is no resize stage in the
    page at all. That is what makes this chain usable from `fidelity/run_eval.py`:
    that driver emits ONE static defs block and ONE canvas size for the whole run,
    while `_load_catsdogs_nearest` carries per-probe geometry that only
    `analysis/bench_xo.py` honours. Pointing run_eval at the per-probe chain would
    draw a full-size JPEG into a 64x64 box with no resize filter -- a silent
    bilinear downscale.

    So: fidelity/Table 3 -> this chain; cross-origin attack/Table 4 ->
    `catsdogs_nearest`. The reference reads the exported PNG, not the original
    JPEG, so PyTorch and the browser consume byte-identical input (verified
    bit-exact by `export_val_nearest.py --verify`).
    """
    sys.path.insert(0, str(CATS))
    import catsdogs_model_kit as K

    # Sibling of the kit module itself: root of the research repo, models/catsdogs
    # in the standalone artifact repo. `export_val_nearest.py` writes it there too.
    stage = Path(K.__file__).resolve().parent / 'val_svg_batch_nearest'
    if not stage.exists():
        raise SystemExit(f'{stage} missing -- run export_val_nearest.py '
                         f'(models/catsdogs/) first; it needs the full PetImages '
                         f'dataset, which the artifact repo does not ship')

    svg_gen, cupker, cpk, _cps = _generic_generator()
    int8_model = K.load_int8_nearest()
    fp32_model = K.load_fp32_nearest()
    gen, head = _compile(svg_gen, cupker, cpk, int8_model, K.dummy_input())

    to_tensor = K.transforms.ToTensor()

    def load_png(name):
        with K.Image.open(stage / name) as im:
            if im.size != (K.IMG_SIZE, K.IMG_SIZE):
                raise AssertionError(f'{name} is {im.size}, expected '
                                     f'{K.IMG_SIZE}x{K.IMG_SIZE}')
            return to_tensor(im.convert('L')).unsqueeze(0)

    def reference_fn(path):
        return K.logits(int8_model, load_png(path.name))

    def fp32_reference_fn(path):
        return K.logits(fp32_model, load_png(path.name))

    return Chain('catsdogs_nearest_pre', gen, head, int8_model, stage,
                 class_names=list(K.CLASS_NAMES), white_class=K.CLASS_NAMES[1],
                 reference_fn=reference_fn, label_fn=K.true_label,
                 fp32_reference_fn=fp32_reference_fn,
                 out_scale=float(int8_model.classifier.scale),
                 out_zp=int(int8_model.classifier.zero_point))


def _ten_per_identity(paths):
    """Exactly 10 genuine probes per identity -- the clean 1000 x 100 protocol.

    `demo_faces_100` holds 1001 genuine files: identity 4740 has an 11th, which
    the recorded clean-100k protocol drops so the population is a round
    1000 probes x 100 centroids. Dropping it here keeps the evaluator's
    population identical to the one the reported AUC is defined on.
    """
    by_identity = {}
    for p in paths:
        ident = p.stem.split('_')[0]
        by_identity.setdefault(ident, []).append(p)
    out = []
    for ident in sorted(by_identity):
        out.extend(sorted(by_identity[ident])[:10])
    return out


def _load_face():
    """Face backbone + pooling, WITH the real resize filter in the chain.

    The existing evaluator did no resize at all: it drew a 178x218 PNG into an
    `<image width=176 height=216>` and let the rasterizer downscale, while the
    PyTorch side ran `transforms.Resize((216,176), NEAREST)`. Two different
    resamplers on the two sides of a fidelity comparison. Here the compiled
    `resize-and-gray` filter runs first in the chain -- the mechanism the paper
    describes -- and the PyTorch reference uses the matching NEAREST resize.

    Readback is the pooled grid, not a decision: the verification score is
    linear in the pooled activation (`w_eff = W.T @ centroid`), so one render
    per probe serves all 100 centroids and the 100,000 pairs are scored offline.
    """
    import torch  # noqa: F401  (imported for side effects in the face kit)
    import torchvision.transforms as T
    from PIL import Image

    FACE = MODELS / 'face'
    cwd = Path.cwd()
    sys.path.insert(0, str(FACE))
    os.chdir(FACE)
    try:
        K = _load('face_model_kit', './face_model_kit.py')
        fgen = _load('face_svg_generator', BASE / 'compiler/backends/face_svg.py')
        int8_enc = K.load_int8()
        residual_scales, _raw = K.block_scales(int8_enc)
        head = fgen.FeatureMapProbeHead(cell_size=1)
        gen = fgen.GenericSVGCNNGenerator(
            int8_enc, K.dummy_input(), block_scales=residual_scales,
            split_after_depthwise_blocks={'blk_8'})
        gen.generate(head)
    finally:
        os.chdir(cwd)

    if (gen.spatial_w, gen.spatial_h) != (22, 27):
        raise SystemExit(f'face geometry drifted: {(gen.spatial_w, gen.spatial_h)}, '
                         f'expected (22, 27)')

    src_w, src_h = 178, 218          # the demo_faces_100 native size
    resize_xml = fgen.build_resize_filter_xml(src_w, src_h,
                                              gen.input_w, gen.input_h)

    tf = T.Compose([
        T.Resize((K.IMG_H, K.IMG_W),
                 interpolation=T.InterpolationMode.NEAREST),
        T.ToTensor()])

    def reference_fn(path):
        x = tf(Image.open(path).convert('RGB')).unsqueeze(0)
        return fgen.capture_pooled_activation(int8_enc, x) * 255.0

    def label_fn(name):
        stem = Path(name).stem
        return 'genuine' if '_genuine_' in stem else (
            'ref' if stem.endswith('_ref') else 'impostor')

    chain = Chain('face', gen, head, int8_enc, Path(K.DEMO_FACES_DIR),
                  class_names=['impostor', 'genuine'], white_class='genuine',
                  reference_fn=reference_fn, label_fn=label_fn,
                  mode='grid',
                  prefix_defs=resize_xml,
                  prefix_chain_ids=('resize-and-gray',),
                  source_w=src_w, source_h=src_h,
                  image_glob='*_genuine_*.png', select_fn=_ten_per_identity)
    chain.cols, chain.rows = head.cols, head.rows
    return chain


_LOADERS = {
    'cup': _load_cup,
    'catsdogs': _load_catsdogs,              # explicit legacy bilinear arm
    'catsdogs_nearest': _load_catsdogs_nearest,
    'catsdogs_nearest_pre': _load_catsdogs_nearest_pre,   # same-origin fidelity, pre-resized
    'face': _load_face,
}


def load(model):
    if model not in _LOADERS:
        raise SystemExit(f'unknown model {model!r}; have {sorted(_LOADERS)}')
    return _LOADERS[model]()
