"""
face_model_kit.py
=================
Reusable loader for the face-verification model and its quantization scales.

Everything here previously existed only inside `face_verification_svg_generic.ipynb`
(cell 5) or as a module-level side effect of `audit_all_blocks_numpy.py`, which
runs its entire per-stage audit on import and prints a full report -- unusable
as a library. This module loads models and nothing else: import it and the only
cost is the checkpoint load.

Deliberately self-contained (the architecture is restated rather than imported)
so no consumer accidentally triggers the audit.

    from face_model_kit import load_int8, load_fp32, block_scales, IMG_W, IMG_H
"""
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.ao.quantization import get_default_qat_qconfig_mapping
from torch.ao.quantization.quantize_fx import prepare_qat_fx, convert_fx

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEMO_FACES_DIR = os.path.join(BASE_DIR, "demo_faces_100")
QAT_CKPT = os.path.join(BASE_DIR, "siamese_celeba_qat_best.pth")
FP32_CKPT = os.path.join(BASE_DIR, "siamese_celeba_arcface_aug_best.pth")
JSON_PATH = os.path.join(BASE_DIR, "eval_100_identities.json")

IMG_W, IMG_H = 176, 216          # CelebA aligned; the only place this is set
EMBED_DIM = 128

# The rectangular geometry every stage must hold. 27 is odd, so a fourth
# maxpool would trip emit_maxpool_2x2's even-dims assert -- three is the max.
EXPECTED_TRACE = [(176, 216), (88, 108), (44, 54), (22, 27)]


def channel_shuffle(x, groups):
    b, c, h, w = x.data.size()
    x = x.view(b, groups, c // groups, h, w)
    return torch.transpose(x, 1, 2).contiguous().view(b, -1, h, w)


class SVG_DepthwiseSeparableBlock_Residual(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=5, stride=1, use_residual=None):
        super().__init__()
        padding = kernel_size // 2
        self.groups_in = in_channels // 3
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride,
                                   padding, groups=in_channels, bias=False)
        self.bn1 = nn.BatchNorm2d(in_channels); self.act1 = nn.ReLU(inplace=True)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1,
                                   groups=self.groups_in, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels); self.act2 = nn.ReLU(inplace=True)
        can = (stride == 1 and in_channels == out_channels)
        self.use_res_connect = can if use_residual is None else use_residual

    def forward(self, x):
        r = x
        o = self.act1(self.bn1(self.depthwise(x)))
        o = self.act2(self.bn2(self.pointwise(o)))
        if self.use_res_connect:
            o = 0.5 * o + 0.5 * r
        return channel_shuffle(o, groups=o.size(1) // 3)


class SVG_DeepMicroStudent_Expanded(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.entry = nn.Sequential(
            nn.Conv2d(3, 24, 3, 1, 1, bias=False), nn.BatchNorm2d(24), nn.ReLU(inplace=True))
        self.features = nn.Sequential(
            SVG_DepthwiseSeparableBlock_Residual(24, 48), nn.MaxPool2d(2, 2),
            SVG_DepthwiseSeparableBlock_Residual(48, 48),
            SVG_DepthwiseSeparableBlock_Residual(48, 96), nn.MaxPool2d(2, 2),
            SVG_DepthwiseSeparableBlock_Residual(96, 96),
            SVG_DepthwiseSeparableBlock_Residual(96, 192), nn.MaxPool2d(2, 2),
            SVG_DepthwiseSeparableBlock_Residual(192, 384))
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(384, num_classes)

    def forward(self, x):
        return self.classifier(torch.flatten(self.pool(self.features(self.entry(x))), 1))


class Encoder(nn.Module):
    def __init__(self, embed_dim=EMBED_DIM):
        super().__init__()
        bb = SVG_DeepMicroStudent_Expanded(2)
        self.entry, self.features, self.pool = bb.entry, bb.features, bb.pool
        self.embedding = nn.Linear(384, embed_dim)

    def forward(self, x):
        x = self.pool(self.features(self.entry(x)))
        return F.normalize(self.embedding(torch.flatten(x, 1)), p=2, dim=1)


def dummy_input():
    return torch.randn(1, 3, IMG_H, IMG_W)


def load_int8(verbose=False, checkpoint=None):
    """QAT-prepared then converted encoder -- what the SVG is compiled from."""
    m = Encoder()
    m.train()
    prep = prepare_qat_fx(
        m,
        get_default_qat_qconfig_mapping("fbgemm").set_module_name("embedding", None),
        (dummy_input(),),
    )
    ck = torch.load(checkpoint or QAT_CKPT, map_location="cpu")
    state = ck.get("prepared_state_dict", ck) if isinstance(ck, dict) else ck
    prep.load_state_dict(state)
    if isinstance(ck, dict) and "backend" in ck:
        assert ck["backend"] == "fbgemm"
        assert tuple(ck["image_size"]) == (IMG_H, IMG_W)
    prep.eval()
    enc = convert_fx(prep)
    if verbose:
        print("INT8 encoder loaded.")
    return enc


def load_fp32(verbose=False, checkpoint=None):
    """FP32 encoder -- the classifier kernel reads `embedding.weight` from here."""
    enc = Encoder()
    enc.load_state_dict(torch.load(checkpoint or FP32_CKPT, map_location="cpu"))
    enc.eval()
    if verbose:
        print("FP32 encoder loaded.")
    return enc


def probe_all_block_scales_systematic(quantized_model, input_tensor):
    """Input quantization scale of each block, read via forward pre-hooks.

    FX tracing inlines the custom blocks, so a hook on the block itself never
    fires; hook the NEXT stage's first leaf and attribute its input scale to
    the current block.
    """
    scales, hooks = {}, []
    blocks = list(quantized_model.features.named_children())

    def pre_hook(name):
        def hook(_module, inp):
            if hasattr(inp[0], "q_scale"):
                scales[name] = float(inp[0].q_scale())
        return hook

    for i in range(len(blocks) - 1):
        cur_name, _ = blocks[i]
        _, nxt = blocks[i + 1]
        target = nxt.depthwise if hasattr(nxt, "depthwise") else nxt
        hooks.append(target.register_forward_pre_hook(pre_hook(f"blk_{cur_name}")))

    last_name, _ = blocks[-1]
    hooks.append(quantized_model.pool.register_forward_pre_hook(pre_hook(f"blk_{last_name}")))

    with torch.no_grad():
        quantized_model(input_tensor)
    for h in hooks:
        h.remove()
    return scales


def filter_residual_scales(quantized_model, all_scales):
    """Keep only blocks that actually carry a residual add."""
    out = {}
    for name, module in quantized_model.features.named_children():
        blk = f"blk_{name}"
        if hasattr(module, "depthwise") and hasattr(module, "pointwise"):
            if (module.depthwise.stride[0] == 1
                    and module.depthwise.in_channels == module.pointwise.out_channels
                    and blk in all_scales):
                out[blk] = all_scales[blk]
    return out


def block_scales(int8_enc):
    """Returns (residual_scales, raw_scales); `raw_scales['blk_8']` is in_scale."""
    raw = probe_all_block_scales_systematic(int8_enc, dummy_input())
    return filter_residual_scales(int8_enc, raw), raw


def assert_geometry(gen):
    """Fail loudly if the rectangular trace ever drifts from EXPECTED_TRACE."""
    got = (gen.spatial_w, gen.spatial_h)
    if got not in EXPECTED_TRACE:
        raise AssertionError(f"unexpected spatial geometry {got}; expected one of {EXPECTED_TRACE}")
    return got
