"""
compare_pooled_single.py
========================
Single-image parity check of the post-AvgPool activation: PyTorch INT8
(forward hook on model.pool) vs the SVG chain terminated at
FeatureMapProbeHead (identity pass-through of the 16x8 pooled grid).

Both sides are read in raw int8-code units (0-255) with the same packing
convention (pack p at grid (p%cols, p//cols), channels 3p,3p+1,3p+2 = RGB),
so the comparison is elementwise with no reordering.

Reports whether the observed pooled error alone can flip the decision, then
evaluates the folded classifier score on both vectors against the INT8
model's own argmax.

Usage:
    python -m http.server 8734        # from inside cup_svg_output/
    python compare_pooled_single.py [val_svg_batch/img_0000_notcup.png]
"""
import copy
import importlib.util
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image
from torch.ao.quantization.quantize_fx import prepare_fx, convert_fx
from torch.ao.quantization.qconfig_mapping import get_default_qconfig_mapping

FP32_PTH = Path('./cup_detector_fp32.pth')
INT8_PTH = Path('./cup_detector_int8.pth')
OUT_DIR = Path('./cup_svg_output')
REPORT_DIR = Path('./cup_probe_output')
IMG_SIZE = 96
SERVER_ROOT = 'http://localhost:8734/'
PAGE_NAME = 'compare_pooled_single.html'


def channel_shuffle(x, groups):
    B, C, H, W = x.size()
    cpg = C // groups
    x = x.view(B, groups, cpg, H, W).transpose(1, 2).contiguous()
    return x.view(B, -1, H, W)


class SVG_DepthwiseSeparableBlock_Residual(nn.Module):
    def __init__(self, in_ch, out_ch, ks=5, stride=1):
        super().__init__()
        self.groups_in = in_ch // 3
        self.depthwise = nn.Conv2d(in_ch, in_ch, ks, stride, ks // 2, groups=in_ch, bias=False)
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.act1 = nn.ReLU(inplace=True)
        self.pointwise = nn.Conv2d(in_ch, out_ch, 1, groups=self.groups_in, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act2 = nn.ReLU(inplace=True)
        self.use_res_connect = (stride == 1 and in_ch == out_ch)

    def forward(self, x):
        r = x
        out = self.act1(self.bn1(self.depthwise(x)))
        out = self.act2(self.bn2(self.pointwise(out)))
        if self.use_res_connect:
            out = 0.5 * out + 0.5 * r
        return channel_shuffle(out, out.size(1) // 3)


class SVG_DeepMicroStudent_Expanded(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.entry = nn.Sequential(
            nn.Conv2d(1, 24, 3, 1, 1, bias=False), nn.BatchNorm2d(24), nn.ReLU(inplace=True))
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


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.modules[name] = mod
    return mod


def bake_dpr1(xml):
    xml = re.sub(r'\$\{\s*(-?\d+(?:\.\d+)?)\s*/dpr\s*\}', lambda m: m.group(1), xml)

    def _ev(m):
        expr = m.group(1).replace("dpr", "1")
        try:
            return str(eval(expr, {"__builtins__": {}}, {}))
        except Exception:
            return m.group(0)
    return re.sub(r'\$\{([^}]*)\}', _ev, xml)


def build_int8_model():
    fp32_model = SVG_DeepMicroStudent_Expanded(num_classes=2)
    fp32_model.load_state_dict(torch.load(FP32_PTH, map_location='cpu'))
    fp32_model.eval()
    example_input = torch.zeros(1, 1, IMG_SIZE, IMG_SIZE)
    prepared = prepare_fx(copy.deepcopy(fp32_model).cpu().eval(),
                          get_default_qconfig_mapping('fbgemm'), (example_input,))
    with torch.no_grad():
        prepared(example_input)
    int8_model = convert_fx(prepared)
    int8_model.load_state_dict(torch.load(INT8_PTH, map_location='cpu'))
    int8_model.eval()
    return int8_model, example_input


def build_fp32_model():
    """The pre-quantization FP32 detector, the top link of the FP32->INT8->SVG chain.

    Same checkpoint `build_int8_model` quantizes from, loaded straight so a fidelity run can report
    the FP32 decision alongside INT8 (the quantization cost) and SVG (the compilation cost)."""
    fp32_model = SVG_DeepMicroStudent_Expanded(num_classes=2)
    fp32_model.load_state_dict(torch.load(FP32_PTH, map_location='cpu'))
    fp32_model.eval()
    return fp32_model


def build_page(gen, probe_head, img_rel_path):
    """One-image render of the compiled chain, exposing the whole pooled grid."""
    IN_W, IN_H = gen.input_w, gen.input_h
    cols, rows = probe_head.cols, probe_head.rows

    defs = ""
    for fid, bodyxml, fw, fh in gen._filters:
        if fw == 0 or fh == 0:
            fw, fh = gen.global_max_w, gen.global_max_h
        defs += (f'<filter id="{fid}" x="0" y="0" width="{fw}" height="{fh}" '
                 f'filterUnits="userSpaceOnUse" color-interpolation-filters="sRGB">'
                 f'{bake_dpr1(bodyxml)}</filter>')
    defs += bake_dpr1(probe_head.final_filter_xml(cols, rows))
    chain = " ".join(f"url(#{fid})" for fid in gen.filter_chain_ids) \
            + " url(#neural-logic-pipeline)"
    defs_js = defs.replace("\\", "\\\\").replace("`", "\\`")

    return f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="UTF-8"><title>Pooled grid readback</title>
<style>body {{ background:#111; color:#fff; font-family:monospace; padding:20px; }}</style></head>
<body>
<h2>Pooled grid ({cols}x{rows}) -- {img_rel_path}</h2>
<div id="log">Running...</div>
<script>
const IN_W = {IN_W}, IN_H = {IN_H}, COLS = {cols}, ROWS = {rows};
const DEFS = `{defs_js}`;
const CHAIN = "{chain}";

(async () => {{
    const log = document.getElementById('log');
    try {{
        const resp = await fetch("{img_rel_path}?t=" + Date.now());
        if (!resp.ok) throw new Error("image fetch failed: " + resp.status);
        const blob = await resp.blob();
        const b64 = await new Promise((res, rej) => {{
            const r = new FileReader(); r.onloadend = () => res(r.result);
            r.onerror = rej; r.readAsDataURL(blob);
        }});
        const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${{IN_W}}" height="${{IN_H}}">`
                  + `<defs>${{DEFS}}</defs>`
                  + `<image href="${{b64}}" width="${{IN_W}}" height="${{IN_H}}" `
                  + `style="image-rendering:pixelated" filter="${{CHAIN}}"/></svg>`;
        const url = URL.createObjectURL(new Blob([svg], {{type:"image/svg+xml;charset=utf-8"}}));
        const img = await new Promise((res, rej) => {{
            const i = new Image(); i.onload = () => res(i);
            i.onerror = () => rej("SVG render failed"); i.src = url;
        }});
        const c = document.createElement("canvas"); c.width = IN_W; c.height = IN_H;
        const ctx = c.getContext("2d", {{ willReadFrequently: true }});
        ctx.drawImage(img, 0, 0);
        URL.revokeObjectURL(url);
        const px = ctx.getImageData(0, 0, COLS, ROWS).data;
        const vals = [];
        for (let p = 0; p < COLS*ROWS; p++) {{
            const idx = (((p / COLS) | 0) * COLS + (p % COLS)) * 4;
            vals.push(px[idx], px[idx+1], px[idx+2]);
        }}
        window.__pooled = vals;
        log.textContent = "captured " + vals.length + " values";
    }} catch (e) {{
        window.__pooledError = String(e);
        log.textContent = "ERROR: " + e;
    }}
}})();
</script>
</body>
</html>
"""


def read_grid_headless(url, headless=True):
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=headless)
        # The filter XML is baked at dpr=1; a 1.5x display would otherwise
        # render the chain at a different device-pixel scale than it encodes.
        page = browser.new_page(device_scale_factor=1)
        page.goto(url)
        dpr = page.evaluate('window.devicePixelRatio')
        if dpr != 1:
            raise RuntimeError(f'devicePixelRatio is {dpr}, expected 1')
        page.wait_for_function('window.__pooled || window.__pooledError', timeout=120000)
        err = page.evaluate('window.__pooledError || null')
        if err:
            browser.close()
            raise RuntimeError(f'page failed: {err}')
        vals = page.evaluate('window.__pooled')
        browser.close()
    return np.asarray(vals, dtype=np.float64)


def main():
    img_rel = sys.argv[1] if len(sys.argv) > 1 else 'val_svg_batch/img_0000_notcup.png'
    img_disk = OUT_DIR / img_rel
    if not img_disk.exists():
        raise SystemExit(f'image not found: {img_disk}')

    try:
        urllib.request.urlopen(SERVER_ROOT, timeout=3).close()
    except (urllib.error.URLError, OSError):
        raise SystemExit(
            f'no server at {SERVER_ROOT}\n'
            f'start it first:  cd "{OUT_DIR.resolve()}" && python -m http.server 8734')

    int8_model, example_input = build_int8_model()
    svg_gen = _load('svg_cnn_generator_generic', Path('./svg_cnn_generator_generic.py'))
    cupker = _load('cup_score_kernel', Path('./cup_score_kernel.py'))
    cpk = _load('cup_probe_kit', Path('./cup_probe_kit.py'))

    x = T.ToTensor()(Image.open(img_disk).convert('L')).unsqueeze(0)

    pooled_pt = svg_gen.capture_pooled_activation(int8_model, x) * 255.0
    logits = int8_model(x)
    if hasattr(logits, 'dequantize'):
        logits = logits.dequantize()
    logits = logits[0].detach().numpy()
    pt_pred = int(logits.argmax())

    in_scale = cupker.probe_pool_scale(int8_model, example_input)
    kernel_pos, kernel_neg, bias_shift = cupker.compute_classifier_score_kernel(
        int8_model, in_scale, positive_index=1, negative_index=0)
    residual_block_scales = cpk.compute_residual_block_scales(int8_model, example_input)

    gen = svg_gen.GenericSVGCNNGenerator(
        int8_model, example_input,
        block_scales=residual_block_scales,
        split_after_depthwise_blocks={'blk_8'},
        split_before_head=True,
    )
    probe_head = svg_gen.FeatureMapProbeHead(cell_size=1)
    gen.generate(probe_head)

    if abs(gen.current_scale - in_scale) > 1e-6:
        raise SystemExit(
            f'unit mismatch: SVG canvas scale {gen.current_scale} != pool scale {in_scale}; '
            f'the two pooled vectors are not in the same units, comparison would be meaningless')

    (OUT_DIR / PAGE_NAME).write_text(build_page(gen, probe_head, img_rel), encoding='utf-8')
    pooled_svg = read_grid_headless(SERVER_ROOT + PAGE_NAME,
                                    headless=os.environ.get('HEADED') != '1')

    if pooled_svg.size != pooled_pt.size:
        raise SystemExit(f'size mismatch: svg {pooled_svg.size} vs pytorch {pooled_pt.size}')

    cols = probe_head.cols
    err = pooled_svg - pooled_pt
    a = np.abs(err)
    lines = [
        f'image                : {img_rel}',
        f'pool scale           : {in_scale}',
        f'values               : {err.size}  ({cols}x{probe_head.rows} packs x3)',
        '',
        '--- pooled grid: SVG vs PyTorch (raw int8 codes) ---',
        f'MAE                  : {a.mean():.4f}',
        f'max abs diff         : {a.max():.0f}',
        f'signed mean          : {err.mean():+.4f}   (≈0 => symmetric noise, not a directional bug)',
        f'% exact              : {100.0 * (a == 0).mean():.1f}%',
        f'% within +/-1        : {100.0 * (a <= 1).mean():.1f}%',
        f'% within +/-2        : {100.0 * (a <= 2).mean():.1f}%',
        f'PyTorch code range   : [{pooled_pt.min():.0f}, {pooled_pt.max():.0f}]',
        f'SVG code range       : [{pooled_svg.min():.0f}, {pooled_svg.max():.0f}]',
        '',
        'worst 10 values (pack, grid xy, channel, pytorch, svg, diff):',
    ]
    for i in np.argsort(-a)[:10]:
        pack, ch = int(i) // 3, 'RGB'[int(i) % 3]
        lines.append(f'  pack {pack:3d} ({pack % cols:2d},{pack // cols}) {ch}  '
                     f'pt={pooled_pt[i]:5.0f}  svg={pooled_svg[i]:5.0f}  diff={err[i]:+.0f}')

    diff_kernel = (kernel_pos - kernel_neg).reshape(-1)
    score_pt = float(diff_kernel @ (pooled_pt / 255.0) + bias_shift)
    score_svg = float(diff_kernel @ (pooled_svg / 255.0) + bias_shift)
    impact = float(np.abs(diff_kernel) @ (a / 255.0))

    lines += [
        '',
        '--- decision impact of the pooled error ---',
        f'|diff_kernel| . |pooled_error| : {impact:.6f}',
        f'|score| (PyTorch pooled)       : {abs(score_pt):.6f}',
        f'verdict                        : ' + (
            'pooled error ALONE can flip this decision'
            if impact >= abs(score_pt) else
            'pooled error too small to flip this decision -> blame the classifier stage'),
        '',
        '--- folded classifier score (score>0 => CUP) ---',
        f'int8 logits            : notcup={logits[0]:+.5f}  cup={logits[1]:+.5f}  '
        f'argmax={"CUP" if pt_pred == 1 else "NOT_CUP"}',
        f'score on PyTorch pooled: {score_pt:+.6f}  -> {"CUP" if score_pt > 0 else "NOT_CUP"}',
        f'score on SVG pooled    : {score_svg:+.6f}  -> {"CUP" if score_svg > 0 else "NOT_CUP"}',
        f'folding parity         : ' + (
            'OK (folded kernel reproduces int8 argmax)'
            if (score_pt > 0) == (pt_pred == 1) else
            'BROKEN (folded kernel disagrees with int8 argmax on this image)'),
        f'SVG pooled -> decision : ' + (
            'matches PyTorch' if (score_svg > 0) == (pt_pred == 1) else 'DIFFERS from PyTorch'),
    ]

    report = '\n'.join(lines)
    print(report)
    REPORT_DIR.mkdir(exist_ok=True)
    out = REPORT_DIR / f'pooled_single_compare_{Path(img_rel).stem}.txt'
    out.write_text(report, encoding='utf-8')
    print(f'\nwrote {out}')


if __name__ == '__main__':
    main()
