"""
cup_probe_kit.py
================
Stage-by-stage SVG-vs-PyTorch validation harness for the cup detector,
mirroring the bisection methodology used for the face detector (resize ->
entry norm -> entry conv -> pre-first-maxpool -> first maxpool -> last
feature map -> final activation), adapted for this model:

  - grayscale (C_in=1) entry, not RGB (C_in=3). Every probe here calls
    GenericSVGCNNGenerator.emit_entry(..., input_is_prepared=False) so the
    luma collapse + input-scale normalization live INSIDE the same filter
    as whatever comes after it, instead of a separate CSS
    `#entry-norm-only` filter the way the face probes do it (that path's
    input_is_prepared=True only supports C_in=3).
  - NO resize stage anywhere. The everyday-object images are already
    96x96 = the model's input size (see render_cup_minimal.py's own
    assertion), so there is nothing to resize and no
    `build_resize_filter_xml` / feImage+feDisplacementMap machinery.
  - Every probe is a plain local .html, screenshotted BY HAND in real
    Chrome (DevTools -> Elements -> right-click #stage-output -> "Capture
    node screenshot"). No Playwright/Selenium anywhere in this file: real
    Chrome and headless Chromium have been shown to render these filters
    differently when a filtered element's declared region is bigger than
    its overflow:hidden crop (svg_cnn_generator_generic.py:1871-1877),
    which is exactly the situation at the first-maxpool stage below.

The probe helpers drive the generic compiler's emission API directly
(emit_entry / emit_block / emit_maxpool_2x2 / _pack_final_grid /
_close_filter / capture_*).
"""

import base64
import io
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from svg_cnn_generator_generic import (      # noqa: E402
    _resolve_leaf_module,
    choose_grid,
    capture_entry_norm_activation,
    capture_entry_conv_activation,
    capture_first_maxpool_activation,
    capture_pooled_activation,
    pack_activation_tiles_rgb,
)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover -- histogram becomes a no-op
    plt = None


# ─────────────────────────────────────────────────────────────────────────
# Partial-compile entry points -- each takes a fresh
# GenericSVGCNNGenerator(int8_model, example_input) and leaves gen._filters
# holding exactly the filter(s) needed for that cut point.
# ─────────────────────────────────────────────────────────────────────────

def _entry_module(gen):
    entry_module = gen.qmodel.entry
    if not hasattr(entry_module, "weight"):
        entry_module = next(iter(entry_module.children()))
    return entry_module


def compute_residual_block_scales(quantized_model, example_input):
    """
    The real per-residual-add quantization scale for every block in
    `quantized_model.features` that has a residual connection (stride==1,
    in_channels==out_channels) -- pass this as
    `GenericSVGCNNGenerator(..., block_scales=compute_residual_block_scales(...))`.

    WITHOUT this, GenericSVGCNNGenerator.emit_block's residual path
    (svg_cnn_generator_generic.py:1028) silently falls back to
    `float(self.current_scale)` -- the block's own post-pointwise output
    scale, BEFORE averaging with the residual -- instead of the real
    quantized add's output scale (residual-add is a functional `0.5*out +
    0.5*r` inside the block's forward, so FX quantization gives it its own
    distinct observer/scale that isn't retrievable from any nn.Module
    directly). Measured on the cup model: this fallback is off by ~16% at
    blk_2, and since emit_block always feeds the NEXT block's in_scale from
    this same (possibly wrong) value, the error compounds through every
    later layer -- exactly the MAE cliff between "first maxpool" (still
    correct, no residual block reached yet) and "whole backbone" (blk_2's
    residual reached, everything downstream now wrong).

    Ported verbatim from the face detector's
    `probe_all_block_scales_systematic` + `filter_residual_scales`
    (e.g. generate_maxpool_probe_only.py:99-134), which every face-
    verification driver calls before constructing its generator -- this
    step was simply missing from the cup notebook's Section 8.4 and this
    kit's own stage 4/5 probes.

    The trick: block i's true post-residual (post-shuffle) output equals
    whatever the NEXT leaf module in `features` actually receives as its
    real quantized input (same "hook the next leaf's pre-hook" trick as
    capture_prepool_block_activation), so hook every block's/pool's own
    depthwise-or-self pre-hook one position ahead, then keep only the keys
    that belong to an actual residual block.
    """
    scales = {}
    hooks = []
    blocks = list(quantized_model.features.named_children())

    def make_hook(name):
        def hook(_module, args):
            if hasattr(args[0], "q_scale"):
                scales[name] = float(args[0].q_scale())
        return hook

    for i in range(len(blocks) - 1):
        cur_name, _ = blocks[i]
        _, nxt_module = blocks[i + 1]
        target = nxt_module.depthwise if hasattr(nxt_module, "depthwise") else nxt_module
        hooks.append(target.register_forward_pre_hook(make_hook(f"blk_{cur_name}")))

    last_name, _ = blocks[-1]
    hooks.append(quantized_model.pool.register_forward_pre_hook(make_hook(f"blk_{last_name}")))

    with torch.no_grad():
        quantized_model(example_input)
    for h in hooks:
        h.remove()

    residual_scales = {}
    for name, module in blocks:
        blk_name = f"blk_{name}"
        if hasattr(module, "depthwise") and hasattr(module, "pointwise"):
            if (module.depthwise.stride[0] == 1
                    and module.depthwise.in_channels == module.pointwise.out_channels):
                if blk_name in scales:
                    residual_scales[blk_name] = scales[blk_name]
    return residual_scales


def compile_entry_conv(gen):
    """
    Stage 1: entry norm (luma collapse + input-scale normalization) fused
    into the same filter as the entry convolution (entry.0, 3x3, 1->24).
    Mirrors GenericSVGCNNGenerator.generate_through_entry_conv()
    (svg_cnn_generator_generic.py:1092-1103) but calls emit_entry with
    input_is_prepared=False, since that method's input_is_prepared=True
    path only supports C_in=3 (RGB-trained models like face verification).
    """
    gen.emit_entry(_entry_module(gen), input_is_prepared=False)
    gen._pack_final_grid("entry_conv_terminal")
    gen._close_filter()
    return gen


def compile_prepool_block(gen):
    """
    Stage 2: entry conv + the full features['0'] block (depthwise 5x5 ->
    BN/ReLU -> grouped pointwise 1x1, 24->48 -> BN/ReLU -> channel_shuffle),
    stopped BEFORE the first MaxPool2d. features['0'] has no residual
    connection (in_ch=24 != out_ch=48), so emit_block takes the plain
    depthwise+pointwise path (svg_cnn_generator_generic.py:1032-1036), not
    the residual/shuffle-add path.
    """
    gen.emit_entry(_entry_module(gen), input_is_prepared=False)
    block0 = dict(gen.qmodel.features.named_children())["0"]
    gen.emit_block(block0, "blk_0")
    gen._pack_final_grid("prepool_block_terminal")
    gen._close_filter()
    return gen


def compile_first_maxpool(gen):
    """
    Stage 3: entry conv + features['0'] + the first MaxPool2d. Mirrors
    generate_through_first_maxpool() (svg_cnn_generator_generic.py:
    1069-1090) with the grayscale entry path.

    NOTE: emit_maxpool_2x2(terminal=True) packs+closes the filter WITHOUT
    calling _update_filter_dims() again, so gen._filters[-1]'s declared
    width/height stays at the PRE-pool (bigger) tile-grid size even though
    gen.spatial_w/h and gen.current_results are already the smaller
    post-pool values. This is a known, intentional asymmetry (matches
    face_first_maxpool_probe.html's #stage-output vs #stage-filtered
    split) -- not a bug. Always read the true output size via
    expected_output_size(gen), never gen._filters[-1]'s own w/h.
    """
    gen.emit_entry(_entry_module(gen), input_is_prepared=False)
    found_pool = False
    for name, module in gen.qmodel.features.named_children():
        if "MaxPool" in type(module).__name__:
            gen.emit_maxpool_2x2(f"pool_{name}", terminal=True)
            found_pool = True
            break
        if hasattr(module, "depthwise") and hasattr(module, "pointwise"):
            gen.emit_block(module, f"blk_{name}")
    if not found_pool:
        raise AssertionError("model.features contains no MaxPool2d")
    return gen


def compile_last_featuremap(gen):
    """
    Stage 4: whole backbone through features['8'] (the last block's
    pointwise output), NO AdaptiveAvgPool2d. Same walk as
    GenericSVGCNNGenerator.generate() (svg_cnn_generator_generic.py:
    1040-1067) minus the head, using the grayscale entry path. Every
    non-terminal MaxPool2d still calls flush_filter internally, so this
    produces multiple filters (4 for the cup architecture: entry+blk0+
    pool_1, blk_2+blk_3+pool_4, blk_5+blk_6+pool_7, blk_8), not one --
    render_cup_probe_html nests all of them regardless of count.
    """
    gen.emit_entry(_entry_module(gen), input_is_prepared=False)
    for name, module in gen.qmodel.features.named_children():
        if "MaxPool" in type(module).__name__:
            gen.emit_maxpool_2x2(f"pool_{name}")  # terminal=False -> flush_filter
        elif hasattr(module, "depthwise") and hasattr(module, "pointwise"):
            gen.emit_block(module, f"blk_{name}")
    gen._pack_final_grid("last_featuremap_terminal")
    gen._close_filter()
    return gen


def compile_through_feature(gen, stop_name, stop_after_depthwise=False,
                            stop_before_residual=False):
    """
    Compile a packed diagnostic checkpoint at one exact backbone boundary.

    `stop_name` is a key from qmodel.features (for cup: "0".."8", including
    MaxPool keys "1", "4", "7").  With `stop_after_depthwise=True`, stop
    inside that block immediately after its fused depthwise op.  This fills
    the old Stage-3-to-Stage-4 blind spot with directly comparable probes.
    """
    modules = dict(gen.qmodel.features.named_children())
    if str(stop_name) not in modules:
        raise KeyError(f"features has no child {stop_name!r}; keys={list(modules)}")
    if (stop_after_depthwise or stop_before_residual) and not hasattr(
            modules[str(stop_name)], "depthwise"):
        raise AssertionError("intra-block checkpoint requires a convolution block")
    if stop_after_depthwise and stop_before_residual:
        raise AssertionError("choose only one intra-block checkpoint")

    gen.emit_entry(_entry_module(gen), input_is_prepared=False)
    for name, module in gen.qmodel.features.named_children():
        if "MaxPool" in type(module).__name__:
            if name == str(stop_name):
                gen.emit_maxpool_2x2(f"pool_{name}", terminal=True)
                return gen
            gen.emit_maxpool_2x2(f"pool_{name}")
        elif hasattr(module, "depthwise") and hasattr(module, "pointwise"):
            if name == str(stop_name) and stop_after_depthwise:
                gen.emit_depthwise(module.depthwise, f"blk_{name}")
                gen._pack_final_grid(f"blk_{name}_dw_terminal")
                gen._close_filter()
                return gen
            if name == str(stop_name) and stop_before_residual:
                stride = module.depthwise.stride[0]
                has_residual = (
                    stride == 1
                    and module.depthwise.in_channels == module.pointwise.out_channels
                )
                if not has_residual:
                    raise AssertionError("stop_before_residual requires a residual block")
                gen.emit_depthwise(module.depthwise, f"blk_{name}")
                gen.emit_pointwise_grayscale(module.pointwise, f"blk_{name}")
                gen._pack_final_grid(f"blk_{name}_pre_residual_terminal")
                gen._close_filter()
                return gen
            gen.emit_block(module, f"blk_{name}")
            if name == str(stop_name):
                gen._pack_final_grid(f"blk_{name}_terminal")
                gen._close_filter()
                return gen
    raise AssertionError(f"failed to reach features[{stop_name!r}]")


def capture_feature_activation(quantized_model, image_tensor, stop_name,
                               stop_after_depthwise=False,
                               stop_before_residual=False):
    """
    Capture PyTorch raw quantized codes at the boundary compiled by
    `compile_through_feature`.

    Functional residual-add/channel-shuffle nodes cannot be hooked, so a
    pre-hook on the next real leaf captures their exact output.  For an
    intra-block depthwise checkpoint, a pre-hook on that block's pointwise
    op captures the fused depthwise+BN+ReLU output.
    """
    children = list(quantized_model.features.named_children())
    names = [name for name, _ in children]
    stop_name = str(stop_name)
    if stop_name not in names:
        raise KeyError(f"features has no child {stop_name!r}; keys={names}")
    idx = names.index(stop_name)
    module = children[idx][1]

    capture_output = False
    if stop_after_depthwise:
        if not hasattr(module, "pointwise"):
            raise AssertionError("stop_after_depthwise requires a convolution block")
        hook_module = module.pointwise
    elif stop_before_residual:
        if not hasattr(module, "pointwise"):
            raise AssertionError("stop_before_residual requires a convolution block")
        hook_module = module.pointwise
        capture_output = True
    elif idx + 1 < len(children):
        nxt = children[idx + 1][1]
        # Capture the value at the boundary *before* the next feature starts.
        # For a separable block that means the input to its depthwise op.
        # `_resolve_leaf_module()` intentionally resolves wrappers to their
        # pointwise child for output-shape tracing; using it here would capture
        # the next block's depthwise output and label it as this block's output.
        hook_module = nxt.depthwise if hasattr(nxt, "depthwise") else _resolve_leaf_module(nxt)
    else:
        hook_module = quantized_model.pool

    captured = {}

    def pre_hook(_module, args):
        captured["input"] = args[0]

    def out_hook(_module, _args, out):
        captured["input"] = out

    h = (hook_module.register_forward_hook(out_hook) if capture_output
         else hook_module.register_forward_pre_hook(pre_hook))
    with torch.no_grad():
        quantized_model(image_tensor)
    h.remove()

    t = captured["input"]
    if not getattr(t, "is_quantized", False):
        raise AssertionError(f"features[{stop_name}] checkpoint is not quantized")
    values = t.int_repr().numpy()[0].astype(np.uint8)
    return np.transpose(values, (1, 2, 0))


def expected_output_size(gen):
    """
    (width, height) of the TRUE tile-grid output for gen's current state --
    read this AFTER calling a compile_* function and screenshot
    #stage-output at exactly this size (Chrome at 100% zoom / DPR 1). Never
    read size off gen._filters[-1]'s own declared w/h -- see
    compile_first_maxpool's docstring for why that can be stale.
    """
    packs = len(gen.current_results)
    cols, rows = choose_grid(packs)
    return cols * gen.spatial_w, rows * gen.spatial_h


# ─────────────────────────────────────────────────────────────────────────
# Renderers -- no resize, no separate entry-norm CSS filter, real Chrome
# only (never Playwright).
# ─────────────────────────────────────────────────────────────────────────

def _embed_grayscale_png(image_src):
    img = Image.open(image_src)
    buf = io.BytesIO()
    img.convert("L").save(buf, format="PNG")
    data_uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    return img.size, data_uri


def render_entry_norm_probe_html(gen, image_src, title="Cup Entry Norm Probe (stage 0)"):
    """
    Stage 0: luma collapse + input-scale normalization only, no
    convolution. Hand-written rather than gen._filters-based because
    _pack_final_grid assumes a >=3-channel RGB-packable result; a single
    grayscale channel is just the raw normalized pixel itself. Formulas
    are copied verbatim from GenericSVGCNNGenerator._emit_entry_norms's
    C_in==1 branch (svg_cnn_generator_generic.py:636-673), including the
    intercept=0.5/255 floor-to-round fix.
    """
    (IN_W, IN_H), src_attr = _embed_grayscale_png(image_src)
    if (IN_W, IN_H) != (gen.input_w, gen.input_h):
        raise AssertionError(
            f"image is {IN_W}x{IN_H} but model input is {gen.input_w}x{gen.input_h}; "
            "this probe assumes no resize (image already at input size)"
        )
    in_scale = gen._input_scale
    slope = 1.0 / (255.0 * in_scale)
    intercept = 0.5 / 255.0

    entry_xml = f"""
        <filter id="entry-norm-gray" x="0" y="0"
                width="${{{IN_W}/dpr}}" height="${{{IN_H}/dpr}}"
                filterUnits="userSpaceOnUse" color-interpolation-filters="sRGB">
            <feColorMatrix in="SourceGraphic" type="matrix"
                values="0.299 0.587 0.114 0 0  0.299 0.587 0.114 0 0  0.299 0.587 0.114 0 0  0 0 0 1 0"
                result="entry_ch0"/>
            <feComponentTransfer in="entry_ch0" result="entry_norm0">
                <feFuncR type="linear" slope="{slope:.9f}" intercept="{intercept:.9f}"/>
                <feFuncG type="linear" slope="{slope:.9f}" intercept="{intercept:.9f}"/>
                <feFuncB type="linear" slope="{slope:.9f}" intercept="{intercept:.9f}"/>
            </feComponentTransfer>
        </filter>
"""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>{title}</title>
<style>
  html, body {{ margin: 0; padding: 0; background: #000; }}
  #svg-defs-container {{ position: absolute; width: 0; height: 0; }}
  #stage-output {{ width: calc({IN_W}px / var(--dpr));
                   height: calc({IN_H}px / var(--dpr));
                   overflow: hidden; }}
  #wrapper-entry {{ width: 100%; height: 100%; filter: url(#entry-norm-gray); }}
  .target-img {{ width: {IN_W}px; height: {IN_H}px;
                 image-rendering: pixelated; display: block; }}
</style>
</head>
<body>
<div id="svg-defs-container"></div>
<div id="stage-output">
  <div id="wrapper-entry">
    <img class="target-img" id="raw-image" src="{src_attr}" />
  </div>
</div>
<script>
const dpr = window.devicePixelRatio || 1;
document.documentElement.style.setProperty('--dpr', dpr);
document.getElementById('svg-defs-container').innerHTML = `
<svg width="0" height="0" xmlns="http://www.w3.org/2000/svg"><defs>
{entry_xml}
</defs></svg>`;
</script>
</body>
</html>
"""


def render_cup_probe_html(gen, image_src, title="Cup Probe", result_size=None):
    """
    No-resize staged probe renderer for stages 1-4 (anything compiled via a
    compile_* function above). Feeds the raw <img> (already at gen.input_w
    x gen.input_h) straight into gen's compiled filter chain(s) and exposes
    the exact packed-tile-grid output at #stage-output for screenshotting.

    #stage-output (the crop) and the filter(s) (on nested #wrapper-<fid>
    divs) are always kept on SEPARATE elements: overflow:hidden + filter:
    on the same undersized element renders as a quarter-cut, mostly-black
    mess in real Chrome (svg_cnn_generator_generic.py:1871-1877), and a
    terminal maxpool's enclosing filter can legitimately declare a LARGER
    region than the true post-pool output (see compile_first_maxpool's
    docstring). Works for both single-filter stages (1, 2, 3) and the
    multi-filter stage 4, via gen.filter_chain_ids' natural ordering.

    `result_size`: override (width, height) instead of deriving it from
    expected_output_size(gen). Needed for FeatureMapProbeHead (stage 5),
    whose emit_pooled_grid cosmetic cell_size blow-up isn't the
    "cols/rows * gen.spatial_w/h" tile-grid shape expected_output_size
    assumes -- use head.output_size() there instead.
    """
    if not gen._filters:
        raise AssertionError("call a compile_* function on gen before rendering")

    (IN_W, IN_H), src_attr = _embed_grayscale_png(image_src)
    if (IN_W, IN_H) != (gen.input_w, gen.input_h):
        raise AssertionError(
            f"image is {IN_W}x{IN_H} but model input is {gen.input_w}x{gen.input_h}; "
            "this probe assumes no resize (image already at input size)"
        )

    result_w, result_h = result_size if result_size is not None else expected_output_size(gen)

    filters_xml = ""
    for fid, body, fw, fh in gen._filters:
        if fw == 0 or fh == 0:
            fw, fh = gen.global_max_w, gen.global_max_h
        filters_xml += (
            f'        <filter id="{fid}" x="0" y="0" '
            f'width="${{{fw}/dpr}}" height="${{{fh}/dpr}}" '
            f'filterUnits="userSpaceOnUse" color-interpolation-filters="sRGB">\n'
            f'                {body}\n        </filter>\n'
        )

    # Match macos.py's proven rasterization topology: filters 1-3 share the
    # innermost GPU layer, 4-5 the next layer, and terminal storage stages
    # each get their own outer layer.
    # Every layer has one fixed backing-store size; changing wrapper sizes
    # between filters changes what Chrome exposes as SourceGraphic.
    filter_groups = [
        gen._filters[0:3],
        gen._filters[3:5],
        gen._filters[5:6],
        gen._filters[6:],
    ]
    filter_groups = [group for group in filter_groups if group]
    base_w = max([result_w] + [
        (fw or gen.global_max_w) for _, _, fw, _ in gen._filters
    ])
    base_h = max([result_h] + [
        (fh or gen.global_max_h) for _, _, _, fh in gen._filters
    ])

    nested_css = ""
    nested_open = ""
    nested_close = ""
    activation_steps = []
    group_count = len(filter_groups)
    for group_idx, group in enumerate(filter_groups):
        real_idx = group_count - 1 - group_idx
        div_id = f"wrapper-group-{real_idx}"
        cls = f"is-active-group-{real_idx}"
        urls = " ".join(f"url(#{fid})" for fid, _, _, _ in group)
        nested_css += (
            f"        .{cls} {{ -webkit-filter: {urls}; filter: {urls}; }}\n"
        )
        indent = " " * (8 + real_idx * 4)
        nested_open = f'{indent}<div id="{div_id}" class="pipeline-layer">\n' + nested_open
        nested_close = nested_close + f'{indent}</div>\n'
        activation_steps.append((div_id, cls))

    inner_indent = " " * (12 + group_count * 4)
    steps_js = ",\n".join(
        f"    {{ id: '{div_id}', cls: '{cls}' }}"
        for div_id, cls in activation_steps
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>{title}</title>
<style>
  html, body {{ margin: 0; padding: 0; background: #000; }}
  #svg-defs-container {{ position: absolute; width: 0; height: 0; }}
  #stage-output {{ width: calc({result_w}px / var(--dpr));
                   height: calc({result_h}px / var(--dpr));
                   overflow: hidden; }}
  #pipeline-status {{
      position: fixed; right: 6px; top: 6px; z-index: 10;
      padding: 3px 6px; color: #fff; background: #900;
      font: 12px monospace;
  }}
  html[data-pipeline-ready="true"] #pipeline-status {{ background: #070; }}
  #pipeline-base {{ width: calc({base_w}px / var(--dpr));
                    height: calc({base_h}px / var(--dpr));
                    overflow: visible; }}
  .pipeline-layer {{
      width: 100%; height: 100%;
      isolation: isolate; transform: translateZ(0);
      contain: layout paint; pointer-events: none;
  }}
{nested_css}  .target-img {{ width: {IN_W}px; height: {IN_H}px;
                 image-rendering: pixelated; display: block; }}
</style>
</head>
<body>
<div id="svg-defs-container"></div>
<div id="pipeline-status">COMPILING</div>
<div id="stage-output">
  <div id="pipeline-base">
{nested_open}{inner_indent}<img class="target-img" id="raw-image" src="{src_attr}" />
{nested_close}  </div>
</div>
<script>
const dpr = window.devicePixelRatio || 1;
document.documentElement.style.setProperty('--dpr', dpr);
document.getElementById('svg-defs-container').innerHTML = `
<svg width="0" height="0" xmlns="http://www.w3.org/2000/svg"><defs>
{filters_xml}
</defs></svg>`;

// macos.py activates the inner group first and gives Chrome a paint between
// GPU layers.  Do the same here so each outer group's SourceGraphic is the
// already-rasterized output of the preceding group.
(async () => {{
  const steps = [
{steps_js}
  ];
  const layerDelay = 1500;
  await new Promise(resolve => requestAnimationFrame(
      () => requestAnimationFrame(resolve)));
  for (let i = 0; i < steps.length; i++) {{
    const step = steps[i];
    document.getElementById(step.id).classList.add(step.cls);
    document.getElementById("pipeline-status").textContent =
        `COMPILING ${{i + 1}}/${{steps.length}}`;
    await new Promise(resolve => setTimeout(resolve, layerDelay));
    await new Promise(resolve => requestAnimationFrame(resolve));
  }}
  await new Promise(resolve => setTimeout(resolve, 2500));
  await new Promise(resolve => requestAnimationFrame(
      () => requestAnimationFrame(resolve)));
  document.documentElement.dataset.pipelineReady = "true";
  document.getElementById("pipeline-status").textContent = "READY";
}})();
</script>
</body>
</html>
"""


# ─────────────────────────────────────────────────────────────────────────
# Ground-truth capture -- reuses the existing generic capture_* helpers
# where they already work unmodified (they make no C_in/C_out assumption);
# adds two new hooks for cut points the existing helpers don't reach.
# ─────────────────────────────────────────────────────────────────────────

def capture_prepool_block_activation(quantized_model, image_tensor):
    """
    Ground truth for stage 2: the quantized input to the first MaxPool2d --
    exactly the output of the full features['0'] block (depthwise -> BN/
    ReLU -> grouped pointwise -> BN/ReLU -> channel_shuffle). There is no
    leaf module whose own forward output equals this value: FX graph-mode
    quantization inlines the block wrapper's forward into individual leaf
    ops (residual-add and channel_shuffle become functional graph nodes,
    not modules), so a hook on the wrapper itself never fires (see
    _resolve_leaf_module's docstring, svg_cnn_generator_generic.py:38-52).
    The first MaxPool2d is the next real leaf downstream and receives these
    values completely unchanged (quantized MaxPool2d preserves scale/
    zero-point), so a forward PRE-hook there captures them exactly.
    """
    first_pool = next(
        (m for m in quantized_model.features.children()
         if "MaxPool" in type(m).__name__),
        None,
    )
    if first_pool is None:
        raise AssertionError("model.features contains no MaxPool2d")

    captured = {}

    def pre_hook(_module, args):
        captured["input"] = args[0]

    h = first_pool.register_forward_pre_hook(pre_hook)
    with torch.no_grad():
        quantized_model(image_tensor)
    h.remove()

    t = captured["input"]
    if not getattr(t, "is_quantized", False):
        raise AssertionError("pre-pool block output is not quantized")
    values = t.int_repr().numpy()[0].astype(np.uint8)
    return np.transpose(values, (1, 2, 0))  # H, W, C


def capture_last_featuremap_activation(quantized_model, image_tensor):
    """
    Ground truth for stage 4: the quantized input to AdaptiveAvgPool2d --
    exactly the output of features['8'] (the last block), 384 channels at
    12x12, with NO average pooling applied. Same pre-hook trick as
    capture_prepool_block_activation, on quantized_model.pool instead of
    the first MaxPool2d.
    """
    captured = {}

    def pre_hook(_module, args):
        captured["input"] = args[0]

    h = quantized_model.pool.register_forward_pre_hook(pre_hook)
    with torch.no_grad():
        quantized_model(image_tensor)
    h.remove()

    t = captured["input"]
    if not getattr(t, "is_quantized", False):
        raise AssertionError("pre-avgpool feature map is not quantized")
    values = t.int_repr().numpy()[0].astype(np.uint8)
    return np.transpose(values, (1, 2, 0))  # H, W, C


def entry_norm_groundtruth_rgb(quantized_model, image_tensor):
    """
    Ground truth for stage 0. capture_entry_norm_activation already
    generically supports any C_in (returns (H, W, C_in)); for this
    grayscale model that's (H, W, 1). Replicate the single channel to
    R=G=B, matching what the browser actually decodes from a
    saved-as-grayscale PNG (feColorMatrix's luma weights 0.299/0.587/0.114
    sum to exactly 1.0, an identity on an R=G=B pixel -- the "luma
    collapse" is really just channel extraction here, not a true RGB
    reduction).
    """
    gray = capture_entry_norm_activation(quantized_model, image_tensor)  # (H, W, 1)
    gray3 = np.repeat(gray, 3, axis=2)
    return np.clip(np.round(gray3 * 255.0), 0, 255).astype(np.uint8)


def pooled_vector_groundtruth_rgb(pooled_01, cols, rows, cell_size=20):
    """
    Ground truth for stage 5. `pooled_01` is capture_pooled_activation's
    flat [0,1] int8-value vector (C,); reshape into a (rows, cols, 3) grid
    and blow each pack up into cell_size x cell_size solid blocks -- the
    same cosmetic blow-up emit_pooled_grid applies
    (svg_cnn_generator_generic.py:1173-1177) -- so it matches
    FeatureMapProbeHead's rendered layout pixel-for-pixel.
    """
    packs = pooled_01.reshape(-1, 3)
    if packs.shape[0] != cols * rows:
        raise AssertionError(f"{packs.shape[0]} packs does not match {cols}x{rows} grid")
    canvas01 = packs.reshape(rows, cols, 3)
    canvas01 = np.repeat(np.repeat(canvas01, cell_size, axis=0), cell_size, axis=1)
    return np.clip(np.round(canvas01 * 255.0), 0, 255).astype(np.uint8)


def save_groundtruth_png(rgb_uint8, path):
    Image.fromarray(rgb_uint8).save(path)


# ─────────────────────────────────────────────────────────────────────────
# Comparison -- MAE / max-diff / %exact against PyTorch ground truth.
# Standard is exact or +/-1, same as the face-verification harness: no
# cosine similarity, no loose tolerance.
# ─────────────────────────────────────────────────────────────────────────

def compare_stage(shot_path, gt_path, out_dir, name="stage"):
    """
    Pixel-diff a hand-captured screenshot against the PyTorch ground-truth
    PNG for one probe stage. Mirrors the face-verification harness
    (compare_maxpool.py / generate_diff_histogram.py): MAE/max-diff/%exact
    on raw 0-255 uint8 values, plus a x20 amplified heatmap, a
    [shot | gt | diff] strip, and a log-y error histogram.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    shot = np.asarray(Image.open(shot_path).convert("RGB"), dtype=np.float64)
    gt = np.asarray(Image.open(gt_path).convert("RGB"), dtype=np.float64)
    if shot.shape != gt.shape:
        raise AssertionError(
            f"{name}: size mismatch, shot={shot.shape} gt={gt.shape} -- "
            "re-screenshot #stage-output at the exact expected size "
            "(see expected_output_size(gen))"
        )

    diff = shot - gt
    abs_diff = np.abs(diff)
    mae_overall = float(abs_diff.mean())
    mae_rgb = abs_diff.mean(axis=(0, 1))
    per_pixel_max = abs_diff.max(axis=-1)
    max_diff = float(per_pixel_max.max())
    pct_exact = float((per_pixel_max == 0).mean() * 100)
    pct_within = {k: float((per_pixel_max <= k).mean() * 100) for k in (1, 2, 3)}

    heat = np.clip(per_pixel_max * 20, 0, 255).astype(np.uint8)
    Image.fromarray(heat).save(out_dir / "diff_heatmap.png")

    strip = np.concatenate(
        [shot.astype(np.uint8), gt.astype(np.uint8),
         np.repeat(heat[..., None], 3, axis=2)],
        axis=1,
    )
    Image.fromarray(strip).save(out_dir / "side_by_side.png")

    if plt is not None:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(per_pixel_max.ravel(), bins=range(0, int(max_diff) + 3))
        ax.set_yscale("log")
        ax.set_xlabel("per-pixel max abs diff")
        ax.set_ylabel("pixel count (log)")
        ax.set_title(f"{name}: error histogram")
        fig.tight_layout()
        fig.savefig(out_dir / "histogram.png", dpi=120)
        plt.close(fig)

    summary = (
        f"{name}\n"
        f"MAE overall           : {mae_overall:.4f}\n"
        f"MAE R/G/B             : {mae_rgb[0]:.4f} / {mae_rgb[1]:.4f} / {mae_rgb[2]:.4f}\n"
        f"Maximum absolute error: {max_diff:.0f}\n"
        f"Exact pixels          : {pct_exact:.2f}%\n"
        f"Pixels within +/-1    : {pct_within[1]:.2f}%\n"
        f"Pixels within +/-2    : {pct_within[2]:.2f}%\n"
        f"Pixels within +/-3    : {pct_within[3]:.2f}%\n"
    )
    (out_dir / "summary.txt").write_text(summary, encoding="utf-8")

    return {
        "name": name,
        "mae_overall": mae_overall,
        "mae_rgb": tuple(mae_rgb.tolist()),
        "max_diff": max_diff,
        "pct_exact": pct_exact,
        "pct_within_1": pct_within[1],
        "pct_within_2": pct_within[2],
        "pct_within_3": pct_within[3],
    }


__all__ = [
    "compute_residual_block_scales",
    "compile_entry_conv", "compile_prepool_block", "compile_first_maxpool",
    "compile_last_featuremap", "compile_through_feature",
    "capture_feature_activation", "expected_output_size",
    "render_entry_norm_probe_html", "render_cup_probe_html",
    "capture_prepool_block_activation", "capture_last_featuremap_activation",
    "entry_norm_groundtruth_rgb", "pooled_vector_groundtruth_rgb",
    "save_groundtruth_png", "compare_stage",
    # re-exported for convenience so the notebook only needs one import line
    "choose_grid", "capture_entry_norm_activation",
    "capture_entry_conv_activation", "capture_first_maxpool_activation",
    "capture_pooled_activation", "pack_activation_tiles_rgb",
]
