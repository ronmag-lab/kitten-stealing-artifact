"""
Generic SVG-filter CNN compiler.

Mechanically translates a quantized SVG_DeepMicroStudent_Expanded-shaped
PyTorch model (entry conv + N depthwise-separable residual blocks + MaxPool2d
stages) into a chain of native browser SVG filter primitives
(feConvolveMatrix / feColorMatrix / feComposite / feDisplacementMap / ...),
the same way KittenStealingGeneric.ipynb's SVGCNNGenerator did for 64x64
grayscale cat/dog classification.

Every spatial dimension here comes from an actual forward trace through the
model (real tensor shapes captured via forward hooks) -- never from a single
hardcoded img_size, a square-tile assumption, or a //2-per-maxpool guess.
Porting to a new dataset/resolution/channel-count/aspect-ratio requires no
edits to this file: only a different (model, example_input) pair and a
different score kernel passed to ScorePixelHead.

Constraints inherited from the architecture (not from this compiler):
  - every channel count must be a multiple of 3 ("Law of 3" RGB packing,
    since SVG filters only carry 3 usable color channels per pixel)
  - every spatial dimension must stay even through each MaxPool2d(2, 2)
"""

import base64
import io
import math
import os
import re

import numpy as np
import torch
from PIL import Image


# ─────────────────────────────────────────────────────────────────────────
# Geometry tracing -- the single source of truth for every spatial dimension
# ─────────────────────────────────────────────────────────────────────────

def _resolve_leaf_module(module):
    """
    FX graph-mode quantization traces INTO plain nn.Module wrappers (custom
    blocks, nn.Sequential) -- only genuine leaf ops (Conv2d, MaxPool2d, ...)
    are actually called as discrete graph nodes, so a hook on the wrapper
    itself never fires. Resolve to the wrapper's first weighted child, whose
    output shape equals the wrapper's output shape (residual-add and
    channel-shuffle that may follow are pure tensor ops that don't change
    (H, W, C)).
    """
    if hasattr(module, "weight") or isinstance(module, torch.nn.MaxPool2d):
        return module
    if hasattr(module, "pointwise"):
        return module.pointwise
    return next(iter(module.children()))


def trace_feature_shapes(model, example_input):
    """
    Runs one forward pass and records the (height, width, channels) tensor
    shape at the output of `model.entry` and of every named child of
    `model.features`. Downstream code reads real shapes from this dict
    instead of recomputing them by assuming //2 per pool or a fixed size.
    """
    shapes = {}
    hooks = []

    def make_hook(name):
        def hook(_module, _inp, out):
            shapes[name] = (int(out.shape[-2]), int(out.shape[-1]), int(out.shape[1]))
        return hook

    hooks.append(_resolve_leaf_module(model.entry).register_forward_hook(make_hook("entry")))
    for name, module in model.features.named_children():
        hooks.append(_resolve_leaf_module(module).register_forward_hook(make_hook(name)))

    with torch.no_grad():
        model(example_input)
    for h in hooks:
        h.remove()
    return shapes


def choose_grid(n):
    """Most-square (cols, rows) factor pair for packing n RGB tiles, cols >= rows."""
    best = (n, 1)
    for c in range(1, int(n ** 0.5) + 1):
        if n % c == 0:
            best = (n // c, c)
    return best


# ─────────────────────────────────────────────────────────────────────────
# Pixel-shuffle displacement maps (generic W×H, never assumed square)
# ─────────────────────────────────────────────────────────────────────────

def _png_data_uri(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def make_grid_map_uri(cols, rows, tile_w, tile_h):
    """Displacement map used to pack/unpack a (cols x rows) grid of tile_w x tile_h tiles."""
    grid_w, grid_h = cols * tile_w, rows * tile_h
    arr = np.zeros((grid_h, grid_w, 3), dtype=np.uint8)
    yy, xx = np.mgrid[0:grid_h, 0:grid_w]
    common_scale = float(max(grid_w, grid_h))
    arr[..., 0] = np.clip(np.rint(255.0 * ((xx + 1) / common_scale + 0.5)), 0, 255)
    arr[..., 2] = np.clip(np.rint(255.0 * ((yy + 1) / common_scale + 0.5)), 0, 255)
    return _png_data_uri(arr)


def make_resize_maps(in_w, in_h, out_w, out_h):
    """Two-stage nearest-neighbor resize+shuffle maps for arbitrary in/out W x H."""
    arr1 = np.zeros((in_h, in_w, 3), dtype=np.uint8)
    py, px = np.mgrid[0:in_h, 0:in_w]
    ox = np.clip(np.floor(px * out_w / in_w), 0, out_w - 1).astype(int)
    oy = np.clip(np.floor(py * out_h / in_h), 0, out_h - 1).astype(int)
    src_x = np.floor((ox + 0.5) * in_w / out_w).astype(int)
    src_y = np.floor((oy + 0.5) * in_h / out_h).astype(int)
    # scale=255 with a plain integer offset (shift+127) does NOT round-trip
    # through feDisplacementMap's decode (scale*(C/255-0.5) = C-127.5): the
    # zero-point sits at the non-integer C=127.5, so no uint8 value ever
    # decodes to an exact integer shift -- every stage1 sample would be off
    # by a fixed 0.5px. Use the same round(255*(shift/scale)+0.5) formula
    # stage2 (below) and make_single_stage_resize_map already use, with
    # scale derived from the actual block size so it round-trips exactly.
    block_w, block_h = in_w / out_w, in_h / out_h
    scale1 = 2 * max(block_w, block_h)
    arr1[..., 0] = np.clip(np.round(255.0 * (((src_x - px) / scale1) + 0.5)), 0, 255).astype(np.uint8)
    arr1[..., 1] = np.clip(np.round(255.0 * (((src_y - py) / scale1) + 0.5)), 0, 255).astype(np.uint8)
    stage1 = (_png_data_uri(arr1), scale1)

    # Stage 2 aims at the CENTRE of the mosaic block holding the wanted source
    # pixel, not at that pixel itself. After stage 1 the whole block carries the
    # same value, so the centre leaves the largest margin before an 8-bit
    # landing error crosses into the neighbouring block; the source pixel itself
    # can sit right on a block edge, where any error at all crosses. `scale2` is
    # then derived from the shift actually required, the same tight rule stage 1
    # and `make_single_stage_resize_map` already use -- `2*max(in_w, in_h)` threw
    # away precision for nothing.
    #
    # Measured in Chrome (`experiments/probe_resize_browser.py`, compared
    # against Chrome's OWN decode of the JPEG so PIL-vs-Chrome decoding noise
    # cannot be mistaken for a resize error): over the 69 distinct source sizes
    # of the cats/dogs 100-probe set, the previous stage 2 rendered 45/69 sizes
    # bit-exact and lost 2-13% of pixels on the other 24; this one renders 69/69
    # bit-exact. The old rule survived only because the E2E pages used 400-800px
    # sources, which happen to fall inside its precision budget.
    ox2, oy2, src_x2, src_y2, _ = _nearest_source_coords(in_w, in_h, out_w, out_h)
    block_x = np.clip(np.floor(src_x2 * out_w / in_w), 0, out_w - 1)
    block_y = np.clip(np.floor(src_y2 * out_h / in_h), 0, out_h - 1)
    dx2 = (block_x + 0.5) * block_w - ox2
    dy2 = (block_y + 0.5) * block_h - oy2
    scale2 = 2 * int(np.ceil(max(np.abs(dx2).max(), np.abs(dy2).max()))) + 2
    arr2 = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    arr2[..., 0] = np.clip(np.round(255.0 * ((dx2 / scale2) + 0.5)), 0, 255).astype(np.uint8)
    arr2[..., 1] = np.clip(np.round(255.0 * ((dy2 / scale2) + 0.5)), 0, 255).astype(np.uint8)
    stage2 = (_png_data_uri(arr2), scale2)

    return stage1, stage2


def _nearest_source_coords(in_w, in_h, out_w, out_h):
    """
    Exact PyTorch/PIL NEAREST coordinate mapping (which source pixel each
    output pixel reads from) plus the largest pixel shift any output pixel
    requires. Single source of truth shared by the single-stage and
    two-stage resize-map builders below, and by the threshold that decides
    between them.
    """
    # Verified against real PIL/torchvision NEAREST resize output by encoding
    # each source pixel's own (x, y) into its own R,G channels and reading
    # back which source pixel a real resize actually picked for every output
    # pixel: floor((out + 0.5) * in / out), with NO second "- 0.5" term. An
    # earlier version of this formula had a spurious extra "-0.5" (also
    # present in `make_resize_maps`'s own `stage2` below) that only matched
    # PIL on 25% of pixels for this project's actual resize ratio.
    oy, ox = np.mgrid[0:out_h, 0:out_w]
    src_x = np.clip(np.floor((ox + 0.5) * in_w / out_w).astype(int), 0, in_w - 1)
    src_y = np.clip(np.floor((oy + 0.5) * in_h / out_h).astype(int), 0, in_h - 1)
    max_shift = int(max(np.max(np.abs(src_x - ox)), np.max(np.abs(src_y - oy))))
    return ox, oy, src_x, src_y, max_shift


# feDisplacementMap encodes a shift as an 8-bit channel value in [0,255]
# mapped onto [-scale/2, +scale/2]; each 1-bit step is worth scale/255 pixels
# of shift, so precision is BEST when scale is as TIGHT as possible (just
# barely covering the actual max shift needed) and gets WORSE the larger
# scale is -- verified empirically: for this project's real resize (max
# shift = 2), a floored scale=255 decoded correctly for only ~55% of pixels,
# while the tight scale=6 (2*max_shift+2) decoded 100% correctly against the
# real source coordinates. `make_resize_maps`'s two-stage mosaic exists
# because a single pass can't safely represent a shift large enough to need
# scale > 255 at all (a single bit-step would then be worth more than a full
# source pixel, and nearest-neighbor starts skipping source pixels
# entirely) -- that's a hard ceiling, not a target to pad up to.
# SINGLE_STAGE_MAX_SHIFT is the largest shift `make_single_stage_resize_map`
# can still represent while its tight scale (`2*max_shift + 2`) stays at or
# below that 255 ceiling.
SINGLE_STAGE_MAX_SHIFT = 126


def make_single_stage_resize_map(in_w, in_h, out_w, out_h):
    """
    Single-pass nearest-neighbor resize map. Tighter precision than the
    two-stage mosaic (one rounding step instead of two compounding ones),
    but only safe while the required shift keeps `scale` within the 8-bit
    display-precision ceiling -- see SINGLE_STAGE_MAX_SHIFT. Correct choice
    for a "slight" resize (e.g. this project's ~178x218 -> 176x216); for a
    drastic downscale (e.g. kitten's ~600px -> 64px), `make_resize_maps`'s
    two-stage mosaic must be used instead.
    """
    ox, oy, src_x, src_y, max_shift = _nearest_source_coords(in_w, in_h, out_w, out_h)
    scale = max(2 * max_shift + 2, 2)
    arr = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    arr[..., 0] = np.clip(np.round(255.0 * (((src_x - ox) / scale) + 0.5)), 0, 255).astype(np.uint8)
    arr[..., 1] = np.clip(np.round(255.0 * (((src_y - oy) / scale) + 0.5)), 0, 255).astype(np.uint8)
    return _png_data_uri(arr), scale


def build_resize_filter_xml(query_img_w, query_img_h, target_w, target_h,
                             filter_id="resize-and-gray"):
    """
    Builds the complete <filter id="resize-and-gray"> XML, picking the
    single-stage map (tight precision) when the required shift allows it,
    falling back to the two-stage mosaic (`make_resize_maps`) only when the
    shift genuinely needs it. Shared by `render_resize_probe_html` and
    `render_verification_html` so both always resize identically.
    """
    _, _, _, _, max_shift = _nearest_source_coords(query_img_w, query_img_h, target_w, target_h)

    if max_shift <= SINGLE_STAGE_MAX_SHIFT:
        map_uri, scale = make_single_stage_resize_map(query_img_w, query_img_h, target_w, target_h)
        return f"""        <filter id="{filter_id}" x="0" y="0" width="${{{query_img_w}/dpr}}" height="${{{query_img_h}/dpr}}" filterUnits="userSpaceOnUse" color-interpolation-filters="sRGB">
                <feImage href="{map_uri}" result="resize_map" x="0" y="0" width="${{{target_w}/dpr}}" height="${{{target_h}/dpr}}" style="image-rendering: pixelated;" />
                <feDisplacementMap in="SourceGraphic" in2="resize_map" scale="${{{scale}/dpr}}" xChannelSelector="R" yChannelSelector="G" result="resized"/>
        </filter>
"""

    (s1_uri, s1_scale), (s2_uri, s2_scale) = make_resize_maps(query_img_w, query_img_h, target_w, target_h)
    return f"""        <filter id="{filter_id}" x="0" y="0" width="${{{query_img_w}/dpr}}" height="${{{query_img_h}/dpr}}" filterUnits="userSpaceOnUse" color-interpolation-filters="sRGB">
                <feImage href="{s1_uri}" result="map_s1" x="0" y="0" width="${{{query_img_w}/dpr}}" height="${{{query_img_h}/dpr}}" style="image-rendering: pixelated;" />
                <feDisplacementMap in="SourceGraphic" in2="map_s1" scale="${{{s1_scale}/dpr}}" xChannelSelector="R" yChannelSelector="G" result="mosaic_layer" />
                <feImage href="{s2_uri}" result="map_s2" x="0" y="0" width="${{{target_w}/dpr}}" height="${{{target_h}/dpr}}" style="image-rendering: pixelated;" />
                <feDisplacementMap in="mosaic_layer" in2="map_s2" scale="${{{s2_scale}/dpr}}" xChannelSelector="R" yChannelSelector="G" result="resized"/>
        </filter>
"""


_RESULT_RE = re.compile(r'result="([^"]+)"')
_TAG_RE = re.compile(r'^(<fe\w+)(\s)')


class GenericSVGCNNGenerator:
    """
    Compiles a quantized SVG_DeepMicroStudent_Expanded-shaped model into SVG
    filter-primitive XML. Geometry (spatial_w/spatial_h per stage) is read
    from `trace_feature_shapes`, so this class makes no assumption about
    resolution, aspect ratio, or channel counts beyond the Law-of-3 /
    even-through-pooling constraints the architecture itself requires.
    """

    _PACK_R    = "1 0 0 0 0  0 0 0 0 0  0 0 0 0 0  0 0 0 0 1"
    _PACK_G    = "0 0 0 0 0  1 0 0 0 0  0 0 0 0 0  0 0 0 0 1"
    _PACK_B    = "0 0 0 0 0  0 0 0 0 0  1 0 0 0 0  0 0 0 0 1"
    _EXTRACT_R = "1 0 0 0 0  1 0 0 0 0  1 0 0 0 0  0 0 0 0 1"
    _EXTRACT_G = "0 1 0 0 0  0 1 0 0 0  0 1 0 0 0  0 0 0 0 1"
    _EXTRACT_B = "0 0 1 0 0  0 0 1 0 0  0 0 1 0 0  0 0 0 0 1"

    @staticmethod
    def _probe_input_scale(quantized_model, input_tensor):
        captured = {}

        def _hook(_module, args):
            captured["scale"] = float(args[0].q_scale())
            captured["zp"] = int(args[0].q_zero_point())

        entry_conv = quantized_model.entry
        if not hasattr(entry_conv, "weight"):
            entry_conv = next(iter(entry_conv.children()))
        hook = entry_conv.register_forward_pre_hook(_hook)
        with torch.no_grad():
            quantized_model(input_tensor)
        hook.remove()
        # Keep the exact runtime qparams. Rounding here silently changes every
        # downstream requantization multiplier used by the SVG compiler.
        return captured["scale"], captured["zp"]

    def __init__(self, quantized_model, input_tensor, block_scales=None,
                 split_after_depthwise_blocks=None):
        self.qmodel = quantized_model
        self.input_h, self.input_w = int(input_tensor.shape[-2]), int(input_tensor.shape[-1])
        self.shapes = trace_feature_shapes(quantized_model, input_tensor)

        # current spatial size of one packed RGB tile -- updated after every
        # entry/block/pool emission from the traced shapes, never guessed.
        self.spatial_w, self.spatial_h = self.input_w, self.input_h

        self.block_scales = block_scales or {}
        self.split_after_depthwise_blocks = split_after_depthwise_blocks or set()

        self.current_results = []
        self.current_channels_count = 0
        self.current_format = "grayscale"
        self.current_scale = None
        self.current_zp = 0

        self._input_scale, self._input_zp = self._probe_input_scale(quantized_model, input_tensor)

        self._filters = []
        self._chunks = []
        self._feimage_chunks = []
        self._filter_counter = 0
        self.filter_chain_ids = []
        self._last_result_name = None

        self.global_max_w = 0
        self.global_max_h = 0

        self._new_filter()

    # ---- filter / XML bookkeeping -------------------------------------

    def _new_filter(self):
        self._filter_counter += 1
        fid = f"cnn_pipeline_{self._filter_counter}"
        self._current_filter_id = fid
        self.filter_chain_ids.append(fid)
        self._chunks = []
        self._feimage_chunks = []
        self.current_filter_w = 0
        self.current_filter_h = 0

    def _update_filter_dims(self):
        if self.current_channels_count == 0:
            return
        num_packs = math.ceil(self.current_channels_count / 3.0)
        cols, rows = choose_grid(num_packs)
        grid_w, grid_h = cols * self.spatial_w, rows * self.spatial_h
        self.current_filter_w = max(self.current_filter_w, grid_w)
        self.current_filter_h = max(self.current_filter_h, grid_h)
        self.global_max_w = max(self.global_max_w, grid_w)
        self.global_max_h = max(self.global_max_h, grid_h)

    def _close_filter(self):
        body = "\n                ".join(self._feimage_chunks + self._chunks)
        self._filters.append((self._current_filter_id, body, self.current_filter_w, self.current_filter_h))

    def _add(self, xml):
        # Every primitive defaults to the FULL declared <filter> region
        # (sized for the eventual multi-tile grid, e.g. 704x432 for 8
        # packs) when it doesn't declare its own x/y/width/height -- not
        # the real per-tile content (e.g. 176x216). Any primitive with an
        # additive constant (feConvolveMatrix's bias=, feComposite's k4=,
        # feColorMatrix's translation column, feComponentTransfer's
        # intercept=) computes that constant even where the real input is
        # empty, "leaking" a flat non-zero value into the margin
        # surrounding the real content -- confirmed via a direct pixel
        # test (region_leak_test.py): the margin read a solid [5,5,5],
        # not black. A later spatially-sampling primitive (e.g. blk_0's
        # depthwise 5x5 conv, edgeMode="none", 2px radius) then reads that
        # leaked constant near the true image boundary instead of real
        # zero-padding, diverging from PyTorch. Constrain every primitive
        # lacking its own x= to self.spatial_w/spatial_h (the tracked
        # current stage's real tile size) so edgeMode="none" synthesizes
        # true zero-padding at the real boundary. Primitives that already
        # set their own x= (the grid-placement feOffset calls in
        # _pack_final_grid/flush_filter/emit_maxpool_2x2's slow path) are
        # left untouched.
        if ' x="' not in xml:
            m = _TAG_RE.match(xml)
            if m and self.spatial_w and self.spatial_h:
                subregion = (
                    f' x="${{0/dpr}}" y="${{0/dpr}}" '
                    f'width="${{{self.spatial_w}/dpr}}" height="${{{self.spatial_h}/dpr}}"'
                )
                xml = xml[:m.end(1)] + subregion + xml[m.end(1):]
        self._chunks.append(xml)
        m2 = _RESULT_RE.search(xml)
        if m2:
            self._last_result_name = m2.group(1)

    def _add_feimage(self, xml):
        self._feimage_chunks.append(xml)

    # ---- format management (grayscale <-> packed RGB) -----------------

    @staticmethod
    def _direct_pack_matrix(src_col, dst_row):
        """
        feConvolveMatrix convolves all three color channels with the same
        kernel, so when emit_depthwise runs on an already-packed_rgb input
        (format becomes "dw_rgb"), each per-channel result only has the
        real depthwise output in ONE of its R/G/B slots -- the other two
        hold that channel's kernel cross-applied to the wrong packed
        channel's data. This extracts only the correct slot instead of
        assuming (like the plain grayscale case) that every slot already
        holds the same correct value.
        """
        rows = ["0 0 0 0 0"] * 3 + ["0 0 0 1 0"]
        cols = ["0", "0", "0", "0", "0"]
        cols[src_col] = "1"
        rows[dst_row] = " ".join(cols)
        return "  ".join(rows)

    def _ensure_packed(self, prefix):
        if self.current_format == "packed_rgb":
            return
        num_packs = math.ceil(self.current_channels_count / 3.0)
        direct = self.current_format == "dw_rgb"
        packed_nodes = []
        for p in range(num_packs):
            ic0 = p * 3
            ic1 = ic0 + 1 if ic0 + 1 < self.current_channels_count else ic0
            ic2 = ic0 + 2 if ic0 + 2 < self.current_channels_count else ic0
            rgb = f"{prefix}_pack_p{p}"
            if direct:
                mat_r = self._direct_pack_matrix(ic0 % 3, 0)
                mat_g = self._direct_pack_matrix(ic1 % 3, 1)
                mat_b = self._direct_pack_matrix(ic2 % 3, 2)
            else:
                mat_r, mat_g, mat_b = self._PACK_R, self._PACK_G, self._PACK_B
            self._add(f'<feColorMatrix in="{self.current_results[ic0]}" type="matrix" values="{mat_r}" result="{rgb}_r"/>')
            self._add(f'<feColorMatrix in="{self.current_results[ic1]}" type="matrix" values="{mat_g}" result="{rgb}_g"/>')
            self._add(f'<feColorMatrix in="{self.current_results[ic2]}" type="matrix" values="{mat_b}" result="{rgb}_b"/>')
            self._add(f'<feBlend in="{rgb}_r" in2="{rgb}_g" mode="lighten" result="{rgb}_rg"/>')
            self._add(f'<feBlend in="{rgb}_rg" in2="{rgb}_b" mode="lighten" result="{rgb}"/>')
            packed_nodes.append(rgb)
        self.current_results = packed_nodes
        self.current_format = "packed_rgb"

    # ---- generic (cols x rows) grid pack / resume ----------------------

    def _pack_final_grid(self, prefix):
        self._ensure_packed(prefix + "_prep")
        cols, rows = choose_grid(len(self.current_results))
        merges = []
        for p, node in enumerate(self.current_results):
            gx, gy = p % cols, p // cols
            dx, dy = gx * self.spatial_w, gy * self.spatial_h
            pos = f"{prefix}_pos_p{p}"
            self._add(
                f'<feOffset in="{node}" dx="${{{dx}/dpr}}" dy="${{{dy}/dpr}}" '
                f'x="${{{dx}/dpr}}" y="${{{dy}/dpr}}" '
                f'width="${{{self.spatial_w}/dpr}}" height="${{{self.spatial_h}/dpr}}" result="{pos}"/>'
            )
            merges.append(f'<feMergeNode in="{pos}"/>')
        self._add("<feMerge>" + "".join(merges) + "</feMerge>")

    def flush_filter(self, prefix):
        self._pack_final_grid(prefix + "_flush_out")
        self._close_filter()
        self._new_filter()
        cols, _ = choose_grid(len(self.current_results))
        resumed = []
        for p in range(len(self.current_results)):
            gx, gy = p % cols, p // cols
            dx, dy = gx * self.spatial_w, gy * self.spatial_h
            node = f"{prefix}_resume_p{p}"
            self._add(
                f'<feOffset in="SourceGraphic" dx="${{{-dx}/dpr}}" dy="${{{-dy}/dpr}}" '
                f'x="0" y="0" width="${{{self.spatial_w}/dpr}}" '
                f'height="${{{self.spatial_h}/dpr}}" result="{node}"/>'
            )
            resumed.append(node)
        self.current_results = resumed

    # ---- MaxPool 2x2 (cascade + gather run per-tile, on each pack's own
    #      UNMERGED node -- matches rectangular_svg_patch.py::_maxpool_rect
    #      and the original git-HEAD implementation. Tiles are combined
    #      only afterward via _pack_final_grid/flush_filter, for placement,
    #      never before pooling.) ------------------------------------------
    #
    # An earlier version of this function merged every pack into one shared
    # canvas BEFORE the cascade (to run the cascade once instead of once
    # per tile). That was reverted: at the seam between two tiles (e.g.
    # absolute x=175/176), the cascade's -1px shift computes
    # max(pre_pool(175,y), pre_pool(176,y)) -- genuinely mixing two tiles'
    # data at that intermediate position. The gather's *intended* target
    # positions are always exact odd integers, which algebraically never
    # lands exactly on that corrupted even position -- but the
    # feDisplacementMap gather doesn't decode an exact integer position, it
    # decodes an 8-bit channel with real quantization noise, so the actual
    # sampled position near a tile's trailing edge can land a fraction of a
    # pixel past its intended target, and the browser bilinearly
    # interpolates across into whatever's adjacent. Cascading per-tile
    # (this version) avoids the cross-TILE-pollution case -- verified via a
    # controlled A/B test to make an identical difference either way (same
    # MAE/max-diff whether merged first or not), which pointed at the real
    # culprit below.
    #
    # The gather's precision is scale/255 px per rounding step, and
    # `scale = max(tile_w, tile_h)`. This project's tiles (176x216 at the
    # first pool) give scale=216 -> ~0.85px/step. KittenStealingGeneric's
    # cat/dog classifier used the exact same technique (byte-identical
    # primitive sequence) at 64x64 tiles -> ~0.25px/step, and never showed
    # this artifact. That correlation turned out NOT to be causal, though
    # (see attempt 4 below) -- tightening the scale by subdividing each
    # tile into smaller aligned sub-blocks (`_largest_even_divisor_leq`,
    # now removed) changed nothing measurable either, at ANY scale tried
    # (54 through 216). Current code is back to the simplest version: one
    # gather per whole tile, `scale = max(old_w, old_h)`.
    #
    # Four fixes were tried and ruled out (attempts 1-3 against the
    # merged-cascade version, before the per-tile revert above; 4 against
    # this per-tile version): (1) removing the explicit clip on the
    # per-tile "extract" feOffset (Skia decal-edge theory) -- zero
    # measurable effect. (2) Splitting the combined x/y displacement map
    # into two chained per-axis passes with a "hold at ~0.5" filler channel
    # -- regressed MAE to 2.32/255 (127.5 isn't representable in 8-bit; the
    # residual blur from the filler channel, applied across the whole tile
    # in both passes, was worse than the narrow issue it targeted).
    # (3) Padding the shared scale so the worst-case encoded value doesn't
    # land exactly on the 8-bit ceiling (255) -- that diagnosis was
    # correct (it does hit exactly 255) but fixing it made zero measurable
    # difference. (4) Subdividing each tile into small aligned sub-blocks
    # (down to 44x54, scale=54, 4x tighter than this code's scale=216) --
    # zero measurable difference even with a 5s render wait to rule out a
    # timing artifact, which is what motivated trying (5): swapping the
    # single-stage gather for the two-stage mosaic mechanism
    # (`make_resize_maps`, already used for the image resize step)
    # per-tile -- this ACTUALLY changed the result, but for the worse:
    # MAE 1.43/255 (vs 0.55), max diff 115 (vs 82), trailing-edge outlier
    # counts unchanged or worse, AND ~100x slower to render (needed a
    # 240s Playwright timeout vs near-instant for the single-stage
    # version). So the single-stage approach already in this file is
    # actually the better mechanism for this per-tile 2x-select use case;
    # the remaining artifact is not a single/two-stage gather choice
    # issue. Current MAE (0.55) remains the best result found across all
    # five attempts.
    #
    # (6) Re-verification of (5): re-implemented the exact same two-stage
    # per-isolated-tile construction fresh (not from memory), then
    # structurally confirmed in the generated HTML before re-measuring:
    # only one <feMerge> in the whole filter (the final grid-placement
    # one), and each tile's cascade/mosaic chain (`_sx_p`, `_max_p`,
    # `_shift_p`, `_mosaic_p`, `_p_p`) reads only its own `p`-suffixed
    # nodes -- never a shared/merged node. Confirms the prior (5) result
    # was not an implementation bug: re-measured MAE 1.4310/255, max diff
    # 115.0, ly=107/lx=87 trailing-edge outlier counts 1305/1068 -- same
    # numbers as (5) within measurement noise. Two-stage-per-tile is
    # conclusively worse than single-stage for this use case.
    #
    # (7) Both (5) and (6) were measuring a genuinely BROKEN
    # `make_resize_maps`: its stage1 encoded `shift+127` against a
    # hardcoded `scale=255`, whose decode (`scale*(C/255-0.5)`) has its
    # zero-point at the non-integer C=127.5 -- no uint8 value can ever
    # decode to an exact integer shift, so every stage1 sample was off by
    # a fixed -0.5px (confirmed via a pure-numpy simulation,
    # `simulate_two_stage_mosaic.py`: 0.17% stage1 index match before the
    # fix). Cross-checked against `_legacy_notebooks/ResizeBackup.ipynb`'s
    # own validated two-stage helpers (`_make_stage1_map`/`_make_stage2_map`,
    # which reported real MAE/perfect-pixel numbers) -- they never use a
    # hardcoded scale=255; they derive `scale` from the block size and use
    # `round(255*(shift/scale)+0.5)`, which round-trips exactly through the
    # same decode formula. `make_resize_maps` now uses that same corrected
    # formula for stage1 (stage2 was already correct) -- post-fix
    # simulation: 100.00% stage1 index match. Attempt (7) re-ran the exact
    # (6) two-stage-per-tile construction against the fixed
    # `make_resize_maps`, but its real MAE was never validly measured: mid-
    # investigation, a separate bug was found (see (8)) that invalidates
    # EVERY MAE number measured on this page so far, (5)/(6)/(7) included.
    # Two-stage-per-tile remains an open, unresolved question -- pick back
    # up from the `(s1_uri, s1_scale), (s2_uri, s2_scale) = make_resize_maps(...)`
    # version if re-testing it, now that (8) is fixed.
    #
    # (8) Root cause of the whole investigation, found via a from-scratch
    # decisive test (`probe_real_maxpool_176x216.py`): this per-tile
    # single-stage mechanism (below) is mathematically PERFECT -- MAE
    # 0.0000, 100% exact pixels -- against a real numpy 2x2 max-pool of a
    # real 176x216 photo, in a real (non-headless) Chrome browser. It only
    # failed when the HTML wrapped the filtered element in an
    # `overflow:hidden` box SMALLER than that filter's own declared
    # `width`/`height` (exactly the pattern `render_first_maxpool_probe_html`
    # used: `#stage-output` sized to the *pooled* grid while its filter
    # declares the *pre-pool* grid's bigger bounding box) -- real Chrome
    # renders that combination as a quarter-cut, mostly-black mess; Playwright's
    # headless Chromium apparently does not. Every MAE number measured on
    # this page throughout this entire investigation (0.55, 1.43, ...) was
    # measured via Playwright and is suspect as a result. Fixed in
    # `render_first_maxpool_probe_html` by moving `filter:url(...)` onto a
    # new `#stage-filtered` wrapper sized to the filter's own declared
    # region, leaving `#stage-output` as a pure unfiltered crop container.
    # This function (the single-stage baseline) was NOT the bug -- restored
    # here unchanged so the nesting fix can be verified against the exact
    # mechanism already proven correct in isolation.

    def emit_maxpool_2x2(self, prefix, terminal=False):
        self._ensure_packed(prefix + "_prep")
        old_w, old_h = self.spatial_w, self.spatial_h
        if old_w % 2 or old_h % 2:
            raise AssertionError(f"{prefix}: max-pool requires even spatial dims, got {old_w}x{old_h}")

        num_packs = len(self.current_results)

        map_uri = make_grid_map_uri(1, 1, old_w, old_h)
        map_node = f"{prefix}_map_single"
        self._add_feimage(
            f'<feImage result="{map_node}" x="0" y="0" width="${{{old_w}/dpr}}" '
            f'height="${{{old_h}/dpr}}" href="{map_uri}" style="image-rendering:pixelated"/>'
        )
        displacement_scale = max(old_w, old_h)
        new_w, new_h = old_w // 2, old_h // 2
        pooled = []
        for p, node in enumerate(self.current_results):
            self._add(f'<feOffset in="{node}" dx="${{-1/dpr}}" dy="0" result="{prefix}_sx_{p}"/>')
            self._add(f'<feOffset in="{node}" dx="0" dy="${{-1/dpr}}" result="{prefix}_sy_{p}"/>')
            self._add(f'<feOffset in="{node}" dx="${{-1/dpr}}" dy="${{-1/dpr}}" result="{prefix}_sxy_{p}"/>')
            self._add(f'<feBlend in="{node}" in2="{prefix}_sx_{p}" mode="lighten" result="{prefix}_mx_{p}"/>')
            self._add(f'<feBlend in="{prefix}_sy_{p}" in2="{prefix}_sxy_{p}" mode="lighten" result="{prefix}_my_{p}"/>')
            self._add(f'<feBlend in="{prefix}_mx_{p}" in2="{prefix}_my_{p}" mode="lighten" result="{prefix}_max_{p}"/>')
            self._add(f'<feOffset in="{prefix}_max_{p}" dx="${{1/dpr}}" dy="${{1/dpr}}" result="{prefix}_shift_{p}"/>')
            out = f"{prefix}_p_{p}"
            self._add(
                f'<feDisplacementMap in="{prefix}_shift_{p}" in2="{map_node}" '
                f'scale="${{{displacement_scale}/dpr}}" xChannelSelector="R" '
                f'yChannelSelector="B" result="{out}"/>'
            )
            pooled.append(out)

        self.current_results = pooled
        self.spatial_w, self.spatial_h = new_w, new_h
        self.current_format = "packed_rgb"
        if terminal:
            self._pack_final_grid(prefix + "_terminal")
            self._close_filter()
        else:
            self.flush_filter(prefix + "_packed")

    # ---- entry conv ------------------------------------------------------

    def _emit_entry_norms(self, C_in):
        """
        Emit exactly the channel extraction and input normalization consumed
        by the entry convolution, without emitting the convolution itself.

        The represented value is the centered quantized input
        (q_input - input_zero_point) / 255.  A DOM pixel p in [0,1] maps
        continuously to p / (255 * input_scale); comparison against PyTorch's
        discrete input quantizer therefore exposes quantization-rounding error
        independently of all entry-convolution math.
        """
        in_scale = self._input_scale
        if C_in not in (1, 3):
            raise NotImplementedError(
                f"entry conv has {C_in} input channels; only 1 or 3 can be "
                "mapped onto a DOM image"
            )
        if not in_scale > 0.0:
            raise AssertionError(f"entry input scale must be positive, got {in_scale}")
        if not 0 <= self._input_zp <= 255:
            raise AssertionError(
                f"entry input uint8 zero-point is out of range: {self._input_zp}"
            )

        slope = 1.0 / (255.0 * in_scale)
        if C_in == 1:
            self._add(
                '<feColorMatrix in="SourceGraphic" type="matrix" values="'
                '0.299 0.587 0.114 0 0  0.299 0.587 0.114 0 0  '
                '0.299 0.587 0.114 0 0  0 0 0 1 0" result="entry_ch0"/>'
            )
            channel_nodes = ["entry_ch0"]
        else:
            channel_nodes = []
            for i, extract in enumerate((self._EXTRACT_R, self._EXTRACT_G, self._EXTRACT_B)):
                name = f"entry_ch{i}"
                self._add(
                    f'<feColorMatrix in="SourceGraphic" type="matrix" '
                    f'values="{extract}" result="{name}"/>'
                )
                channel_nodes.append(name)

        # feComponentTransfer's linear output is stored by FLOORING, not
        # rounding to nearest (confirmed empirically: real-Chrome output
        # matched floor(slope*pixel) for 100% of pixels, round() for only
        # ~50% -- a coin-flip, exactly what floor-vs-round disagreement
        # looks like for a continuous multiplier). intercept=0.5/255 is
        # the standard floor(x+0.5)==round(x) trick, applied in the [0,1]
        # normalized domain (0.5/255 == half of one 8-bit step) so the
        # floored storage reconstructs PyTorch's actual rounded quantized
        # code. Verified: eliminates 100% of this stage's real-Chrome
        # error (was 91.4% of pixels off by exactly 1, now exact).
        intercept = 0.5 / 255.0
        norm_nodes = []
        for i, ch in enumerate(channel_nodes):
            name = f"entry_norm{i}"
            self._add(
                f'<feComponentTransfer in="{ch}" result="{name}">'
                f'<feFuncR type="linear" slope="{slope:.9f}" intercept="{intercept:.9f}"/>'
                f'<feFuncG type="linear" slope="{slope:.9f}" intercept="{intercept:.9f}"/>'
                f'<feFuncB type="linear" slope="{slope:.9f}" intercept="{intercept:.9f}"/>'
                f'</feComponentTransfer>'
            )
            norm_nodes.append(name)

        self.current_results = norm_nodes
        self.current_channels_count = C_in
        self.current_format = "grayscale"
        self.current_scale = in_scale
        self.current_zp = self._input_zp
        self.spatial_w, self.spatial_h = self.input_w, self.input_h
        self._update_filter_dims()
        return norm_nodes

    def emit_entry(self, qconv, input_is_prepared=False):
        """
        Emits the entry conv against the real pixel channels the trained
        model actually consumed. C_in=1 (grayscale-trained, e.g. kitten) uses
        the original RGB->luma collapse. C_in=3 (RGB-trained, e.g. face
        verification) must NOT collapse to grayscale first -- doing so would
        discard 2 of 3 input channels' learned kernels and the compiled SVG
        would never numerically match the real model on color-varying input.
        Each of R/G/B is convolved with its own per-input-channel kernel
        slice and the three partial sums are composited together, with the
        bias added exactly once on the final composite.
        """
        qweight = qconv.weight()
        if qweight.qscheme() not in (
            torch.per_channel_affine,
            torch.per_channel_symmetric,
        ):
            raise AssertionError(
                f"entry conv requires per-channel weights, got {qweight.qscheme()}"
            )
        weight_zps = qweight.q_per_channel_zero_points().numpy()
        if np.any(weight_zps != 0):
            raise AssertionError(
                "entry conv weight zero-points must be zero; asymmetric "
                "per-channel weights are not supported by the SVG compiler"
            )

        w = qweight.int_repr().numpy()                 # (C_out, C_in, 3, 3)
        ws = qweight.q_per_channel_scales().numpy()
        b = qconv.bias().detach().numpy()
        out_scale = float(qconv.scale)
        out_zp = int(qconv.zero_point)
        in_scale = self._input_scale
        C_out, C_in = w.shape[0], w.shape[1]
        if C_in not in (1, 3):
            raise NotImplementedError(
                f"entry conv has {C_in} input channels; only 1 (grayscale-trained) "
                f"or 3 (RGB-trained) map onto a real DOM image's pixel channels"
            )

        if not (in_scale > 0.0 and out_scale > 0.0):
            raise AssertionError(
                f"entry quantization scales must be positive, got "
                f"input={in_scale}, output={out_scale}"
            )
        if not (0 <= self._input_zp <= 255 and 0 <= out_zp <= 255):
            raise AssertionError(
                f"entry uint8 zero-points are out of range: "
                f"input={self._input_zp}, output={out_zp}"
            )

        if input_is_prepared:
            if C_in != 3:
                raise AssertionError(
                    "prepared entry input must be one RGB-packed three-channel image"
                )
            norm_nodes = []
            for i, extract in enumerate(
                (self._EXTRACT_R, self._EXTRACT_G, self._EXTRACT_B)
            ):
                name = f"entry_norm{i}"
                self._add(
                    f'<feColorMatrix in="SourceGraphic" type="matrix" '
                    f'values="{extract}" result="{name}"/>'
                )
                norm_nodes.append(name)
            self.current_results = norm_nodes
            self.current_channels_count = C_in
            self.current_format = "grayscale"
            self.current_scale = in_scale
            self.current_zp = self._input_zp
            self.spatial_w, self.spatial_h = self.input_w, self.input_h
            self._update_filter_dims()
        else:
            norm_nodes = self._emit_entry_norms(C_in)
        slope = 1.0 / (255.0 * in_scale)

        results = []
        for c in range(C_out):
            divisor = out_scale / (in_scale * ws[c])
            bias = ((b[c] / out_scale) + out_zp) / 255.0
            name = f"entry_c{c}"
            if C_in == 1:
                k_str = " ".join(str(v) for v in np.flip(w[c, 0]).flatten())
                self._add(
                    f'<feConvolveMatrix in="{norm_nodes[0]}" order="3" kernelMatrix="{k_str}" '
                    f'divisor="{divisor:.8f}" edgeMode="none" preserveAlpha="true" '
                    f'bias="{bias:.8f}" result="{name}"/>'
                )
            else:
                # Signed per-partial conv + single 3-channel feColorMatrix
                # combine. Each input channel keeps ONE signed-kernel
                # feConvolveMatrix (kernelMatrix stays raw int8, no pos/neg
                # split -- same proven-exact style as emit_depthwise), each
                # using its OWN tightest per-partial range D_i (no shared/
                # common scale across the 3 input channels, unlike every
                # earlier mechanism). The 3 partials are packed into R/G/B
                # of one image (pure channel-copy + blend, no arithmetic,
                # no rounding cost) then ONE final feColorMatrix combines
                # all 3 with independently-derived coefficients D_0/D_1/D_2
                # plus bias in a single arithmetic step -- feColorMatrix's
                # row formula (a*R+b*G+c*B+d*A+e) is a native 3-input
                # linear combine, exactly matching 3 input channels, so no
                # feComposite reduction chain is needed at all. Verified
                # algebraically exact (pure-numpy identity check, diff
                # ~2.8e-17) before use. Measured (real Chrome, entry-conv-
                # only): MAE 0.1084/max-diff 2 vs the pos/neg-split
                # mechanism's 0.1599/3, and the plain baseline's 0.2554/3.
                x_max = min(1.0, slope)
                lowers, uppers, Ds = [], [], []
                partial_names = []
                for i in range(C_in):
                    ki = w[c, i].astype(np.float64) / divisor
                    lower = float(np.minimum(ki, 0).sum() * x_max)
                    upper = float(np.maximum(ki, 0).sum() * x_max)
                    D_i = max(upper - lower, 1e-12)
                    lowers.append(lower)
                    uppers.append(upper)
                    Ds.append(D_i)

                    k_str = " ".join(str(v) for v in np.flip(w[c, i]).flatten())
                    pname = f"{name}_p{i}"
                    self._add(
                        f'<feConvolveMatrix in="{norm_nodes[i]}" order="3" '
                        f'kernelMatrix="{k_str}" divisor="{divisor * D_i:.12f}" '
                        f'edgeMode="none" preserveAlpha="true" '
                        f'bias="{-lower / D_i:.12f}" result="{pname}"/>'
                    )
                    partial_names.append(pname)

                packed = [f"{name}_pack_r", f"{name}_pack_g", f"{name}_pack_b"]
                for pname, pack_name, mat in zip(
                    partial_names, packed, (self._PACK_R, self._PACK_G, self._PACK_B)
                ):
                    self._add(f'<feColorMatrix in="{pname}" type="matrix" values="{mat}" result="{pack_name}"/>')
                rg = f"{name}_pack_rg"
                self._add(f'<feBlend in="{packed[0]}" in2="{packed[1]}" mode="lighten" result="{rg}"/>')
                merged = f"{name}_merged"
                self._add(f'<feBlend in="{rg}" in2="{packed[2]}" mode="lighten" result="{merged}"/>')

                bias_total = sum(lowers) + bias
                final_values = (
                    f"{Ds[0]:.12f} {Ds[1]:.12f} {Ds[2]:.12f} 0 {bias_total:.12f}  "
                    f"0 0 0 0 0  0 0 0 0 0  0 0 0 0 1"
                )
                self._add(f'<feColorMatrix in="{merged}" type="matrix" values="{final_values}" result="{name}"/>')
            results.append(name)

        self.current_results = results
        self.current_channels_count = C_out
        self.current_format = "grayscale"
        self.current_scale = out_scale
        self.current_zp = out_zp
        entry_h, entry_w, _ = self.shapes["entry"]
        self.spatial_w, self.spatial_h = entry_w, entry_h
        self._update_filter_dims()

    # ---- depthwise 5x5 ---------------------------------------------------

    def emit_depthwise(self, qdw, prefix):
        w = qdw.weight().int_repr().numpy()
        ws = qdw.weight().q_per_channel_scales().numpy()
        b = qdw.bias().detach().numpy()
        out_scale = float(qdw.scale)
        in_scale = self.current_scale
        C = w.shape[0]

        from_packed = self.current_format == "packed_rgb"
        results = []
        for c in range(C):
            in_node = self.current_results[c // 3] if from_packed else self.current_results[c]
            k_str = " ".join(str(v) for v in np.flip(w[c, 0]).flatten())
            divisor = out_scale / (in_scale * ws[c])
            bias = (b[c] / out_scale) / 255.0
            name = f"{prefix}_dw_{c}"
            self._add(
                f'<feConvolveMatrix in="{in_node}" order="5" '
                f'kernelMatrix="{k_str}" divisor="{divisor:.8f}" edgeMode="none" '
                f'preserveAlpha="true" bias="{bias:.8f}" result="{name}"/>'
            )
            results.append(name)

        self.current_results = results
        self.current_channels_count = C
        self.current_format = "dw_rgb" if from_packed else "grayscale"
        self.current_scale = out_scale
        self.current_zp = 0

    # ---- pointwise (grouped 1x1) ------------------------------------------

    def emit_pointwise(self, qpw, prefix, shuffle_groups=None):
        self._ensure_packed(prefix + "_pw_in")

        w_f = qpw.weight().dequantize().numpy()
        b = qpw.bias().detach().numpy()
        out_scale = float(qpw.scale)
        in_scale = self.current_scale
        z = int(getattr(qpw, "zero_point", 0))

        C_out = w_f.shape[0]
        groups = qpw.groups
        out_per_group = C_out // groups

        if shuffle_groups is not None:
            G, Gstep = shuffle_groups, C_out // shuffle_groups

            def old_of(new_idx):
                return (new_idx % G) * Gstep + (new_idx // G)
        else:
            def old_of(new_idx):
                return new_idx

        num_out_packs = C_out // 3
        new_results = []
        for p in range(num_out_packs):
            old_channels = [old_of(p * 3 + k) for k in range(3)]
            slot_by_g = {}
            for k, old_ch in enumerate(old_channels):
                g = old_ch // out_per_group
                slot_by_g.setdefault(g, []).append((k, old_ch))

            partial_nodes = []
            for g, slots in sorted(slot_by_g.items()):
                in_node = self.current_results[g]
                mat_rows = ["0 0 0 0 0", "0 0 0 0 0", "0 0 0 0 0", "0 0 0 0 1"]
                for (k, old_ch) in slots:
                    r0 = (in_scale * w_f[old_ch, 0, 0, 0]) / out_scale
                    r1 = (in_scale * w_f[old_ch, 1, 0, 0]) / out_scale
                    r2 = (in_scale * w_f[old_ch, 2, 0, 0]) / out_scale
                    b_svg = (b[old_ch] / (out_scale * 255.0)) + (z / 255.0)
                    mat_rows[k] = f"{r0:.6f} {r1:.6f} {r2:.6f} 0 {b_svg:.6f}"
                v_matrix = "  ".join(mat_rows)
                partial_name = f"{prefix}_pw_p{p}_g{g}"
                self._add(f'<feColorMatrix in="{in_node}" result="{partial_name}" type="matrix" values="{v_matrix}" />')
                partial_nodes.append(partial_name)

            if len(partial_nodes) == 1:
                name = partial_nodes[0]
            else:
                cur = partial_nodes[0]
                for i in range(1, len(partial_nodes)):
                    r = f"{prefix}_pw_p{p}_bl{i}"
                    self._add(f'<feBlend in="{cur}" in2="{partial_nodes[i]}" mode="lighten" result="{r}"/>')
                    cur = r
                name = cur
            new_results.append(name)

        self.current_results = new_results
        self.current_channels_count = C_out
        self.current_format = "packed_rgb"
        self.current_scale = out_scale
        self.current_zp = z
        self._update_filter_dims()

    def emit_pointwise_grayscale(self, qpw, prefix):
        self._ensure_packed(prefix + "_pw_in")

        w_f = qpw.weight().dequantize().numpy()
        b = qpw.bias().detach().numpy()
        out_scale = float(qpw.scale)
        in_scale = self.current_scale
        z = int(getattr(qpw, "zero_point", 0))

        C_out = w_f.shape[0]
        groups = qpw.groups
        out_per_group = C_out // groups

        results = []
        for c in range(C_out):
            g = c // out_per_group
            in_node = self.current_results[g]
            r0 = (in_scale * w_f[c, 0, 0, 0]) / out_scale
            r1 = (in_scale * w_f[c, 1, 0, 0]) / out_scale
            r2 = (in_scale * w_f[c, 2, 0, 0]) / out_scale
            b_svg = (b[c] / (out_scale * 255.0)) + (z / 255.0)
            v_matrix = (f"{r0:.6f} {r1:.6f} {r2:.6f} 0 {b_svg:.6f}  "
                        f"{r0:.6f} {r1:.6f} {r2:.6f} 0 {b_svg:.6f}  "
                        f"{r0:.6f} {r1:.6f} {r2:.6f} 0 {b_svg:.6f}  "
                        f"0 0 0 1 0")
            name = f"{prefix}_pwg_c{c}"
            self._add(f'<feColorMatrix in="{in_node}" result="{name}" type="matrix" values="{v_matrix}" />')
            results.append(name)

        self.current_results = results
        self.current_channels_count = C_out
        self.current_format = "grayscale"
        self.current_scale = out_scale
        self.current_zp = z

    def emit_residual_grayscale_shuffled(self, saved_results, saved_scale, saved_zp,
                                          C_in, prefix, add_scale, shuffle_groups):
        C_out = self.current_channels_count
        k2 = (0.5 * self.current_scale) / add_scale
        k3 = (0.5 * saved_scale) / add_scale
        k4 = (-0.5 * self.current_scale * self.current_zp
              - 0.5 * saved_scale * saved_zp) / (add_scale * 255.0)

        saved_gray = []
        for p, in_node in enumerate(saved_results):
            for extract in (self._EXTRACT_R, self._EXTRACT_G, self._EXTRACT_B):
                if len(saved_gray) < C_in:
                    ch = f"{prefix}_sg_p{p}_c{len(saved_gray)}"
                    self._add(f'<feColorMatrix in="{in_node}" type="matrix" values="{extract}" result="{ch}"/>')
                    saved_gray.append(ch)

        res_gray = []
        for c in range(C_out):
            name = f"{prefix}_rg_c{c}"
            self._add(
                f'<feComposite in="{self.current_results[c]}" in2="{saved_gray[c]}" '
                f'operator="arithmetic" k1="0" k2="{k2:.6f}" k3="{k3:.6f}" k4="{k4:.6f}" '
                f'result="{name}"/>'
            )
            res_gray.append(name)

        G, Gstep = shuffle_groups, C_out // shuffle_groups
        shuffled_gray = [None] * C_out
        for p in range(C_out // 3):
            for k in range(3):
                i = p * 3 + k
                old_c = (i % G) * Gstep + (i // G)
                shuffled_gray[i] = res_gray[old_c]

        self.current_results = shuffled_gray
        self.current_channels_count = C_out
        self.current_format = "grayscale"
        self.current_scale = add_scale
        self.current_zp = 0
        self._update_filter_dims()

    def emit_block(self, block, prefix):
        stride = block.depthwise.stride[0] if hasattr(block.depthwise, "stride") else 1
        has_residual = (stride == 1) and (block.depthwise.in_channels == block.pointwise.out_channels)
        C_in = block.depthwise.in_channels
        C_out = block.pointwise.out_channels
        shuffle_groups = C_out // 3

        if has_residual:
            self._ensure_packed(prefix + "_save")
            saved_results = list(self.current_results)
            saved_scale, saved_zp = self.current_scale, self.current_zp
            self.emit_depthwise(block.depthwise, prefix)
            self.emit_pointwise_grayscale(block.pointwise, prefix)
            add_scale = self.block_scales.get(prefix, float(self.current_scale))
            self.emit_residual_grayscale_shuffled(
                saved_results, saved_scale, saved_zp, C_in, prefix, add_scale, shuffle_groups
            )
        else:
            self.emit_depthwise(block.depthwise, prefix)
            if prefix in self.split_after_depthwise_blocks:
                self.flush_filter(prefix + "_dw_split")
            self.emit_pointwise(block.pointwise, prefix, shuffle_groups=shuffle_groups)

    # ---- top-level backbone walk -------------------------------------------

    def generate(self, head):
        """
        Walks entry + features, emitting the backbone, then hands off to
        `head` (a ScorePixelHead) for the terminal decision stage. `head` is
        the ONLY thing that decides what the filter chain's final output is;
        this method asserts the last primitive added really is that decision
        node, so a leftover debug/inspection primitive can never silently
        become the effective output again.
        """
        entry_module = self.qmodel.entry
        if not hasattr(entry_module, "weight"):
            entry_module = next(iter(entry_module.children()))
        self.emit_entry(entry_module)

        for name, module in self.qmodel.features.named_children():
            if "MaxPool" in type(module).__name__:
                self.emit_maxpool_2x2(f"pool_{name}")
            elif hasattr(module, "depthwise") and hasattr(module, "pointwise"):
                self.emit_block(module, f"blk_{name}")

        terminal_name = head.emit(self)
        if self._last_result_name != terminal_name:
            raise AssertionError(
                f"Decode head's declared terminal node '{terminal_name}' is not the last "
                f"primitive emitted (last was '{self._last_result_name}'). A stray primitive "
                f"after the decision node would silently become the filter's real output."
            )
        self._close_filter()

    def generate_through_first_maxpool(self):
        """
        Consume an already validated RGB entry-norm image as SourceGraphic,
        then emit entry convolution, features[0], and the first MaxPool2d.
        The terminal output is the max-pooled channels packed into an RGB
        tile grid in cnn_pipeline_1.
        """
        entry_module = self.qmodel.entry
        if not hasattr(entry_module, "weight"):
            entry_module = next(iter(entry_module.children()))
        self.emit_entry(entry_module, input_is_prepared=True)

        found_pool = False
        for name, module in self.qmodel.features.named_children():
            if "MaxPool" in type(module).__name__:
                self.emit_maxpool_2x2(f"pool_{name}", terminal=True)
                found_pool = True
                break
            if hasattr(module, "depthwise") and hasattr(module, "pointwise"):
                self.emit_block(module, f"blk_{name}")
        if not found_pool:
            raise AssertionError("model.features contains no MaxPool2d")

    def generate_through_entry_conv(self):
        """
        Consume the already validated RGB entry-norm image, emit only the
        quantized entry convolution, and stop with its channels packed into
        an RGB tile grid.  This deliberately excludes features[0].
        """
        entry_module = self.qmodel.entry
        if not hasattr(entry_module, "weight"):
            entry_module = next(iter(entry_module.children()))
        self.emit_entry(entry_module, input_is_prepared=True)
        self._pack_final_grid("entry_conv_terminal")
        self._close_filter()

#: Average via a balanced merge tree instead of one big feConvolveMatrix.
#: Set False to restore the original single-convolution path for A/B measurement.
USE_BALANCED_POOL = True

#: How each axis average inside the pooling stage is emitted.
#:
#:   "separable"  one 1-D box feConvolveMatrix per axis (DEFAULT).
#:   "tree"       balanced arithmetic merge tree (the old path, kept for A/B).
#:
#: Both compute the same mean over the same window. They differ in how many
#: 8-bit intermediate stores the browser has to make: ceil(log2(count)) for the
#: tree (5 for 22, 5 for 27, so ~10 across both axes) versus 1 per axis.
#:
#: That matters because the two render paths do not carry those stores at the
#: same precision. Measured on the face chain (`experiments/_n2_depth.py`,
#: 2026-08-08, Chrome 151): filters 1-5 agree between the SVG-rasterizer/blob
#: path and the CSS `filter:` path to within +-0.02 mean with symmetric jitter,
#: but this pooling filter alone drifts -0.83 codes per cell, one-sided, in the
#: CSS path -- every level of the tree truncates instead of rounding, and the
#: deficit compounds down the tree. Env override so the A/B needs no code edit.
#:
#: Measured both ways, 20 face probes, Chrome 151 (`experiments/STATUS.md`):
#: separable gives pooled MAE 0.0885 on the native <img> + CSS `filter:` page and
#: 0.0807 through the blob reader, against 0.78 and 0.3047 for the tree. It is a
#: strict improvement in BOTH render paths, which is why it is the default.
POOL_AXIS_MODE = os.environ.get("SVGCNN_POOL_AXIS_MODE", "separable")


def _emit_axis_average(gen, source, prefix, count, axis, region):
    """
    Mean of `count` consecutive pixels along one axis, via a balanced binary
    merge tree of arithmetic composites.

    Why not one feConvolveMatrix: Chrome collapses large box kernels toward
    zero. This model's tile is 22x27 = a 594-tap kernel, and it collapsed
    completely -- every pack read back as a constant (4,0,0) regardless of
    input, while the pre-pool feature map was verifiably correct. The cup
    detector hit the same wall at 144 taps and solved it the same way; its
    `_emit_balanced_box12` hardcodes 12x12 and its 3->6->12 doubling schedule
    only closes on 12, so it cannot be reused at 22x27. This generalizes it to
    any count.

    Offsets are POSITIVE, so the window mean converges at the LAST position of
    each window -- i.e. the tile's bottom-right corner reads only that tile's
    own pixels and never leaks across the seam into its neighbour. That is the
    same convention macos.py relies on when it compacts from
    (gx*tile + tile-1, gy*tile + tile-1).

    Arithmetic depth is ceil(log2(count)) 8-bit stores (5 for 22, 5 for 27),
    versus count-1 for a naive sequential chain.
    """
    if count < 1:
        raise AssertionError(f"{prefix}: count must be >= 1, got {count}")
    if axis not in ("x", "y"):
        raise AssertionError(f"{prefix}: axis must be 'x' or 'y', got {axis!r}")
    if count == 1:
        return source

    if POOL_AXIS_MODE == "separable":
        # One 1-D box kernel: the same window, one 8-bit store instead of
        # ceil(log2(count)). `targetX/targetY = count-1` reads
        # source[p-(count-1) .. p], so the mean still converges at the LAST
        # position of the window -- identical to the tree's positive-offset
        # convention, which the compaction step below depends on. Small kernels
        # only (22 and 27 taps); the collapse that forced the tree was a 2-D
        # 594-tap kernel, and cup's wall was at 144.
        order = f"{count} 1" if axis == "x" else f"1 {count}"
        target = (f'targetX="{count - 1}" targetY="0"' if axis == "x"
                  else f'targetX="0" targetY="{count - 1}"')
        name = f"{prefix}_box{count}"
        gen._add(
            f'<feConvolveMatrix in="{source}" order="{order}" '
            f'kernelMatrix="{" ".join(["1"] * count)}" divisor="{count}" '
            f'bias="0" {target} edgeMode="none" preserveAlpha="true" '
            f'{region} result="{name}"/>'
        )
        return name

    # Leaves: sample i is the source translated by +i, so position p sees the
    # original pixel p-i. Translation only -- no arithmetic, no precision cost.
    level = []
    for i in range(count):
        if i == 0:
            level.append((source, 1))
            continue
        name = f"{prefix}_s{i}"
        dx = f"${{{i}/dpr}}" if axis == "x" else "0"
        dy = "0" if axis == "x" else f"${{{i}/dpr}}"
        gen._add(f'<feOffset in="{source}" dx="{dx}" dy="{dy}" {region} result="{name}"/>')
        level.append((name, 1))

    rnd = 0
    while len(level) > 1:
        nxt = []
        for i in range(0, len(level) - 1, 2):
            (na, wa), (nb, wb) = level[i], level[i + 1]
            out = f"{prefix}_r{rnd}_{i // 2}"
            total = wa + wb
            gen._add(
                f'<feComposite in="{na}" in2="{nb}" operator="arithmetic" '
                f'k1="0" k2="{wa / total:.12f}" k3="{wb / total:.12f}" k4="0" '
                f'{region} result="{out}"/>'
            )
            nxt.append((out, total))
        if len(level) % 2:                      # odd one out rides to next round
            nxt.append(level[-1])
        level, rnd = nxt, rnd + 1

    name, weight = level[0]
    if weight != count:
        raise AssertionError(f"{prefix}: merged weight {weight} != count {count}")
    return name


def emit_pooled_grid(gen, prefix, cell_size=1):
    """
    Average-pools each RGB-packed tile (the SVG equivalent of
    AdaptiveAvgPool2d(1,1)) and merges the per-pack averages into one (cols x rows) grid
    of `cell_size` x `cell_size` blocks. Shared by `ScorePixelHead` (which
    needs exact 1x1 placement -- its own downstream feConvolveMatrix reads
    the grid at `order="cols rows"`, so `cell_size` must stay 1 there) and
    `FeatureMapProbeHead` (which stops here and can use a larger `cell_size`
    purely so each activation pack is a visible, screenshot-legible block).

    Returns (canvas_result_name, num_packs, cols, rows).
    """
    gen._ensure_packed(prefix + "_prep")
    num_packs = len(gen.current_results)
    tile_w, tile_h = gen.spatial_w, gen.spatial_h
    cols, rows = choose_grid(num_packs)

    if not USE_BALANCED_POOL:
        # Original path: one feConvolveMatrix box filter per tile. Kept only
        # for A/B measurement -- at 22x27 (594 taps) Chrome collapses this to a
        # constant. See _emit_axis_average.
        coeff = 1.0 / float(tile_w * tile_h)
        avg_kernel = " ".join([f"{coeff:.12f}"] * (tile_w * tile_h))
        pixels = []
        for p, node in enumerate(gen.current_results):
            avg = f"{prefix}_avg_{p}"
            gen._add(
                f'<feConvolveMatrix in="{node}" order="{tile_w} {tile_h}" '
                f'kernelMatrix="{avg_kernel}" divisor="1" bias="0" targetX="0" targetY="0" '
                f'edgeMode="none" preserveAlpha="true" result="{avg}"/>'
            )
            gx, gy = p % cols, p // cols
            px = f"{prefix}_pixel_{p}"
            dx, dy = gx * cell_size, gy * cell_size
            gen._add(
                f'<feOffset in="{avg}" dx="${{{dx}/dpr}}" dy="${{{dy}/dpr}}" '
                f'x="${{{dx}/dpr}}" y="${{{dy}/dpr}}" width="${{{cell_size}/dpr}}" '
                f'height="${{{cell_size}/dpr}}" result="{px}"/>'
            )
            pixels.append(f'<feMergeNode in="{px}"/>')
        canvas = f"{prefix}_canvas"
        gen._add(f'<feMerge result="{canvas}">' + "".join(pixels) + "</feMerge>")
    else:
        # macos.py's structure: reassemble the per-pack nodes into ONE canvas,
        # average that canvas once, then compact each tile's corner pixel.
        # Averaging once instead of per-pack is ~128x fewer primitives here.
        canvas_w, canvas_h = cols * tile_w, rows * tile_h
        full_region = (f'x="${{0/dpr}}" y="${{0/dpr}}" width="${{{canvas_w}/dpr}}" '
                       f'height="${{{canvas_h}/dpr}}"')
        placed = []
        for p, node in enumerate(gen.current_results):
            gx, gy = p % cols, p // cols
            pos = f"{prefix}_pre_avg_{p}"
            gen._add(
                f'<feOffset in="{node}" dx="${{{gx * tile_w}/dpr}}" '
                f'dy="${{{gy * tile_h}/dpr}}" {full_region} result="{pos}"/>'
            )
            placed.append(f'<feMergeNode in="{pos}"/>')
        full = f"{prefix}_full_canvas"
        gen._add(f'<feMerge {full_region} result="{full}">'
                 + "".join(placed) + "</feMerge>")

        # macos.py closes the filter here -- after packing, BEFORE averaging --
        # giving the reduction a clean rasterization boundary of its own rather
        # than appending it to the backbone's already-large final filter.
        gen.current_filter_w = max(gen.current_filter_w, canvas_w)
        gen.current_filter_h = max(gen.current_filter_h, canvas_h)
        gen.global_max_w = max(gen.global_max_w, canvas_w)
        gen.global_max_h = max(gen.global_max_h, canvas_h)
        gen._close_filter()
        gen._new_filter()
        gen.current_filter_w, gen.current_filter_h = canvas_w, canvas_h
        src = "SourceGraphic"

        avg_x = _emit_axis_average(gen, src, f"{prefix}_ax", tile_w, "x", full_region)
        avg_xy = _emit_axis_average(gen, avg_x, f"{prefix}_ay", tile_h, "y", full_region)

        # Each tile's mean now sits at its bottom-right corner; move it to the
        # tile's grid cell. The compaction merge needs an explicit region: the
        # grid (cols x rows) is wider than the injected default would be, and
        # anything outside that default box is silently dropped.
        pixels = []
        for p in range(num_packs):
            gx, gy = p % cols, p // cols
            src_x, src_y = gx * tile_w + (tile_w - 1), gy * tile_h + (tile_h - 1)
            dst_x, dst_y = gx * cell_size, gy * cell_size
            px = f"{prefix}_pixel_{p}"
            gen._add(
                f'<feOffset in="{avg_xy}" dx="${{{dst_x - src_x}/dpr}}" '
                f'dy="${{{dst_y - src_y}/dpr}}" x="${{{dst_x}/dpr}}" y="${{{dst_y}/dpr}}" '
                f'width="${{{cell_size}/dpr}}" height="${{{cell_size}/dpr}}" result="{px}"/>'
            )
            pixels.append(f'<feMergeNode in="{px}"/>')
        canvas = f"{prefix}_canvas"
        grid_w, grid_h = cols * cell_size, rows * cell_size
        gen._add(
            f'<feMerge x="${{0/dpr}}" y="${{0/dpr}}" width="${{{grid_w}/dpr}}" '
            f'height="${{{grid_h}/dpr}}" result="{canvas}">' + "".join(pixels) + "</feMerge>"
        )

    # The enclosing <filter>'s declared width/height (gen.current_filter_w/h,
    # captured into gen._filters when _close_filter() runs) was last set by
    # the backbone's own _update_filter_dims() calls, sized for THAT stage's
    # spatial tiles -- not for this grid's cell_size, which can be much
    # bigger (FeatureMapProbeHead uses cell_size=20 purely for legibility).
    # Without growing it here, anything placed beyond the stale bounding box
    # gets clipped by the browser: the grid renders correctly but only up to
    # wherever the old (too-small) canvas cuts off.
    grid_w, grid_h = cols * cell_size, rows * cell_size
    gen.current_filter_w = max(gen.current_filter_w, grid_w)
    gen.current_filter_h = max(gen.current_filter_h, grid_h)
    gen.global_max_w = max(gen.global_max_w, grid_w)
    gen.global_max_h = max(gen.global_max_h, grid_h)

    return canvas, num_packs, cols, rows


class FeatureMapProbeHead:
    """
    Diagnostic terminal stage: stops right after backbone + average-pooling,
    exposing the pooled (cols x rows) grid of RGB-packed activation pixels
    directly instead of reducing it to a match/no-match score. Meant for
    visually/numerically comparing the SVG-compiled backbone's output
    against the real PyTorch model's pooled activation for the same image
    (see `capture_pooled_activation`), independent of whatever decision
    logic sits on top -- if this matches, the backbone compilation itself is
    correct regardless of what the scoring head does.

    `cell_size` blows up each 1-pack pixel into a `cell_size` x `cell_size`
    solid block (only "correctness by construction" here -- the true
    per-pack average is a single feConvolveMatrix output pixel; replicating
    it across a block is purely so a screenshot is legible, not a change in
    what's being measured).
    """

    def __init__(self, cell_size=20):
        self.cell_size = cell_size

    def emit(self, gen):
        canvas, self.num_packs, self.cols, self.rows = emit_pooled_grid(
            gen, "probe", cell_size=self.cell_size
        )
        return canvas

    def output_size(self):
        return self.cols * self.cell_size, self.rows * self.cell_size

    def final_filter_xml(self, output_w, output_h, threshold=0.5):
        # Identity pass-through: relay the pooled grid unmodified so its raw
        # activation-intensity pixels can be inspected, not thresholded/recolored.
        return f"""
            <filter id="neural-logic-pipeline"
                    x="0" y="0" width="${{{output_w}/dpr}}" height="${{{output_h}/dpr}}"
                    filterUnits="userSpaceOnUse" primitiveUnits="userSpaceOnUse">
                <feOffset in="SourceGraphic" dx="0" dy="0" result="probe_passthrough"/>
            </filter>
"""


class EmbeddingLogitsHead:
    """
    Two-tile verification head. Same fused kernel as ScorePixelHead
    (`w_eff = W_embedding.T @ centroid`), but it never materializes the signed
    score as a stored pixel.

    Why this exists. ScorePixelHead stores `score_pos` and `score_neg` as 8-bit
    channels, then combines them as `pos - neg + bias + 0.5` and stores THAT
    too. Measured against 400 real pairs, `score_pos` reaches 5.70 and
    `score_neg` 4.36 -- 795 of 800 branch values overflow [0,1]. Both pin at
    1.0, their difference collapses, and end-to-end AUC falls to 0.509, i.e.
    chance. Even with the branch overflow fixed, `pos - neg + 0.5` still spans
    [-0.23, 1.45] and clips at both ends, so the +0.5 pedestal has to go as
    well.

    This head places `score_pos` at (0,0) and `score_neg` at (cols,0) and
    defers the subtraction to the terminal filter's ALPHA channel, where it
    happens once, at gain K, with no intermediate store. That is the same
    structure macos.py uses for cat-vs-dog and the cup detector's
    ClassLogitsHead uses for its two logits.

    Requires a kernel built with `bound_mode="branch"` so each branch
    individually fits [0,1]; it asserts that rather than trusting it.

    Offline-validated against `face_pooled_capture.csv` (400 real pairs):
    AUC 0.9503 with 397 distinct scores, versus 0.5088 with 104 for the
    stored-difference form.
    """

    def __init__(self, kernel_pos, kernel_neg, bias_shift,
                 positive_label="MATCH", negative_label="NO MATCH",
                 positive_color="white", negative_color="black"):
        self.kernel_pos = np.asarray(kernel_pos, dtype=float)
        self.kernel_neg = np.asarray(kernel_neg, dtype=float)
        self.bias_shift = float(bias_shift)
        self.positive_label = positive_label
        self.negative_label = negative_label
        self.positive_color = positive_color
        self.negative_color = negative_color

    def emit(self, gen):
        canvas, num_packs, cols, rows = emit_pooled_grid(gen, "head")
        if len(self.kernel_pos) != num_packs or len(self.kernel_neg) != num_packs:
            raise AssertionError(
                f"kernel length {len(self.kernel_pos)} does not match "
                f"{num_packs} RGB packs ({num_packs * 3} channels)"
            )
        self.cols, self.rows = cols, rows

        for ch, mat in (("R", "1 0 0 0 0  1 0 0 0 0  1 0 0 0 0  0 0 0 1 0"),
                        ("G", "0 1 0 0 0  0 1 0 0 0  0 1 0 0 0  0 0 0 1 0"),
                        ("B", "0 0 1 0 0  0 0 1 0 0  0 0 1 0 0  0 0 0 1 0")):
            gen._add(f'<feColorMatrix in="{canvas}" type="matrix" '
                     f'values="{mat}" result="head_{ch}"/>')

        for sign, kernel in (("pos", self.kernel_pos), ("neg", self.kernel_neg)):
            names = []
            for ch_idx, ch_name in enumerate("RGB"):
                k = " ".join(f"{float(v):.8f}" for v in kernel[:, ch_idx][::-1])
                name = f"{sign}_conv_{ch_name}"
                gen._add(
                    f'<feConvolveMatrix in="head_{ch_name}" order="{cols} {rows}" '
                    f'kernelMatrix="{k}" divisor="1" bias="0" targetX="0" targetY="0" '
                    f'edgeMode="none" preserveAlpha="true" result="{name}"/>'
                )
                names.append(name)
            gen._add(f'<feComposite in="{names[0]}" in2="{names[1]}" '
                     f'operator="arithmetic" k1="0" k2="1" k3="1" k4="0" '
                     f'result="{sign}_rg"/>')
            gen._add(f'<feComposite in="{sign}_rg" in2="{names[2]}" '
                     f'operator="arithmetic" k1="0" k2="1" k3="1" k4="0" '
                     f'result="score_{sign}"/>')

        # Park the negative branch at x=cols so both survive as separate,
        # individually-in-range pixels. No subtraction here -- that is the
        # whole point.
        gen._add(
            f'<feOffset in="score_neg" dx="${{{cols}/dpr}}" dy="0" '
            f'x="${{{cols}/dpr}}" y="0" width="${{{cols}/dpr}}" '
            f'height="${{{rows}/dpr}}" result="score_neg_shifted"/>'
        )
        # Declare the region explicitly: `gen._add` injects
        # x=0 y=0 width=spatial_w height=spatial_h on anything without its own
        # `x=`, which for face is 22x27 -- and the negative branch above is
        # declared at x=cols..2*cols (16..31), so the injected region truncated
        # it at x=21. Measured before this fix: the rendered raster read
        # 155 141 133 113 107 96 across x=16..21 and then ZERO from x=22 on.
        # The pair spans 2*cols x rows by construction, which is exactly what
        # `output_size()` reports.
        gen._add(f'<feMerge x="${{0/dpr}}" y="${{0/dpr}}" '
                 f'width="${{{2 * cols}/dpr}}" height="${{{rows}/dpr}}" '
                 f'result="score_pair">'
                 '<feMergeNode in="score_pos"/>'
                 '<feMergeNode in="score_neg_shifted"/>'
                 '</feMerge>')
        return "score_pair"

    def output_size(self):
        return 2 * self.cols, self.rows

    def final_filter_xml(self, output_w=200, output_h=200, threshold=0.5):
        """
        Decision = (pos - neg + bias_shift) > (threshold - 0.5), evaluated once
        in alpha at gain K. `threshold` keeps ScorePixelHead's convention where
        0.5 means "no offset", so the caller's existing 0.5 still means the
        natural operating point.

        `color-interpolation-filters="sRGB"` is load-bearing and was missing.
        Without it the filter defaults to linearRGB while every other filter in
        the face chain declares sRGB, so `pos` and `neg` arrive gamma-decoded
        while `offset` stays calibrated in sRGB code units, and the comparison
        is made between quantities in different domains. Cup's `ClassLogitsHead`
        always declared it, and its alpha row is a pure two-channel comparison
        with no additive constant -- a monotone transform preserves the sign of
        a difference -- which is why the same omission never showed up there.
        Measured on a synthetic sweep (`experiments/probe_face_terminal.py`):
        at bias_shift 0.05 the decision boundary sat at pos=105 without the
        attribute and at pos=108 with it, where 108 is the closed form
        `pos = neg - 255*bias_shift`.
        """
        K = 1000.0
        offset = K * (self.bias_shift - (threshold - 0.5))
        cols = getattr(self, "cols", 16)
        return f"""
            <filter id="neural-logic-pipeline"
                    x="0" y="0" width="${{{output_w}/dpr}}" height="${{{output_h}/dpr}}"
                    filterUnits="userSpaceOnUse" primitiveUnits="userSpaceOnUse"
                    color-interpolation-filters="sRGB">

                <feColorMatrix in="SourceGraphic" type="matrix" result="posOnly" values="
                    1 0 0 0 0
                    0 0 0 0 0
                    0 0 0 0 0
                    0 0 0 1 0" />

                <feOffset in="SourceGraphic" dx="${{{-cols}/dpr}}" dy="0" result="negMoved" />

                <feColorMatrix in="negMoved" type="matrix" result="negOnly" values="
                    0 0 0 0 0
                    1 0 0 0 0
                    0 0 0 0 0
                    0 0 0 1 0" />

                <feBlend in="posOnly" in2="negOnly" mode="lighten" result="pair" />

                <feColorMatrix in="pair" type="matrix" result="matchMask" values="
                    0 0 0 0 0
                    0 0 0 0 0
                    0 0 0 0 0
                    {K:.0f} {-K:.0f} 0 0 {offset:.6f}" />

                <feOffset in="matchMask" dx="0" dy="0" x="0" y="0"
                          width="${{1/dpr}}" height="${{1/dpr}}" result="matchMaskCropped" />
                <feTile in="matchMaskCropped" result="tiledMask" />
                <feFlood flood-color="{self.positive_color}" flood-opacity="1" result="colorMatch" />
                <feFlood flood-color="{self.negative_color}" flood-opacity="1" result="colorNoMatch" />
                <feComposite in="colorMatch" in2="tiledMask" operator="in" result="greenPart" />
                <feComposite in="colorNoMatch" in2="tiledMask" operator="out" result="redPart" />
                <feMerge>
                    <feMergeNode in="redPart" />
                    <feMergeNode in="greenPart" />
                </feMerge>
            </filter>
"""


    def code_tile_filter_xml(self, size=200):
        """Emit the two BRANCH CODES as a uniform tile instead of a decision.

        Why this exists. On the `backdrop-filter` page shape a partial raster
        does not see the stack below it, so the 1x1 reads that `run_face_css_*`
        use to recover `pos` and `neg` come back black. Only a whole-tile read
        is sound. `final_filter_xml` already crops the packed score pixel to 1x1
        and `feTile`s it across the region -- it just floods a colour over it
        afterwards. Stopping at the tile leaves every pixel carrying `pos` in R
        and `neg` in G, so a legal whole-tile read recovers the exact 8-bit
        codes and the backdrop path becomes measurable rather than merely
        binary.

        That also gives a validity check the decision colours cannot: the tile
        must be UNIFORM. A non-zero per-channel standard deviation means the
        render was torn or the crop missed, not that the score was unusual.

        Deliberately a separate method: `final_filter_xml` is what the validated
        cup / cats-dogs / `run_face_xo100` pages render, and it is not touched.
        Both share `id="neural-logic-pipeline"` so page CSS is identical.

        `color-interpolation-filters="sRGB"` is load-bearing here for the same
        reason it is there -- without it the branches arrive gamma-decoded and
        the codes are not the ones the rest of the pipeline computed.
        """
        cols = getattr(self, "cols", 16)
        return f"""
            <filter id="neural-logic-pipeline"
                    x="0" y="0" width="${{{size}/dpr}}" height="${{{size}/dpr}}"
                    filterUnits="userSpaceOnUse" primitiveUnits="userSpaceOnUse"
                    color-interpolation-filters="sRGB">

                <feColorMatrix in="SourceGraphic" type="matrix" result="posOnly" values="
                    1 0 0 0 0
                    0 0 0 0 0
                    0 0 0 0 0
                    0 0 0 1 0" />

                <feOffset in="SourceGraphic" dx="${{{-cols}/dpr}}" dy="0" result="negMoved" />

                <feColorMatrix in="negMoved" type="matrix" result="negOnly" values="
                    0 0 0 0 0
                    1 0 0 0 0
                    0 0 0 0 0
                    0 0 0 1 0" />

                <feBlend in="posOnly" in2="negOnly" mode="lighten" result="pair" />

                <feOffset in="pair" dx="0" dy="0" x="0" y="0"
                          width="${{1/dpr}}" height="${{1/dpr}}" result="pairCropped" />
                <feTile in="pairCropped" result="tiledPair" />

                <!-- Force alpha to 1 and clear B: the tile is read off a
                     screenshot composited over black, so a non-opaque pixel
                     would come back scaled by its own alpha. -->
                <feColorMatrix in="tiledPair" type="matrix" result="codes" values="
                    1 0 0 0 0
                    0 1 0 0 0
                    0 0 0 0 0
                    0 0 0 0 1" />
            </filter>
"""


class ScorePixelHead:
    """
    Terminal decision stage: reduces the final pooled activation grid to a
    single scalar score pixel via a linear kernel (split into non-negative
    positive/negative components, SVG has no signed color channels), then
    exposes that pixel for thresholding by `final_filter_xml`.

    One implementation serves both:
      - N-way classification (kernel = class_a_weights - class_b_weights)
      - embedding similarity / face verification
        (kernel = W_embedding^T @ centroid, see compute_embedding_score_kernel)
    Whoever builds the kernel owns the semantics; this class only knows how
    to turn "linear kernel over the pooled activation" into "one score pixel".
    """

    def __init__(self, kernel_pos, kernel_neg, bias_shift,
                 positive_label="MATCH", negative_label="NO MATCH",
                 positive_color="white", negative_color="black"):
        self.kernel_pos = np.asarray(kernel_pos, dtype=float)
        self.kernel_neg = np.asarray(kernel_neg, dtype=float)
        self.bias_shift = float(bias_shift)
        self.positive_label = positive_label
        self.negative_label = negative_label
        self.positive_color = positive_color
        self.negative_color = negative_color

    def emit(self, gen):
        canvas, num_packs, cols, rows = emit_pooled_grid(gen, "head")
        if len(self.kernel_pos) != num_packs or len(self.kernel_neg) != num_packs:
            raise AssertionError(
                f"kernel length {len(self.kernel_pos)} does not match "
                f"{num_packs} RGB packs ({num_packs * 3} channels) at the pooling stage"
            )

        gen._add(f'<feColorMatrix in="{canvas}" type="matrix" values="1 0 0 0 0  1 0 0 0 0  1 0 0 0 0  0 0 0 1 0" result="head_R"/>')
        gen._add(f'<feColorMatrix in="{canvas}" type="matrix" values="0 1 0 0 0  0 1 0 0 0  0 1 0 0 0  0 0 0 1 0" result="head_G"/>')
        gen._add(f'<feColorMatrix in="{canvas}" type="matrix" values="0 0 1 0 0  0 0 1 0 0  0 0 1 0 0  0 0 0 1 0" result="head_B"/>')

        for sign, kernel in (("pos", self.kernel_pos), ("neg", self.kernel_neg)):
            names = []
            for ch_idx, ch_name in enumerate("RGB"):
                k = " ".join(f"{float(v):.8f}" for v in kernel[:, ch_idx][::-1])
                name = f"{sign}_conv_{ch_name}"
                gen._add(
                    f'<feConvolveMatrix in="head_{ch_name}" order="{cols} {rows}" '
                    f'kernelMatrix="{k}" divisor="1" bias="0" targetX="0" targetY="0" '
                    f'edgeMode="none" preserveAlpha="true" result="{name}"/>'
                )
                names.append(name)
            gen._add(f'<feComposite in="{names[0]}" in2="{names[1]}" operator="arithmetic" k1="0" k2="1" k3="1" k4="0" result="{sign}_rg"/>')
            gen._add(f'<feComposite in="{sign}_rg" in2="{names[2]}" operator="arithmetic" k1="0" k2="1" k3="1" k4="0" result="score_{sign}"/>')

        k4_val = 0.5 + self.bias_shift
        gen._add(
            f'<feComposite in="score_pos" in2="score_neg" operator="arithmetic" '
            f'k1="0" k2="1" k3="-1" k4="{k4_val:.8f}" result="score_shifted"/>'
        )
        return "score_shifted"

    def final_filter_xml(self, output_w=200, output_h=200, threshold=0.5):
        K = 1000.0
        neg_t = -K * threshold
        return f"""
            <filter id="neural-logic-pipeline"
                    x="0" y="0" width="${{{output_w}/dpr}}" height="${{{output_h}/dpr}}"
                    filterUnits="userSpaceOnUse" primitiveUnits="userSpaceOnUse">
                <feColorMatrix in="SourceGraphic" type="matrix" result="matchMask" values="
                    0 0 0 0 0
                    0 0 0 0 0
                    0 0 0 0 0
                    {K:.0f} 0 0 0 {neg_t:.4f}" />
                <feOffset in="matchMask" dx="0" dy="0" x="0" y="0"
                          width="${{1/dpr}}" height="${{1/dpr}}" result="matchMaskCropped" />
                <feTile in="matchMaskCropped" result="tiledMask" />
                <feFlood flood-color="{self.positive_color}" flood-opacity="1" result="colorMatch" />
                <feFlood flood-color="{self.negative_color}" flood-opacity="1" result="colorNoMatch" />
                <feComposite in="colorMatch" in2="tiledMask" operator="in" result="greenPart" />
                <feComposite in="colorNoMatch" in2="tiledMask" operator="out" result="redPart" />
                <feMerge>
                    <feMergeNode in="redPart" />
                    <feMergeNode in="greenPart" />
                </feMerge>
            </filter>
"""


def capture_pooled_activation(quantized_model, image_tensor):
    """
    Runs one image through `quantized_model` and returns the post-pool,
    per-channel activation in the same [0,1] "int8 value / 255" units
    ScorePixelHead's pooled-canvas pixels carry -- i.e. what a calibration
    sample for `compute_embedding_score_kernel` needs to look like.
    """
    captured = {}

    def hook(_module, _inp, out):
        captured["out"] = out

    h = quantized_model.pool.register_forward_hook(hook)
    with torch.no_grad():
        quantized_model(image_tensor)
    h.remove()

    t = captured["out"]
    if hasattr(t, "int_repr"):
        p = t.int_repr().numpy().astype(np.float64) / 255.0
    else:
        p = t.detach().numpy().astype(np.float64)
    return p.reshape(-1)


def capture_entry_norm_activation(quantized_model, image_tensor):
    """
    Capture exactly what the quantized entry convolution receives and return
    its three centered input channels in the RGB [0,1] representation used by
    render_entry_norm_probe_html: (q_input - input_zero_point) / 255.
    """
    entry_leaf = _resolve_leaf_module(quantized_model.entry)
    captured = {}

    def pre_hook(_module, args):
        captured["input"] = args[0]

    h = entry_leaf.register_forward_pre_hook(pre_hook)
    with torch.no_grad():
        quantized_model(image_tensor)
    h.remove()

    t = captured["input"]
    if not getattr(t, "is_quantized", False):
        raise AssertionError(
            "entry convolution input is not quantized; cannot construct the "
            "raw entry-norm ground truth"
        )
    centered = (
        t.int_repr().numpy()[0].astype(np.int32) - int(t.q_zero_point())
    )
    if centered.min() < 0 or centered.max() > 255:
        raise AssertionError(
            f"centered entry input cannot be represented as RGB uint8: "
            f"range=[{centered.min()}, {centered.max()}]"
        )
    return np.transpose(centered.astype(np.float64) / 255.0, (1, 2, 0))


def capture_entry_conv_activation(quantized_model, image_tensor):
    """Capture raw uint8 codes produced by the quantized entry convolution."""
    entry_leaf = _resolve_leaf_module(quantized_model.entry)
    captured = {}

    def hook(_module, _inp, out):
        captured["output"] = out

    h = entry_leaf.register_forward_hook(hook)
    with torch.no_grad():
        quantized_model(image_tensor)
    h.remove()

    t = captured["output"]
    if not getattr(t, "is_quantized", False):
        raise AssertionError("entry convolution output is not quantized")
    values = t.int_repr().numpy()[0].astype(np.uint8)
    return np.transpose(values, (1, 2, 0))


def audit_entry_quantization(quantized_model, image_tensor):
    """
    Independently reproduce the quantized entry convolution from the exact
    runtime integer input, integer weights, per-channel scales, fused bias,
    and output qparams. Returns JSON-serializable diagnostics.

    A perfect or +/-1 result proves the model qparams and integer equation;
    larger errors mean the SVG must not be investigated until this audit is
    corrected.
    """
    entry_leaf = _resolve_leaf_module(quantized_model.entry)
    captured = {}

    def pre_hook(_module, args):
        captured["input"] = args[0]

    def post_hook(_module, _inp, out):
        captured["output"] = out

    h_pre = entry_leaf.register_forward_pre_hook(pre_hook)
    h_post = entry_leaf.register_forward_hook(post_hook)
    with torch.no_grad():
        quantized_model(image_tensor)
    h_pre.remove()
    h_post.remove()

    qin = captured["input"]
    qout = captured["output"]
    if not qin.is_quantized or not qout.is_quantized:
        raise AssertionError("entry audit requires quantized input and output")

    qw = entry_leaf.weight()
    if qw.qscheme() not in (
        torch.per_channel_affine,
        torch.per_channel_symmetric,
    ):
        raise AssertionError(
            f"entry audit requires per-channel weights, got {qw.qscheme()}"
        )

    input_scale = float(qin.q_scale())
    input_zp = int(qin.q_zero_point())
    output_scale = float(qout.q_scale())
    output_zp = int(qout.q_zero_point())
    weight_scales = qw.q_per_channel_scales().detach().cpu().numpy()
    weight_zps = qw.q_per_channel_zero_points().detach().cpu().numpy()

    x_codes = qin.int_repr().detach().cpu().to(torch.float64)
    w_codes = qw.int_repr().detach().cpu().to(torch.float64)
    x_centered = x_codes - input_zp
    w_centered = w_codes - torch.from_numpy(weight_zps).to(
        torch.float64
    ).reshape(-1, 1, 1, 1)

    integer_acc = torch.nn.functional.conv2d(
        x_centered,
        w_centered,
        bias=None,
        stride=entry_leaf.stride,
        padding=entry_leaf.padding,
        dilation=entry_leaf.dilation,
        groups=entry_leaf.groups,
    )
    real = integer_acc * torch.from_numpy(
        input_scale * weight_scales
    ).to(torch.float64).reshape(1, -1, 1, 1)
    bias = entry_leaf.bias()
    if bias is not None:
        real += bias.detach().cpu().to(torch.float64).reshape(1, -1, 1, 1)

    manual_codes = torch.round(real / output_scale) + output_zp
    is_relu = "relu" in type(entry_leaf).__name__.lower()
    manual_codes = manual_codes.clamp(output_zp if is_relu else 0, 255)
    actual_codes = qout.int_repr().detach().cpu().to(torch.float64)
    error = manual_codes - actual_codes
    abs_error = error.abs()

    return {
        "entry_module_type": type(entry_leaf).__name__,
        "input_scale_exact": input_scale,
        "input_zero_point": input_zp,
        "input_code_range": [
            int(x_codes.min().item()), int(x_codes.max().item())
        ],
        "weight_qscheme": str(qw.qscheme()),
        "weight_scale_range": [
            float(weight_scales.min()), float(weight_scales.max())
        ],
        "weight_zero_points": sorted({int(v) for v in weight_zps.tolist()}),
        "output_scale_exact": output_scale,
        "output_zero_point": output_zp,
        "output_code_range": [
            int(actual_codes.min().item()), int(actual_codes.max().item())
        ],
        "manual_vs_inference": {
            "mae_codes": float(abs_error.mean().item()),
            "mean_signed_error_codes": float(error.mean().item()),
            "max_error_codes": int(abs_error.max().item()),
            "exact_percent": float((error == 0).to(torch.float64).mean().item() * 100),
            "within_1_percent": float((abs_error <= 1).to(torch.float64).mean().item() * 100),
        },
    }


def capture_first_maxpool_activation(quantized_model, image_tensor):
    """Capture the exact quantized output of model.features' first MaxPool2d."""
    first_pool = next(
        (
            module
            for module in quantized_model.features.children()
            if "MaxPool" in type(module).__name__
        ),
        None,
    )
    if first_pool is None:
        raise AssertionError("model.features contains no MaxPool2d")

    captured = {}

    def hook(_module, _inp, out):
        captured["output"] = out

    h = first_pool.register_forward_hook(hook)
    with torch.no_grad():
        quantized_model(image_tensor)
    h.remove()

    t = captured["output"]
    if not getattr(t, "is_quantized", False):
        raise AssertionError("first maxpool output is not quantized")
    values = t.int_repr().numpy()[0].astype(np.uint8)
    return np.transpose(values, (1, 2, 0))  # H, W, C raw quantized codes


def pack_activation_tiles_rgb(activation):
    """Pack HxWxC raw codes into the same RGB tile grid emitted by the SVG."""
    h, w, channels = activation.shape
    if channels % 3:
        raise AssertionError(f"channel count must be divisible by 3, got {channels}")
    packs = channels // 3
    cols, rows = choose_grid(packs)
    canvas = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
    for pack in range(packs):
        gx, gy = pack % cols, pack // cols
        canvas[gy * h:(gy + 1) * h, gx * w:(gx + 1) * w, :] = (
            activation[..., 3 * pack:3 * pack + 3]
        )
    return canvas


def compute_embedding_score_kernel(embedding_weight, embedding_bias, centroid, in_scale,
                                    calibration_activations=None, safety_factor=1.25,
                                    bound_mode="branch"):
    """
    Turns a trained embedding head (Linear(final_channels, embed_dim)) plus an
    enrolled identity's L2-normalized centroid into the (kernel_pos, kernel_neg,
    bias_shift) triple ScorePixelHead needs.

    score_shifted = dot(query_embedding, centroid) / norm + 0.5 + bias_shift
        > 0.5  ->  MATCH        < 0.5  ->  NO MATCH

    embedding_weight: (embed_dim, final_channels) numpy array
    embedding_bias:   (embed_dim,) numpy array
    centroid:         (embed_dim,) L2-normalized numpy array
    in_scale:         float, quantization scale at the backbone's final output
                      (from GenericSVGCNNGenerator's traced block scale)
    calibration_activations: optional iterable of real per-pack pooled
        activation vectors (see `capture_pooled_activation`), each shape
        (final_channels,). Without this, `norm` uses the theoretical worst
        case (every channel simultaneously at its maximum int8 value), which
        is always safe against SVG pixel clipping but compresses
        score_shifted to within a fraction of a percent of the 0.5 threshold
        for any real identity -- real browser rendering noise (~500+
        chained filter primitives) can be enough to flip a margin that
        thin. Supplying real calibration samples sizes `norm` to what
        actually occurs instead of the theoretical maximum, trading a small
        (and self-correcting -- it saturates the score further in the
        right direction, it does not invert it) clipping risk on unusually
        extreme images for real usable margin around the threshold.
    safety_factor: multiplier applied on top of the largest observed
        |dot(w_eff, activation)| in the calibration set, headroom against
        images more extreme than what was calibrated on.
    """
    w_eff = embedding_weight.T @ centroid          # (final_channels,)
    b_eff = float(embedding_bias @ centroid)
    wp_raw = np.maximum(0.0, w_eff)
    wn_raw = np.maximum(0.0, -w_eff)

    if bound_mode not in ("branch", "net"):
        raise ValueError(f"bound_mode must be 'branch' or 'net', got {bound_mode!r}")

    if calibration_activations is not None:
        if bound_mode == "net":
            # Historical behaviour: size `norm` by the NET |dot(w_eff, a)|.
            # This is wrong for the SVG, because the positive and negative
            # branches are each STORED in an 8-bit channel before they are
            # subtracted, and each is far larger than their difference --
            # measured over 400 real pairs, score_pos peaks at 5.70 and
            # score_neg at 4.36, so 795 of 800 branch values overflow [0,1],
            # both pin at 1.0, and end-to-end AUC collapses to 0.509 (chance).
            observed = [abs(float(np.dot(w_eff, p))) for p in calibration_activations]
        else:
            # Size `norm` by whichever BRANCH is largest, so score_pos and
            # score_neg each fit [0,1] on their own. Same 400 pairs: peaks
            # drop to 0.953 / 0.726, zero overflow, AUC 0.9503.
            observed = [max(float(np.dot(wp_raw, p)), float(np.dot(wn_raw, p)))
                        for p in calibration_activations]
        if not observed:
            raise ValueError("calibration_activations was provided but empty")
        bound = max(observed) * safety_factor
    else:
        # No calibration: the theoretical worst case. Summing |w_eff| already
        # bounds each branch, since each is a subset of those magnitudes.
        bound = float(np.sum(np.abs(w_eff)))

    norm = bound * in_scale * 255 + 1e-8
    w_pos = wp_raw * in_scale * 255 / norm
    w_neg = wn_raw * in_scale * 255 / norm
    bias_shift = b_eff / norm

    num_packs = len(w_eff) // 3
    kernel_pos = w_pos.reshape(num_packs, 3)
    kernel_neg = w_neg.reshape(num_packs, 3)
    return kernel_pos, kernel_neg, bias_shift, norm


def render_resize_probe_html(query_src, target_w, target_h, title="Resize Probe"):
    """
    Renders ONLY the SVG resize (no backbone, no scoring) so its output can
    be screenshotted and compared pixel-for-pixel
    against a real PyTorch `transforms.Resize((target_h, target_w),
    interpolation=NEAREST)` of the same source image. Isolates "is the SVG
    resize itself correct" from every downstream stage (backbone, score) --
    the first thing to check before trusting anything built on top of it.
    """
    query_img_w, query_img_h = Image.open(query_src).size
    resize_gray_xml = build_resize_filter_xml(query_img_w, query_img_h, target_w, target_h)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>{title}</title>
    <style>
        body {{ background: #1a1a1a; color: #fff; font-family: monospace; padding: 20px; margin: 0; }}
        h2 {{ margin: 0 0 8px; font-size: 18px; color: #aaa; }}
        p {{ color: #888; margin: 0 0 16px; }}
        #resize-box {{ width: calc({target_w}px / var(--dpr)); height: calc({target_h}px / var(--dpr));
                       overflow: hidden; border: 2px solid #333; }}
        .resizer {{ width: 100%; height: 100%; filter: url(#resize-and-gray); }}
        .target-img {{ width: {query_img_w}px; height: {query_img_h}px; image-rendering: pixelated; display: block; }}
    </style>
</head>
<body>
    <div id="svg-defs-container"></div>
    <h2>{title}</h2>
    <p>SVG two-stage nearest-neighbor resize -&gt; {target_w}x{target_h}. No backbone, no scoring -- resize stage only.</p>
    <div id="resize-box">
        <div class="resizer">
            <img class="target-img" src="{query_src}" />
        </div>
    </div>
<script>
    const dpr = window.devicePixelRatio || 1;
    document.documentElement.style.setProperty('--dpr', dpr);
    const svgPayload = `
        <svg width="0" height="0" xmlns="http://www.w3.org/2000/svg">
            <defs>
{resize_gray_xml}
            </defs>
        </svg>
    `;
    document.getElementById('svg-defs-container').innerHTML = svgPayload;
</script>
</body>
</html>
"""


def render_entry_norm_probe_html(query_src, target_w, target_h, input_scale,
                                 title="Entry Norm Probe"):
    """
    Resize-only validation page plus the exact RGB extraction and input-scale
    normalization consumed by the entry convolution.  Its DOM and capture
    target intentionally match render_resize_probe_html: capture `.resizer`.
    """
    if not input_scale > 0.0:
        raise AssertionError(f"entry input scale must be positive, got {input_scale}")

    query_img_w, query_img_h = Image.open(query_src).size
    resize_xml = build_resize_filter_xml(
        query_img_w, query_img_h, target_w, target_h
    )
    slope = 1.0 / (255.0 * input_scale)
    # floor-to-round fix -- see _emit_entry_norms for the full explanation
    intercept = 0.5 / 255.0

    extract_r = GenericSVGCNNGenerator._EXTRACT_R
    extract_g = GenericSVGCNNGenerator._EXTRACT_G
    extract_b = GenericSVGCNNGenerator._EXTRACT_B
    pack_r = GenericSVGCNNGenerator._PACK_R
    pack_g = GenericSVGCNNGenerator._PACK_G
    pack_b = GenericSVGCNNGenerator._PACK_B

    entry_xml = f"""        <filter id="entry-norm-only" x="0" y="0"
                width="${{{query_img_w}/dpr}}" height="${{{query_img_h}/dpr}}"
                filterUnits="userSpaceOnUse" color-interpolation-filters="sRGB">
                <feColorMatrix in="SourceGraphic" type="matrix" values="{extract_r}" result="entry_ch0"/>
                <feColorMatrix in="SourceGraphic" type="matrix" values="{extract_g}" result="entry_ch1"/>
                <feColorMatrix in="SourceGraphic" type="matrix" values="{extract_b}" result="entry_ch2"/>
                <feComponentTransfer in="entry_ch0" result="entry_norm0"><feFuncR type="linear" slope="{slope:.9f}" intercept="{intercept:.9f}"/><feFuncG type="linear" slope="{slope:.9f}" intercept="{intercept:.9f}"/><feFuncB type="linear" slope="{slope:.9f}" intercept="{intercept:.9f}"/></feComponentTransfer>
                <feComponentTransfer in="entry_ch1" result="entry_norm1"><feFuncR type="linear" slope="{slope:.9f}" intercept="{intercept:.9f}"/><feFuncG type="linear" slope="{slope:.9f}" intercept="{intercept:.9f}"/><feFuncB type="linear" slope="{slope:.9f}" intercept="{intercept:.9f}"/></feComponentTransfer>
                <feComponentTransfer in="entry_ch2" result="entry_norm2"><feFuncR type="linear" slope="{slope:.9f}" intercept="{intercept:.9f}"/><feFuncG type="linear" slope="{slope:.9f}" intercept="{intercept:.9f}"/><feFuncB type="linear" slope="{slope:.9f}" intercept="{intercept:.9f}"/></feComponentTransfer>
                <feColorMatrix in="entry_norm0" type="matrix" values="{pack_r}" result="entry_pack_r"/>
                <feColorMatrix in="entry_norm1" type="matrix" values="{pack_g}" result="entry_pack_g"/>
                <feColorMatrix in="entry_norm2" type="matrix" values="{pack_b}" result="entry_pack_b"/>
                <feBlend in="entry_pack_r" in2="entry_pack_g" mode="lighten" result="entry_pack_rg"/>
                <feBlend in="entry_pack_rg" in2="entry_pack_b" mode="lighten" result="entry_norm_rgb"/>
        </filter>
"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>{title}</title>
    <style>
        body {{ background: #1a1a1a; color: #fff; font-family: monospace; padding: 20px; margin: 0; }}
        h2 {{ margin: 0 0 8px; font-size: 18px; color: #aaa; }}
        p {{ color: #888; margin: 0 0 16px; }}
        #resize-box {{ width: calc({target_w}px / var(--dpr)); height: calc({target_h}px / var(--dpr));
                       overflow: hidden; border: 2px solid #333; }}
        .resizer {{ width: 100%; height: 100%;
                    filter: url(#resize-and-gray) url(#entry-norm-only); }}
        .target-img {{ width: {query_img_w}px; height: {query_img_h}px;
                       image-rendering: pixelated; display: block; }}
    </style>
</head>
<body>
    <div id="svg-defs-container"></div>
    <h2>{title}</h2>
    <p>Production resize -&gt; RGB extraction -&gt; entry input scaling. No convolution.</p>
    <div id="resize-box">
        <div class="resizer">
            <img class="target-img" src="{query_src}" />
        </div>
    </div>
<script>
    const dpr = window.devicePixelRatio || 1;
    document.documentElement.style.setProperty('--dpr', dpr);
    const svgPayload = `
        <svg width="0" height="0" xmlns="http://www.w3.org/2000/svg">
            <defs>
{resize_xml}{entry_xml}
            </defs>
        </svg>
    `;
    document.getElementById('svg-defs-container').innerHTML = svgPayload;
</script>
</body>
</html>
"""


def render_first_maxpool_probe_html(gen, query_src, input_scale,
                                    title="First MaxPool Probe"):
    """
    Reuse the validated resize + entry-norm source, apply only cnn_pipeline_1,
    and expose its terminal first-maxpool RGB tile grid.
    """
    if len(gen._filters) != 1 or gen.filter_chain_ids != ["cnn_pipeline_1"]:
        raise AssertionError(
            "call gen.generate_through_first_maxpool() on a fresh generator"
        )
    if not input_scale > 0.0:
        raise AssertionError(f"entry input scale must be positive, got {input_scale}")

    query_img_w, query_img_h = Image.open(query_src).size
    resize_xml = build_resize_filter_xml(
        query_img_w, query_img_h, gen.input_w, gen.input_h
    )
    slope = 1.0 / (255.0 * input_scale)
    # floor-to-round fix -- see _emit_entry_norms for the full explanation
    intercept = 0.5 / 255.0

    er, eg, eb = (
        GenericSVGCNNGenerator._EXTRACT_R,
        GenericSVGCNNGenerator._EXTRACT_G,
        GenericSVGCNNGenerator._EXTRACT_B,
    )
    pr, pg, pb = (
        GenericSVGCNNGenerator._PACK_R,
        GenericSVGCNNGenerator._PACK_G,
        GenericSVGCNNGenerator._PACK_B,
    )
    entry_xml = f"""        <filter id="entry-norm-only" x="0" y="0"
                width="${{{query_img_w}/dpr}}" height="${{{query_img_h}/dpr}}"
                filterUnits="userSpaceOnUse" color-interpolation-filters="sRGB">
                <feColorMatrix in="SourceGraphic" type="matrix" values="{er}" result="entry_ch0"/>
                <feColorMatrix in="SourceGraphic" type="matrix" values="{eg}" result="entry_ch1"/>
                <feColorMatrix in="SourceGraphic" type="matrix" values="{eb}" result="entry_ch2"/>
                <feComponentTransfer in="entry_ch0" result="entry_norm0"><feFuncR type="linear" slope="{slope:.9f}" intercept="{intercept:.9f}"/><feFuncG type="linear" slope="{slope:.9f}" intercept="{intercept:.9f}"/><feFuncB type="linear" slope="{slope:.9f}" intercept="{intercept:.9f}"/></feComponentTransfer>
                <feComponentTransfer in="entry_ch1" result="entry_norm1"><feFuncR type="linear" slope="{slope:.9f}" intercept="{intercept:.9f}"/><feFuncG type="linear" slope="{slope:.9f}" intercept="{intercept:.9f}"/><feFuncB type="linear" slope="{slope:.9f}" intercept="{intercept:.9f}"/></feComponentTransfer>
                <feComponentTransfer in="entry_ch2" result="entry_norm2"><feFuncR type="linear" slope="{slope:.9f}" intercept="{intercept:.9f}"/><feFuncG type="linear" slope="{slope:.9f}" intercept="{intercept:.9f}"/><feFuncB type="linear" slope="{slope:.9f}" intercept="{intercept:.9f}"/></feComponentTransfer>
                <feColorMatrix in="entry_norm0" type="matrix" values="{pr}" result="entry_pack_r"/>
                <feColorMatrix in="entry_norm1" type="matrix" values="{pg}" result="entry_pack_g"/>
                <feColorMatrix in="entry_norm2" type="matrix" values="{pb}" result="entry_pack_b"/>
                <feBlend in="entry_pack_r" in2="entry_pack_g" mode="lighten" result="entry_pack_rg"/>
                <feBlend in="entry_pack_rg" in2="entry_pack_b" mode="lighten" result="entry_norm_rgb"/>
        </filter>
"""

    fid, body, fw, fh = gen._filters[0]
    cnn_xml = (
        f'        <filter id="{fid}" x="0" y="0" '
        f'width="${{{fw}/dpr}}" height="${{{fh}/dpr}}" '
        f'filterUnits="userSpaceOnUse" color-interpolation-filters="sRGB">\n'
        f'                {body}\n        </filter>\n'
    )

    packs = len(gen.current_results)
    cols, rows = choose_grid(packs)
    result_w = cols * gen.spatial_w
    result_h = rows * gen.spatial_h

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
  #stage-filtered {{ width: calc({fw}px / var(--dpr));
                      height: calc({fh}px / var(--dpr));
                      filter: url(#{fid}); }}
  #stage-source {{ width: calc({gen.input_w}px / var(--dpr));
                   height: calc({gen.input_h}px / var(--dpr)); overflow: hidden; }}
  .resizer {{ width: 100%; height: 100%;
              filter: url(#resize-and-gray) url(#entry-norm-only); }}
  .target-img {{ width: {query_img_w}px; height: {query_img_h}px;
                 image-rendering: pixelated; display: block; }}
</style>
</head>
<body>
<div id="svg-defs-container"></div>
<div id="stage-output">
  <div id="stage-filtered">
    <div id="stage-source">
      <div class="resizer"><img class="target-img" src="{query_src}" /></div>
    </div>
  </div>
</div>
<script>
const dpr = window.devicePixelRatio || 1;
document.documentElement.style.setProperty('--dpr', dpr);
document.getElementById('svg-defs-container').innerHTML = `
<svg width="0" height="0" xmlns="http://www.w3.org/2000/svg"><defs>
{resize_xml}{entry_xml}{cnn_xml}
</defs></svg>`;
</script>
</body>
</html>
"""


def render_entry_conv_probe_html(gen, query_src, input_scale,
                                 title="Entry Convolution Probe"):
    """
    Render the validated resize and entry normalization followed by only the
    entry convolution. Capture #stage-output for comparison with
    capture_entry_conv_activation().
    """
    if gen.current_channels_count <= 3:
        raise AssertionError(
            "call gen.generate_through_entry_conv() on a fresh generator"
        )
    return render_first_maxpool_probe_html(
        gen, query_src, input_scale, title=title
    )


def render_probe_html(gen, head, query_src, result_w, result_h, title="Probe"):
    """
    Minimal diagnostic render: resize -> chained backbone filters, shown
    immediately as a single image filling the page.  A probe head's terminal
    node is already the final primitive in the last CNN filter; unlike the
    production renderer, this diagnostic must not append a second
    neural-logic filter, even an apparent identity pass-through, because a
    new SVG filter establishes another filter region and can change boundary
    pixels/alpha.
    No button, no staggered per-layer reveal, no side-by-side photo panels --
    that scaffolding exists in `render_verification_html` for the actual
    demo's UX and only gets in the way when you're screenshotting a probe to
    diff against a ground-truth PNG. CSS `filter` accepts a space-separated
    chain of filter references applied in sequence, so the whole backbone
    can be applied in one shot on one element -- no nested divs, no JS
    staggering needed.
    """
    if not gen._filters:
        raise AssertionError("call gen.generate(head) first")

    query_img_w, query_img_h = Image.open(query_src).size
    resize_gray_xml = build_resize_filter_xml(query_img_w, query_img_h, gen.input_w, gen.input_h)

    cnn_filters_xml = ""
    for fid, body, fw, fh in gen._filters:
        if fw == 0 or fh == 0:
            fw, fh = gen.global_max_w, gen.global_max_h
        # Chromium's SVG filter backing surface excludes samples whose pixel
        # centres fall exactly on the terminal user-space boundary.  Give
        # diagnostic filters one extra backing pixel on the right and bottom;
        # #out still clips the visible artifact to the requested exact size.
        probe_fw, probe_fh = fw + 1, fh + 1
        cnn_filters_xml += (
            f'        <filter id="{fid}" x="0" y="0" width="${{{probe_fw}/dpr}}" height="${{{probe_fh}/dpr}}" '
            f'filterUnits="userSpaceOnUse" color-interpolation-filters="sRGB">\n'
            f'                {body}\n        </filter>\n'
        )

    chain = " ".join(f"url(#{fid})" for fid in gen.filter_chain_ids)

    # `#out` must not carry both `overflow:hidden` and `filter:` on the same
    # undersized element -- confirmed via a real-Chrome decisive test that
    # this renders as a quarter-cut, mostly-black mess when the element's
    # own box is smaller than what the chained filters declare (real
    # Chrome only, not Playwright's headless Chromium). `#stage-filtered`
    # carries the filter chain, sized to the LARGEST declared filter
    # region in the chain; `#out` becomes a pure, unfiltered crop wrapper.
    max_fw = max((fw + 1 for _fid, _body, fw, fh in gen._filters), default=result_w)
    max_fh = max((fh + 1 for _fid, _body, fw, fh in gen._filters), default=result_h)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>{title}</title>
<style>
  html, body {{ margin: 0; padding: 0; background: #000; }}
  #svg-defs-container {{ position: absolute; width: 0; height: 0; }}
  #out {{ width: calc({result_w}px / var(--dpr)); height: calc({result_h}px / var(--dpr));
          overflow: hidden; }}
  #stage-filtered {{ width: calc({max_fw}px / var(--dpr)); height: calc({max_fh}px / var(--dpr));
                      filter: {chain}; }}
  #wrapper-base {{ width: calc({gen.input_w + 1}px / var(--dpr)); height: calc({gen.input_h + 1}px / var(--dpr)); overflow: hidden; }}
  .resizer {{ width: calc({gen.input_w + 1}px / var(--dpr)); height: calc({gen.input_h + 1}px / var(--dpr));
              overflow: hidden; filter: url(#resize-and-gray); }}
  .target-img {{ width: {query_img_w}px; height: {query_img_h}px; image-rendering: pixelated; display: block; }}
</style>
</head>
<body>
  <div id="svg-defs-container"></div>
  <div id="out">
    <div id="stage-filtered">
      <div id="wrapper-base">
        <div class="resizer">
          <img class="target-img" src="{query_src}" />
        </div>
      </div>
    </div>
  </div>
<script>
  const dpr = window.devicePixelRatio || 1;
  document.documentElement.style.setProperty('--dpr', dpr);
  const svgPayload = `
    <svg width="0" height="0" xmlns="http://www.w3.org/2000/svg">
      <defs>
{resize_gray_xml}{cnn_filters_xml}
      </defs>
    </svg>
  `;
  document.getElementById('svg-defs-container').innerHTML = svgPayload;
</script>
</body>
</html>
"""


def render_verification_html(gen, head, query_src, reference_src, title,
                              threshold=0.5, result_size=200):
    """
    Single generic HTML template: one query image is fed through the compiled
    SVG backbone; the reference/enrolled image is shown for display only
    (its contribution was already folded into `head`'s kernel via the
    enrolled centroid). Every dimension (resize target, CSS box sizes) comes
    from `gen.input_w` / `gen.input_h` -- never a hardcoded 64.

    `result_size` is normally a single int (square result box), but a head
    whose native output isn't square (e.g. `FeatureMapProbeHead`'s
    cols x rows grid) can pass an (width, height) tuple instead --
    `FeatureMapProbeHead.output_size()` returns exactly that.
    """
    if not gen._filters:
        raise AssertionError("call gen.generate(head) before rendering HTML")

    if isinstance(result_size, tuple):
        result_w, result_h = result_size
    else:
        result_w, result_h = result_size, result_size

    query_img_w, query_img_h = Image.open(query_src).size
    resize_gray_xml = build_resize_filter_xml(query_img_w, query_img_h, gen.input_w, gen.input_h)

    cnn_filters_xml = ""
    for fid, body, fw, fh in gen._filters:
        if fw == 0 or fh == 0:
            fw, fh = gen.global_max_w, gen.global_max_h
        cnn_filters_xml += (
            f'        <filter id="{fid}" x="0" y="0" width="${{{fw}/dpr}}" height="${{{fh}/dpr}}" '
            f'filterUnits="userSpaceOnUse" color-interpolation-filters="sRGB">\n'
            f'                {body}\n        </filter>\n'
        )

    groups = gen.filter_chain_ids
    # Every wrapper gets the GLOBAL max region, not its own filter's region.
    # The divs nest f_last(outermost) -> f_first(innermost), so a wrapper must
    # be big enough for the largest stage anywhere inside it, not just its own:
    # sizing each to its own region still let cnn_pipeline_2 (704x432) clip
    # cnn_pipeline_1's 704x864 output sitting inside it.
    box_w, box_h = gen.global_max_w, gen.global_max_h

    nested_css, nested_html_open, nested_html_close, js_remove = "", "", "", ""
    for idx, fid in enumerate(reversed(groups)):
        div_id, cls_name = f"wrapper-{fid}", f"is-active-{fid}"
        nested_css += (f"        #{div_id} {{ width: calc({box_w}px / var(--dpr)); "
                       f"height: calc({box_h}px / var(--dpr)); }}\n")
        nested_css += f"        .{cls_name} {{ -webkit-filter: url(#{fid}); filter: url(#{fid}); }}\n"
        indent = " " * (24 + idx * 4)
        nested_html_open += f'{indent}<div id="{div_id}" class="pipeline-layer">\n'
        nested_html_close = f'{indent}</div>\n' + nested_html_close
        js_remove += f"            document.getElementById('{div_id}').classList.remove('{cls_name}');\n"

    js_steps_array = "[\n" + "".join(
        f"            {{ id: 'wrapper-{fid}', cls: 'is-active-{fid}' }},\n" for fid in groups
    ) + "        ]"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <style>
        body {{ background: #1a1a1a; color: #fff; font-family: monospace; padding: 20px; margin: 0; }}
        h2 {{ margin: 0 0 16px; font-size: 18px; color: #aaa; }}
        .controls {{ display: flex; align-items: center; gap: 12px; background: #2a2a2a;
                     padding: 12px 16px; border-radius: 8px; margin-bottom: 20px; }}
        button {{ padding: 10px 20px; background: #4CAF50; color: #fff; border: none;
                  border-radius: 4px; cursor: pointer; font-weight: bold; }}
        button:hover {{ background: #45a049; }}
        #status {{ color: #aaa; font-size: 13px; }}
        .layout {{ display: flex; gap: 32px; align-items: flex-start; flex-wrap: wrap; }}
        .panel {{ display: flex; flex-direction: column; gap: 8px; }}
        .panel h3 {{ margin: 0; color: #888; font-size: 12px; text-transform: uppercase; letter-spacing: 1px; }}
        .face-img {{ width: {query_img_w}px; height: {query_img_h}px; object-fit: cover;
                     image-rendering: pixelated; border: 2px solid #333; border-radius: 4px; }}
        /* Each filter-carrying wrapper is sized to ITS OWN filter's declared
           region (see #wrapper-<fid> rules below). Previously these divs had
           no size, so they collapsed to their content (176x216) while
           `contain: paint` clipped painting to that box -- but the intermediate
           filter regions are far larger (cnn_pipeline_1 is 704x864, the packed
           grid 352x216), so every pack outside 176x216 was destroyed. Both
           logit tiles vanished and the terminal alpha comparison was left with
           only its bias term (K * bias_shift = -4.4), giving "NO MATCH" red for
           every input.
           Dropping `contain` entirely does fix the clipping, but then Chrome
           paints the full uncontained regions and the page locks up hard enough
           that even reading #status times out. Keeping containment AND sizing
           each box correctly is what the maxpool-probe fix already established
           (see the `#stage-filtered` note in render_first_maxpool_probe_html). */
        /* No `transform: translateZ(0)` -- see the note in the click handler.
           It made each layer a containing block and moved the user-space origin
           the filters resolve against, so the terminal filter painted a
           constant. It was only needed to survive the old per-layer staged
           reveal; with all layers applied in one pass the page rasterizes once
           and does not need GPU compositing to stay responsive. */
        .pipeline-layer {{ isolation: isolate; contain: layout paint; pointer-events: none; }}
        #wrapper-base {{ width: calc({gen.global_max_w}px / var(--dpr)); height: calc({gen.global_max_h}px / var(--dpr)); }}
        /* The terminal-filter host needs an explicit box too -- unsized, it
           resolves against a collapsed content box. */
        #decision-wrapper {{ width: calc({gen.global_max_w}px / var(--dpr)); height: calc({gen.global_max_h}px / var(--dpr)); }}
        .resizer {{ width: calc({gen.input_w}px / var(--dpr)); height: calc({gen.input_h}px / var(--dpr));
                    overflow: hidden; filter: url(#resize-and-gray); }}
        .target-img {{ width: {query_img_w}px; height: {query_img_h}px; image-rendering: pixelated; display: block; }}
        #result-container {{ width: {result_w}px; height: {result_h}px; border-radius: 8px;
                             overflow: hidden; border: 2px solid #333; }}
        #decision-wrapper.is-inferencing-final {{ -webkit-filter: url(#neural-logic-pipeline); filter: url(#neural-logic-pipeline); }}
        #result-label {{ margin-top: 8px; font-size: 18px; font-weight: bold; color: #aaa; }}
{nested_css}
    </style>
</head>
<body>
    <div id="svg-defs-container"></div>
    <h2>{title}</h2>
    <div class="controls">
        <button id="btn-run">Run Inference</button>
        <span id="status">Ready.</span>
    </div>
    <div class="layout">
        <div class="panel"><h3>Enrolled (centroid)</h3><img class="face-img" src="{reference_src}" /></div>
        <div class="panel"><h3>Query Image</h3><img class="face-img" src="{query_src}" /></div>
        <div class="panel">
            <h3>Result</h3>
            <div id="result-container">
                <div id="decision-wrapper">
                    <div id="wrapper-base">
{nested_html_open}
                        {" " * (28 + len(groups) * 4)}<div class="resizer">
                            {" " * (28 + len(groups) * 4)}<img class="target-img" id="query-img" src="{query_src}" />
                        {" " * (28 + len(groups) * 4)}</div>
{nested_html_close}
                    </div>
                </div>
            </div>
            <div id="result-label">-</div>
        </div>
    </div>
<script>
    const dpr = window.devicePixelRatio || 1;
    document.documentElement.style.setProperty('--dpr', dpr);
    const svgPayload = `
        <svg width="0" height="0" xmlns="http://www.w3.org/2000/svg">
            <defs>
{resize_gray_xml}{cnn_filters_xml}{head.final_filter_xml(result_w, result_h, threshold)}
            </defs>
        </svg>
    `;
    document.getElementById('svg-defs-container').innerHTML = svgPayload;

    let isRunning = false;
    const btnRun = document.getElementById('btn-run');
    const statusText = document.getElementById('status');
    const resultLabel = document.getElementById('result-label');
    const resultWrapper = document.getElementById('decision-wrapper');
    const isMac = /Mac|Macintosh/i.test(navigator.userAgent) && !/iPhone|iPad/i.test(navigator.userAgent);
    const layerDelay = isMac ? 4000 : 800;
    const steps = {js_steps_array};

    btnRun.addEventListener('click', async () => {{
        if (isRunning) return;
        isRunning = true;
        btnRun.disabled = true;
        resultLabel.textContent = '...';
        resultWrapper.classList.remove('is-inferencing-final');
{js_remove}
        await new Promise(r => requestAnimationFrame(r));
        await new Promise(r => requestAnimationFrame(r));
        statusText.textContent = isMac ? 'Mac detected -- extended GPU budget (4s/layer)...' : 'Initializing pipeline...';
        await new Promise(r => setTimeout(r, isMac ? 1500 : 200));

        // Apply every layer in ONE pass. The old staged reveal added each
        // filter with a delay, so the 704x864 chain was re-rasterized once per
        // layer; that cost is what forced `transform: translateZ(0)` on the
        // wrappers to get GPU compositing -- and translateZ makes each layer a
        // containing block, which moves the origin that the filters'
        // userSpaceOnUse regions resolve against, leaving the terminal filter
        // reading the wrong place and painting a constant result for every
        // input. Bisection confirmed both halves: a minimal page that applies
        // all filters at once, with no translateZ, reproduces the blob path's
        // logit tiles (pos 153 vs 155, neg 100 vs 95) and renders lime for a
        // genuine pair; the same page with translateZ goes constant.
        statusText.textContent = `Compiling ${{steps.length}} layers...`;
        await new Promise(r => requestAnimationFrame(r));
        for (let i = 0; i < steps.length; i++) {{
            document.getElementById(steps[i].id).classList.add(steps[i].cls);
        }}
        await new Promise(r => requestAnimationFrame(r));

        statusText.textContent = 'Activating final binarization...';
        await new Promise(r => setTimeout(r, 3000));
        await new Promise(r => requestAnimationFrame(r));
        await new Promise(r => requestAnimationFrame(r));
        resultWrapper.classList.add('is-inferencing-final');
        statusText.textContent = 'Done.';
        await new Promise(r => setTimeout(r, 500));
        resultLabel.textContent = 'Check the result color above';
        isRunning = false;
        btnRun.disabled = false;
    }});
</script>
</body>
</html>
"""
    return html
