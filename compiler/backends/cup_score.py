"""
cup_score_kernel.py
===================
Folds a quantized 2-class SVG_DeepMicroStudent_Expanded classifier
(cup vs not-cup) into the (kernel_pos, kernel_neg, bias_shift) triple that
generic ScorePixelHead expects.

The generic ScorePixelHead was written for embedding/face-verification
kernels (W^T @ centroid). For a plain 2-logit classifier the equivalent
"score pixel" is simply the DIFFERENCE of the two class rows:

    score  =  (w_svg[CUP] - w_svg[NOT_CUP]) · pooled  +  (bias[CUP] - bias[NOT_CUP])
    cup     ⟺  score > 0

which is exactly a single linear kernel over the pooled activation — the
same object ScorePixelHead consumes. The dequant algebra below is byte-for-
byte the one macos.py's emit_avg_pool_and_classifier uses, just differenced.

Verified offline: sign(score) == INT8 model argmax on random inputs, and the
pos/neg split reproduces score>0 under ScorePixelHead's 0.5-threshold form.
"""

import numpy as np


def compute_classifier_score_kernel(quantized_model, in_scale,
                                    positive_index=1, negative_index=0):
    """
    Parameters
    ----------
    quantized_model : FX-quantized SVG_DeepMicroStudent_Expanded (has .classifier)
    in_scale        : float — quantization scale at the pooled activation
                      (the value ScorePixelHead's pooled canvas pixels carry,
                       i.e. self.current_scale / probe at pool output)
    positive_index  : classifier row that means "cup" (default 1)
    negative_index  : classifier row that means "not-cup" (default 0)

    Returns
    -------
    kernel_pos : (num_packs, 3) non-negative
    kernel_neg : (num_packs, 3) non-negative   (kernel = pos - neg)
    bias_shift : float — passed straight to ScorePixelHead(bias_shift=...)
    """
    qcl      = quantized_model.classifier
    w_int    = qcl.weight().int_repr().numpy().astype(float)          # (2, C)
    w_zp     = qcl.weight().q_per_channel_zero_points().numpy()       # (2,)
    w_sc     = qcl.weight().q_per_channel_scales().numpy()            # (2,)
    b_float  = qcl.bias().detach().numpy()                            # (2,)
    out_scale = float(qcl.scale)
    out_zp    = int(qcl.zero_point)

    # ---- identical dequant folding to macos.py emit_avg_pool_and_classifier ----
    M        = (in_scale * w_sc / out_scale)                          # (2,)
    b_int    = np.round(b_float / (in_scale * w_sc))                  # (2,)
    w_svg    = M[:, None] * (w_int - w_zp[:, None])                   # (2, C)
    bias_svg = (M * b_int + out_zp) / 255.0                           # (2,)

    C = w_svg.shape[1]
    if C % 3 != 0:
        raise AssertionError(f"channel count {C} is not a multiple of 3 (Law of 3)")
    num_packs = C // 3

    # ---- difference: cup - not_cup → single score kernel ----
    diff_kernel = w_svg[positive_index] - w_svg[negative_index]       # (C,)
    diff_bias   = float(bias_svg[positive_index] - bias_svg[negative_index])

    # ---- split into non-negative pos/neg (SVG has no signed channels) ----
    # reshape (C,) → (num_packs, 3) so ScorePixelHead's per-pack RGB convolve
    # picks up channel ch of pack p at [p, ch]; matches the [ch::3] packing.
    w_pos = np.maximum(diff_kernel, 0.0).reshape(num_packs, 3)
    w_neg = np.maximum(-diff_kernel, 0.0).reshape(num_packs, 3)

    return w_pos, w_neg, diff_bias


def compute_classifier_logit_kernels(quantized_model, in_scale):
    """
    macos.py's own classifier folding (emit_avg_pool_and_classifier,
    macos.py:859-862), stopping BEFORE the two class rows are differenced.

    compute_classifier_score_kernel above subtracts the rows to get a single
    signed kernel. That subtraction also cancels `out_zp` -- the quantized
    output zero-point, which is exactly what keeps each class logit
    non-negative and therefore storable in an SVG color channel. macos.py
    never differences: it stores both absolute logits (each in [0,1] thanks to
    the folded zero-point) and subtracts once at the very end, in the display
    filter's alpha channel where clamping is the intended behavior.

    Returns
    -------
    w_svg    : (num_classes, C) per-class weights in SVG units
    bias_svg : (num_classes,)   per-class bias, already /255 for feComposite k4
    """
    qcl = quantized_model.classifier
    w_int = qcl.weight().int_repr().numpy().astype(float)
    w_zp = qcl.weight().q_per_channel_zero_points().numpy()
    w_sc = qcl.weight().q_per_channel_scales().numpy()
    b_float = qcl.bias().detach().numpy()
    out_scale = float(qcl.scale)
    out_zp = int(qcl.zero_point)

    M = (in_scale * w_sc / out_scale)
    b_int = np.round(b_float / (in_scale * w_sc))
    w_svg = M[:, None] * (w_int - w_zp[:, None])
    bias_svg = (M * b_int + out_zp) / 255.0

    C = w_svg.shape[1]
    if C % 3 != 0:
        raise AssertionError(f"channel count {C} is not a multiple of 3 (Law of 3)")

    return w_svg, bias_svg


def probe_pool_scale(quantized_model, input_tensor):
    """
    Capture the quantization scale at the pooled activation output — the
    in_scale ScorePixelHead's canvas pixels are expressed in. Uses the same
    /255 int8-value convention as capture_pooled_activation.
    """
    import torch
    captured = {}

    def hook(_m, _i, out):
        if hasattr(out, "q_scale"):
            captured["scale"] = float(out.q_scale())

    h = quantized_model.pool.register_forward_hook(hook)
    with torch.no_grad():
        quantized_model(input_tensor)
    h.remove()

    if "scale" not in captured:
        # pool output not quantized directly — fall back to classifier input scale
        cap2 = {}

        def pre(_m, args):
            a = args[0]
            if hasattr(a, "q_scale"):
                cap2["scale"] = float(a.q_scale())

        h2 = quantized_model.classifier.register_forward_pre_hook(pre)
        with torch.no_grad():
            quantized_model(input_tensor)
        h2.remove()
        return round(cap2["scale"], 6)

    return round(captured["scale"], 6)
