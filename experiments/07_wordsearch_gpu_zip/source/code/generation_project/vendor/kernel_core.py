import numpy as np
import math

def _ink_bbox(gray, ink_thresh=200):
    """Column/row-sum thresholding against the white background -- no manual
    pixel click. Returns (x0, y0, x1, y1) of the tightest box containing all
    ink darker than ink_thresh."""
    dark = gray < ink_thresh
    cols = np.where(dark.any(axis=0))[0]
    rows = np.where(dark.any(axis=1))[0]
    if len(cols) == 0 or len(rows) == 0:
        raise ValueError("no ink detected -- word rendered blank?")
    return cols[0], rows[0], cols[-1] + 1, rows[-1] + 1

def _row_band_for_kernel_h(gray, y0, y1, x0, x1, kernel_h):
    """Center the fixed-height band vertically inside the rendered ink bbox."""
    ink_h = y1 - y0
    if ink_h <= kernel_h:
        return y0
    return y0 + (ink_h - kernel_h) // 2

def prep_kernel(patch):
    """Ported verbatim from TEXT_STEALING.ipynb cell 6/8: invert so text is
    positive, zero-mean + unit-std normalize, flip for feConvolveMatrix's
    built-in kernel flip, and compute the divisor as the kernel's own maximum
    response against its ideal (perfect-match) target."""
    k = 255.0 - patch.astype(np.float32)
    k = k - np.mean(k)
    k = k / (np.std(k) + 1e-5)

    ideal = (255.0 - patch.astype(np.float32)) / 255.0
    max_res = float(np.sum(k * ideal))

    k_str = " ".join(f"{v:.3f}" for v in np.flip(k).flatten())
    return k_str, max_res
