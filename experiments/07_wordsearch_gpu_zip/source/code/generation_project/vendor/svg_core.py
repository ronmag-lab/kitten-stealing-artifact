import numpy as np
import html
WIDTH,HEIGHT=600,800

def balanced_reduce(parts: list[str], mode: str, prefix: str, xml: list[str]) -> tuple[str, int]:
    level, depth = list(parts), 0
    while len(level) > 1:
        nxt = []
        for index in range(0, len(level), 2):
            if index + 1 == len(level):
                nxt.append(level[index]); continue
            name = f"{prefix}_{depth}_{index // 2}"
            xml.append(f'<feBlend in="{level[index]}" in2="{level[index + 1]}" '
                       f'mode="{mode}" result="{name}"/>')
            nxt.append(name)
        level, depth = nxt, depth + 1
    return level[0], depth

def unsplit_block(block: dict) -> dict:
    strips = sorted(block["strips"], key=lambda strip: strip["strip_x"])
    correlation_strips = []
    for strip in strips:
        svg_values = np.array(strip["k"].split(), dtype=np.float32).reshape(
            block["kernel_h"], 7)
        correlation_strips.append(np.flip(svg_values))
    correlation = np.concatenate(correlation_strips, axis=1)
    svg_kernel = np.flip(correlation).flatten()
    original_max = strips[0]["max"] / (2.0 * block["encoding_range_bound"])
    return {"k": " ".join(f"{value:.3f}" for value in svg_kernel),
            "max": original_max, "dx": block["dx"]}

def _word_detector(word_index: int, word: str, specs: dict, thresholds: dict[str, float],
                   xml: list[str], ink: str = "ink", prefix: str = "") -> str:
    """Emit ONE word's detector into `xml`; return its thresholded `word_hit` node.

    Blocks -> feConvolveMatrix (+ feOffset alignment) -> `darken` reduce -> the
    per-word threshold `50x - 50*t`. This is the unit both `_bit_subgraph` (one
    bit at a time) and `combined_stripes_filter` (all seven, fanned out) share, so
    a word computed once can feed several bit OR-trees.
    """
    xml.append(f'<!-- detector {word_index:03d}: {html.escape(word)} -->')
    aligned = []
    for block_index, split_block in enumerate(specs[word]["blocks"]):
        block = unsplit_block(split_block)
        result = f"{prefix}c_{word_index}_{block_index}"
        xml.append(f'<feConvolveMatrix in="{ink}" result="{result}" order="28 9" '
                   f'preserveAlpha="true" edgeMode="none" divisor="{block["max"]:.5f}" '
                   f'bias="0" kernelMatrix="{block["k"]}"/>')
        if block["dx"]:
            shifted = f"{prefix}a_{word_index}_{block_index}"
            xml.append(f'<feOffset in="{result}" dx="-{block["dx"]}" dy="0" '
                       f'result="{shifted}"/>')
            result = shifted
        aligned.append(result)
    score, _ = balanced_reduce(aligned, "darken", f"{prefix}and_{word_index}", xml)
    hit = f"{prefix}word_hit_{word_index}"; offset = -50 * thresholds[word]
    xml.append(f'<feColorMatrix in="{score}" result="{hit}" type="matrix" '
               f'values="50 0 0 0 {offset}  0 50 0 0 {offset}  0 0 50 0 {offset}  '
               '0 0 0 1 0"/>')
    return hit

def _ink_line() -> str:
    return ('<feColorMatrix in="SourceGraphic" result="ink" type="matrix" values="'
            '-1 0 0 0 1  0 -1 0 0 1  0 0 -1 0 1  0 0 0 1 0"/>')

def _flood_lines(source: str, prefix: str, out: str) -> list[str]:
    """The `_terminal_flood` graph, prefixed and writing a named `out` result."""
    xml = []
    for step in range(1, 6):
        result = f"{prefix}d{step}"
        xml.append(f'<feMorphology in="{source}" operator="dilate" radius="250" '
                   f'result="{result}"/>')
        source = result
    xml.append(f'<feColorMatrix in="{source}" result="{out}" type="matrix" values="'
               '255 255 255 0 0  255 255 255 0 0  255 255 255 0 0  0 0 0 1 0"/>')
    return xml

def combined_stripes_filter(bit_groups: list[list[str]], specs: dict,
                            thresholds: dict[str, float], filter_id: str = "combined",
                            width: int = WIDTH, height: int = HEIGHT,
                            flood_mode: str = "dilate") -> str:
    """All seven bits in ONE filter, each painted into its own horizontal stripe.

    This is the cross-origin timing filter. A single backdrop pass reads the
    iframe once and computes all seven bit-detectors in parallel; bit k's flood
    is clipped to stripe k (`y in [k*H/7, (k+1)*H/7)`, full width) so one
    screenshot of the 600x800 layer reads all seven bits at once -- the same
    "all seven immediately" shape the same-origin canvas uses, but fitting a
    single on-screen layer instead of a 4392-wide one.

    EFFICIENCY: each of the 127 unique words is detected ONCE, then its
    `word_hit` is fanned out to every bit whose code includes it. A word's code
    has several bits set, so the naive "rebuild the detector inside each bit"
    recomputed the same 28x9 convolve up to 7 times -- 448 word-instances / 1208
    convolves. Sharing drops that to 127 words / 339 convolves (3.56x), and the
    lighter chain is what lets the cross-origin backdrop survive without the GPU
    process dying. The per-bit DECISION is unchanged: same per-word threshold,
    same `lighten` OR over the same members.
    """
    words = list(dict.fromkeys(w for group in bit_groups for w in group))
    xml = [_ink_line()]
    word_hit = {word: _word_detector(wi, word, specs, thresholds, xml)
                for wi, word in enumerate(words)}
    stripes = []
    for bit, group in enumerate(bit_groups):
        xml.append(f'<!-- ===== bit {bit} (fan-out) ===== -->')
        combined, _ = balanced_reduce([word_hit[w] for w in group],
                                      "lighten", f"or{bit}", xml)
        y0 = round(bit * height / len(bit_groups))
        y1 = round((bit + 1) * height / len(bit_groups))
        # Spread the fired signal to fill the stripe, then confine to stripe k by
        # giving the FINAL 255-matrix its own subregion (x/y/width/height). A
        # primitive's subregion clips its output, and unlike an feFlood-mask +
        # feComposite("in") it clips identically under `filter` on an <image>
        # (same-origin canvas) and under `backdrop-filter` (cross-origin).
        #
        # flood_mode:
        #   "dilate" -- five chained `dilate radius=250` (poc_split's terminal).
        #      Guarantees a hard, full fill from a word anywhere, but 35 large
        #      morphology passes (7 bits x 5) is heavy enough to wedge the GPU on
        #      screenshot capture over a long run.
        #   "blur" -- ONE feGaussianBlur (separable, radius-independent on the
        #      GPU) then amplify-to-white. Vastly cheaper (7 blurs vs 35 dilates),
        #      which is what keeps the GPU alive across an N=100 backdrop run. The
        #      blur spreads the fired patch; the amplify saturates everything the
        #      blur reached to white; the stripe read tolerates a partial fill.
        if flood_mode == "axis_max":
            # Browser morphology radii are capped; stay below256 device pixels.
            # Separable bounded passes cover the entire finite600x800 surface.
            source = combined
            for axis, extent in [('x', width), ('y', height)]:
                remaining = extent
                step = 0
                while remaining:
                    radius = min(250,remaining)
                    rx,ry = (radius,0) if axis=='x' else (0,radius)
                    result = f'b{bit}_{axis}_max{step}'
                    xml.append(f'<feMorphology in="{source}" operator="dilate" radius="{rx} {ry}" '
                               f'x="0" y="0" width="{width}" height="{height}" result="{result}"/>')
                    source = result
                    remaining -= radius
                    step += 1
            xml.append(f'<feColorMatrix in="{source}" result="b{bit}_stripe" '
                       f'x="0" y="{y0}" width="{width}" height="{y1-y0}" type="matrix" '
                       'values="255 255 255 0 0  255 255 255 0 0  255 255 255 0 0  0 0 0 1 0"/>')
        elif flood_mode == "blur":
            xml.append(f'<feGaussianBlur in="{combined}" stdDeviation="180" '
                       f'result="b{bit}_blur"/>')
            xml.append(f'<feColorMatrix in="b{bit}_blur" result="b{bit}_stripe" '
                       f'x="0" y="{y0}" width="{width}" height="{y1 - y0}" type="matrix" '
                       'values="400 0 0 0 0  0 400 0 0 0  0 0 400 0 0  0 0 0 1 0"/>')
        else:
            source = combined
            for step in range(1, 6):
                xml.append(f'<feMorphology in="{source}" operator="dilate" radius="250" '
                           f'result="b{bit}_d{step}"/>')
                source = f"b{bit}_d{step}"
            xml.append(f'<feColorMatrix in="{source}" result="b{bit}_stripe" '
                       f'x="0" y="{y0}" width="{width}" height="{y1 - y0}" type="matrix" '
                       'values="255 255 255 0 0  255 255 255 0 0  255 255 255 0 0  0 0 0 1 0"/>')
        stripes.append(f"b{bit}_stripe")
    xml.append('<feMerge>' + ''.join(f'<feMergeNode in="{s}"/>' for s in stripes)
               + '</feMerge>')
    return (f'<filter id="{filter_id}" x="0" y="0" width="100%" height="100%" '
            'color-interpolation-filters="sRGB">' + "\n".join(xml) + '</filter>')
