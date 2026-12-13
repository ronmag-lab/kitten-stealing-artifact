"""
face_css_page.py
================
Page builders for the face pipeline using ONLY the real deployment mechanism:
CSS `filter: url(#id)` on nested HTML divs, read back by screenshot.

No blob SVG, no `drawImage` of an SVG document, no canvas readback of a
filtered element. Those are not how the model is deployed and, on this model,
they did not predict deployed behaviour.

The recipe here is the one bisection proved correct in
`probe_css_path_minimal.py` (tiles pos 153 vs blob's 155, neg 100 vs 95;
terminal filter renders lime for a genuine pair):

  * every wrapper div sized to the GLOBAL max region, not its own filter's
    region -- the divs nest outermost-last-filter to innermost-first, so a
    704x432 box still clips the 704x864 stage inside it;
  * `contain: layout paint` to keep painting bounded;
  * NO `transform: translateZ(0)` -- it makes each layer a containing block and
    moves the origin `filterUnits="userSpaceOnUse"` resolves against;
  * filter defs inline in the document, classes present at load;
  * the filtered subtree at the viewport origin so screenshot clips are simple.

`render_verification_html` is deliberately not reused: it still paints a
constant, and its chain produces the wrong tiles (pos 26 / neg 41 against an
expected 153 / 100), so it is a different bug from the ones fixed here.
"""
import re

from svg_cnn_generator_generic import build_resize_filter_xml


def bake_dpr(xml, dpr=1):
    """Resolve the ${N/dpr} placeholders the generator emits."""
    xml = xml.replace('${', '{').replace('/dpr}', '}')
    return re.sub(r'\{(-?\d+(?:\.\d+)?)\}', lambda m: m.group(1), xml)


def _filter_defs(gen):
    out = ''
    for fid, body, fw, fh in gen._filters:
        if fw == 0 or fh == 0:
            fw, fh = gen.global_max_w, gen.global_max_h
        out += (f'<filter id="{fid}" x="0" y="0" width="{fw}" height="{fh}" '
                f'filterUnits="userSpaceOnUse" color-interpolation-filters="sRGB">'
                f'{body}</filter>')
    return bake_dpr(out)


def _payload_element(img_src, frame_src):
    """The element the chain reads from.

    `frame_src` -- a URL on the victim origin -- makes the target a cross-origin
    <iframe>: the attack document holds none of the target's pixels and cannot
    read them back, which is the threat model the paper claims. This is what
    measurements must use.

    `img_src` alone keeps the old same-origin <img>, for standalone pages that
    have to work without a second server. Not a valid measurement setup.
    """
    if frame_src:
        return (f'<iframe class="ti" src="{frame_src}" scrolling="no" '
                f'frameborder="0"></iframe>')
    return f'<img class="ti" src="{img_src}">'


def build_stage_a_page(gen, img_src, img_w, img_h, with_resize=True, frame_src=None):
    """Backbone + pooling only. The pooled grid lands at the top-left corner.

    `with_resize` runs the SVG resize filter (source is not already at model
    input size). Screenshot the top-left cols x rows to read the pooled grid.
    """
    GW, GH = gen.global_max_w, gen.global_max_h
    defs = ''
    if with_resize:
        defs += bake_dpr(build_resize_filter_xml(img_w, img_h, gen.input_w, gen.input_h))
    defs += _filter_defs(gen)

    chain = list(reversed(gen.filter_chain_ids))          # outermost first
    opens = ''.join(f'<div id="w{i}" class="L">' for i in range(len(chain)))
    closes = '</div>' * len(chain)
    css = ''.join(f'#w{i}{{filter:url(#{fid});}}' for i, fid in enumerate(chain))

    payload = _payload_element(img_src, frame_src)
    inner = f'<div class="rz">{payload}</div>' if with_resize else payload

    return f"""<!DOCTYPE html>
<html><head><meta charset="UTF-8"><style>
body{{margin:0;padding:0;background:#000;}}
#base{{position:absolute;top:0;left:0;width:{GW}px;height:{GH}px;}}
.L{{width:{GW}px;height:{GH}px;isolation:isolate;contain:layout paint;}}
.rz{{width:{gen.input_w}px;height:{gen.input_h}px;overflow:hidden;filter:url(#resize-and-gray);}}
.ti{{width:{img_w}px;height:{img_h}px;image-rendering:pixelated;display:block;border:none;}}
{css}
</style></head><body>
<svg width="0" height="0"><defs>{defs}</defs></svg>
<div id="base">{opens}{inner}{closes}</div>
</body></html>
"""


def build_full_chain_page(gen, head_filter_xml, head_fid, img_src, img_w, img_h,
                          with_resize=True, frame_src=None):
    """Backbone AND head in ONE render: image in, score pixel out.

    Stages A and B exist because scoring 100,000 (probe, identity) pairs with a
    full chain each would mean 100,000 heavy renders instead of ~1,100. That is
    a legitimate accelerator, but it has to be shown equivalent to the thing it
    accelerates, and an inference-time number has to come from the real single
    chain rather than from two renders joined by a PNG on disk. This page is
    that single chain.

    Nesting is outermost-last-filter (see `build_stage_a_page`), so the head
    goes on the OUTERMOST wrapper: it must run after the backbone, not before.
    The backbone leaves the pooled grid at the top-left, which is exactly where
    the head's `feConvolveMatrix order="cols rows"` expects to read it, so the
    score lands at pixel (0,0) -- `pos` in R, `neg` in G.

    `render_verification_html` is deliberately not reused: it still paints a
    constant and its chain produces the wrong tiles (see this module's header).
    """
    GW, GH = gen.global_max_w, gen.global_max_h
    defs = ''
    if with_resize:
        defs += bake_dpr(build_resize_filter_xml(img_w, img_h, gen.input_w, gen.input_h))
    defs += _filter_defs(gen)
    defs += bake_dpr(head_filter_xml)

    chain = list(reversed(gen.filter_chain_ids))          # outermost first
    opens = '<div id="whead" class="L">' + ''.join(
        f'<div id="w{i}" class="L">' for i in range(len(chain)))
    closes = '</div>' * (len(chain) + 1)
    css = ''.join(f'#w{i}{{filter:url(#{fid});}}' for i, fid in enumerate(chain))

    payload = _payload_element(img_src, frame_src)
    inner = f'<div class="rz">{payload}</div>' if with_resize else payload

    return f"""<!DOCTYPE html>
<html><head><meta charset="UTF-8"><style>
body{{margin:0;padding:0;background:#000;}}
#base{{position:absolute;top:0;left:0;width:{GW}px;height:{GH}px;}}
.L{{width:{GW}px;height:{GH}px;isolation:isolate;contain:layout paint;}}
#whead{{filter:url(#{head_fid});}}
.rz{{width:{gen.input_w}px;height:{gen.input_h}px;overflow:hidden;filter:url(#resize-and-gray);}}
.ti{{width:{img_w}px;height:{img_h}px;image-rendering:pixelated;display:block;border:none;}}
{css}
</style></head><body>
<svg width="0" height="0"><defs>{defs}</defs></svg>
<div id="base">{opens}{inner}{closes}</div>
</body></html>
"""


def build_stage_b_page(head_filter_xml, head_fid, grid_src, grid_w, grid_h):
    """Head only, applied to an image of tiled pooled grids.

    One render scores every tiled grid at once: the head's
    `feConvolveMatrix order="16 8"` evaluates at every output pixel, so the
    result for the grid at tile (k, m) lands at pixel (16k, 8m).

    The source stays a same-origin <img> on purpose. Stage B's input is the
    pooled grid -- data the attacker has ALREADY extracted through stage A, not
    the victim's pixels -- so putting it behind a cross-origin frame would model
    nothing. Stage A is where the target enters, and that is where the frame is.
    """
    return f"""<!DOCTYPE html>
<html><head><meta charset="UTF-8"><style>
body{{margin:0;padding:0;background:#000;}}
#base{{position:absolute;top:0;left:0;width:{grid_w}px;height:{grid_h}px;}}
#hd{{width:{grid_w}px;height:{grid_h}px;isolation:isolate;contain:layout paint;
     filter:url(#{head_fid});}}
.gi{{width:{grid_w}px;height:{grid_h}px;image-rendering:pixelated;display:block;}}
</style></head><body>
<svg width="0" height="0"><defs>{bake_dpr(head_filter_xml)}</defs></svg>
<div id="base"><div id="hd"><img class="gi" src="{grid_src}"></div></div>
</body></html>
"""
