"""One-pass Face verification score via blob-SVG canvas readback.

Recovers the two-pass result in a SINGLE render: resize -> backbone -> per-identity
EmbeddingLogitsHead, all in one SVG filter chain, read out of a canvas (no screenshot,
no backdrop, no cross-origin). This is the trusted `eval_page` reader (the same one that
gives pooled MAE ~0.30 vs PyTorch), extended with the real head instead of the probe head.

For each probe the page returns two tiles: pos = R@(0,0), neg = R@(cols,0), each already
divided by 255 (out_scale=1/255, out_zp=0). Score = pos - neg + bias_shift -- exactly the
offline formula validated in eval_face_svg. Compared per probe to the PyTorch score computed
from the torch pooled activation with the same kernel.

Usage:
    python run_face_onepass.py --identity 10000
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"compiler"))
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"xo"))
from face import FACE, clip01, load_fixed_fpr_protocol, sha256_file, build_face_context, build_scored_gen, torch_score

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import json  # noqa: E402
import zipfile  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import chains  # noqa: E402  (reuse its _load helper)
import eval_page  # noqa: E402
import origins  # noqa: E402

FACE = Path(__file__).resolve().parents[3] / "models/face"














def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--identity", default="10000")
    ap.add_argument("--probes", nargs="*", default=None,
                    help="probe filenames; default = this identity's 10 genuine images")
    ap.add_argument("--n-impostor", type=int, default=5)
    ap.add_argument("--calibration-count", type=int, default=200)
    args = ap.parse_args()

    from playwright.sync_api import sync_playwright

    ctx = build_face_context(calibration_count=args.calibration_count)
    if args.identity not in ctx.identity_centroids:
        raise SystemExit(f"unknown identity {args.identity!r}")
    gen, head, kpv, knv, bias, resize_xml, K = build_scored_gen(ctx, args.identity)
    cols = head.cols
    image_dir = Path(K.DEMO_FACES_DIR)

    if args.probes:
        probes = list(args.probes)
    else:
        genuine = sorted(p.name for p in image_dir.glob(f"{args.identity}_genuine_*.png"))
        others = sorted(p.name for p in image_dir.glob("*_genuine_*.png")
                        if not p.name.startswith(f"{args.identity}_"))
        rng = np.random.default_rng(0)
        impostor = [others[i] for i in rng.choice(len(others), size=args.n_impostor, replace=False)]
        probes = genuine + impostor

    defs = eval_page.build_defs(gen, extra_prefix_xml=resize_xml, dpr=None)
    chain_ids = ["resize-and-gray"] + list(gen.filter_chain_ids)
    html = eval_page.build_eval_page(
        gen, probes, mode="logits", defs=defs, chain_ids=chain_ids,
        canvas_w=178, canvas_h=218, source_w=178, source_h=218,
        tiles=[(0, 0), (cols, 0)], out_scale=1.0 / 255.0, out_zp=0,
        title=f"face one-pass {args.identity}")
    page_name = f"_onepass_face_{args.identity}.html"
    (image_dir / page_name).write_text(html, encoding="utf-8")

    print(f"identity={args.identity}  cols={cols}  bias={bias:+.5f}  probes={len(probes)}", flush=True)
    rendered = {}
    with origins.serve(attacker_dir=image_dir, victim_dir=image_dir), sync_playwright() as p:
        browser = p.chromium.launch(headless=True, channel="chrome")
        page = browser.new_page(viewport={"width": 800, "height": 800})
        page.set_default_timeout(0)
        page.goto(f"http://{origins.ATTACKER_HOST}:{origins.ATTACKER_PORT}/{page_name}")
        fatal = page.evaluate("window.__fatal || null")
        if fatal:
            raise SystemExit(fatal)
        seen = 0
        started = time.time()
        while len(rendered) < len(probes):
            rows = page.evaluate("window.__rows.slice(%d)" % seen)
            seen += len(rows)
            for r in rows:
                if "error" in r:
                    print(f"  {r['image']}: ERROR {r['error']}", flush=True)
                    rendered[r["image"]] = None
                    continue
                pos, neg = float(r["logits"][0]), float(r["logits"][1])
                rendered[r["image"]] = (pos, neg)
            if len(rendered) < len(probes):
                time.sleep(1.0)
            if time.time() - started > 600:
                raise SystemExit("timed out waiting for renders")
        browser.close()

    genuine_set = set(sorted(p.name for p in image_dir.glob(f"{args.identity}_genuine_*.png")))
    print("\nprobe                         genuine  css_score  torch_score  d_score  css_dec torch_dec", flush=True)
    agree = 0
    n = 0
    for probe in probes:
        got = rendered.get(probe)
        if got is None:
            continue
        pos_r, neg_r = got
        css = pos_r - neg_r + bias
        tor, pos_t, neg_t = torch_score(ctx, K, image_dir / probe, kpv, knv, bias)
        gen_lbl = int(probe in genuine_set)
        css_dec = int(css > 0)
        tor_dec = int(tor > 0)
        agree += int(css_dec == tor_dec)
        n += 1
        print(f"{probe[:28]:30} {gen_lbl:^7} {css:+.4f}    {tor:+.4f}    {css - tor:+.4f}   "
              f"{css_dec:^7} {tor_dec:^7}", flush=True)
    print(f"\ncss-vs-torch decision agreement: {agree}/{n}", flush=True)


if __name__ == "__main__":
    main()
