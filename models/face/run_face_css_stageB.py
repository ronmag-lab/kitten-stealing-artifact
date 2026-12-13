"""
run_face_css_stageB.py
======================
Stage B of the CSS-only face evaluation: apply each identity's head to an
image of tiled pooled grids, via real CSS filters, read back by screenshot.

One render scores every probe for that identity. The head's
`feConvolveMatrix order="16 8"` evaluates at every output pixel, so with the
grids tiled on a 16x8 lattice the dot product for the grid at tile (k, m) lands
exactly at pixel (16k, 8m). 100 renders therefore cover all
(probes x 100 identities) comparisons.

Both branch tiles are read: `score_pos` at the tile origin and `score_neg` at
(+cols) within the same tile, exactly as EmbeddingLogitsHead lays them out. The
subtraction and threshold are applied here, in the same arithmetic the terminal
filter performs.

Usage:
    python -m http.server 8735
    python run_face_css_stageA.py --refs-only --workers 4
    python run_face_css_stageB.py --grids face_pooled_css_refs.csv
"""
import argparse
import csv
import io
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
from torchvision import transforms

import face_model_kit as K
from face_css_page import build_stage_b_page
from svg_cnn_generator_generic import (
    EmbeddingLogitsHead,
    capture_pooled_activation,
    compute_embedding_score_kernel,
)

BASE = Path(K.BASE_DIR)
SERVER = 'http://localhost:8735/'
COLS, ROWS = 16, 8
CALIB_N = 200


def build_tiled_grid(grid_rows, lattice_cols):
    """Lay the 16x8 pooled grids on a lattice; tile (k,m) starts at (16k, 8m).

    Leaves one lattice column of blank space to the RIGHT of each grid so the
    head's negative branch, which lands at +cols, has somewhere to go without
    overwriting the next grid's positive branch.
    """
    n = len(grid_rows)
    rows_n = (n + lattice_cols - 1) // lattice_cols
    W = lattice_cols * COLS * 2          # x2: pos tile and neg tile per probe
    H = rows_n * ROWS
    canvas = np.zeros((H, W, 3), dtype=np.uint8)
    placement = {}
    for i, (name, vals) in enumerate(grid_rows):
        k, m = i % lattice_cols, i // lattice_cols
        x0, y0 = k * COLS * 2, m * ROWS
        g = np.asarray(vals, dtype=np.uint8).reshape(ROWS, COLS, 3)
        canvas[y0:y0 + ROWS, x0:x0 + COLS] = g
        placement[name] = (x0, y0)
    return canvas, placement, W, H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--grids', default='face_pooled_css_refs.csv')
    ap.add_argument('--lattice-cols', type=int, default=8)
    ap.add_argument('--settle-ms', type=int, default=1000)
    ap.add_argument('--out', default='face_scores_css.csv')
    args = ap.parse_args()

    try:
        urllib.request.urlopen(SERVER, timeout=3).close()
    except (urllib.error.URLError, OSError):
        raise SystemExit(f'no server at {SERVER}')

    grid_rows = []
    with open(BASE / args.grids, newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            grid_rows.append((r['image'],
                              [int(float(r[f'v{i}'])) for i in range(COLS * ROWS * 3)]))
    print(f'probes {len(grid_rows)}')

    canvas, placement, W, H = build_tiled_grid(grid_rows, args.lattice_cols)
    grid_png = BASE / 'stageB_tiles.png'
    Image.fromarray(canvas).save(grid_png)
    print(f'tiled grid {W}x{H} -> {grid_png.name}')

    int8_enc = K.load_int8()
    fp32_enc = K.load_fp32()
    _, raw_scales = K.block_scales(int8_enc)
    in_scale = raw_scales['blk_8']
    tf = transforms.Compose([
        transforms.Resize((K.IMG_H, K.IMG_W),
                          interpolation=transforms.InterpolationMode.NEAREST),
        transforms.ToTensor()])
    names200 = sorted(os.listdir(K.DEMO_FACES_DIR))[:CALIB_N]
    calib = [capture_pooled_activation(
        int8_enc, tf(Image.open(Path(K.DEMO_FACES_DIR) / n).convert('RGB')).unsqueeze(0))
        for n in names200]

    W_emb = fp32_enc.embedding.weight.detach().numpy()
    b_emb = fp32_enc.embedding.bias.detach().numpy()
    identities = json.load(open(K.JSON_PATH))['identities']

    results, t0 = [], time.time()
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(device_scale_factor=1,
                                viewport={'width': max(W, 400) + 40, 'height': H + 40})
        page.set_default_timeout(0)
        if page.evaluate('window.devicePixelRatio') != 1:
            browser.close()
            raise SystemExit('devicePixelRatio must be 1')

        for j, ident in enumerate(identities):
            ident_id = str(ident['identity_id'])
            centroid = np.asarray(ident['fp32']['centroid'], dtype=np.float64)
            kp, kn, bias_shift, _ = compute_embedding_score_kernel(
                W_emb, b_emb, centroid, in_scale, calibration_activations=calib)
            head = EmbeddingLogitsHead(kp, kn, bias_shift)
            head.cols, head.rows = COLS, ROWS
            fid = f'head_{ident_id}'
            xml = head.final_filter_xml(1, 1)          # unused; we read branches
            # Build a filter that contains ONLY the head reduction, reading the
            # tiled grid as SourceGraphic.
            body = _head_filter_body(head, COLS, ROWS, W, H)
            filt = (f'<filter id="{fid}" x="0" y="0" width="{W}" height="{H}" '
                    f'filterUnits="userSpaceOnUse" color-interpolation-filters="sRGB">'
                    f'{body}</filter>')
            pg_name = 'stageB_probe.html'
            (BASE / pg_name).write_text(
                build_stage_b_page(filt, fid, 'stageB_tiles.png', W, H), encoding='utf-8')
            page.goto(SERVER + pg_name)
            page.wait_for_timeout(args.settle_ms)
            shot = page.screenshot(clip={'x': 0, 'y': 0, 'width': W, 'height': H},
                                   animations='disabled', timeout=300000)
            a = np.asarray(Image.open(io.BytesIO(shot)).convert('RGB'), dtype=float)
            for name, (x0, y0) in placement.items():
                # both branches live at the tile origin now: pos in R, neg in G
                pos = a[y0, x0, 0] / 255.0
                neg = a[y0, x0, 1] / 255.0
                results.append({
                    'probe': name, 'identity': ident_id,
                    'pos_code': int(a[y0, x0, 0]), 'neg_code': int(a[y0, x0, 1]),
                    'score': pos - neg + bias_shift,
                    'genuine': int(name.split('_')[0] == ident_id),
                })
            el = time.time() - t0
            print(f'\r  identity {j+1}/{len(identities)}  {el:6.1f}s  '
                  f'{el/(j+1):.2f}s/identity', end='', flush=True)
        browser.close()
    print()

    with open(BASE / args.out, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)

    from eval_face_svg import roc_auc
    scores = np.array([r['score'] for r in results])
    labels = np.array([r['genuine'] for r in results])
    print()
    print(f'--- CSS path, real deployment mechanism ---')
    print(f'  comparisons {len(results)}  ({labels.sum()} genuine / '
          f'{len(labels)-labels.sum()} impostor)')
    print(f'  AUC {roc_auc(scores, labels):.4f}')
    print(f'  distinct scores {len(np.unique(scores))}/{len(scores)}')
    sat = sum(1 for r in results if r['pos_code'] in (0, 255) or r['neg_code'] in (0, 255))
    print(f'  saturated branch tiles {sat}/{len(results)}')
    g, i_ = scores[labels == 1], scores[labels == 0]
    print(f'  genuine  mean {g.mean():+.4f} std {g.std():.4f}')
    print(f'  impostor mean {i_.mean():+.4f} std {i_.std():.4f}')
    print(f'  saved -> {args.out}')


def _head_filter_body(head, cols, rows, W, H):
    """The head reduction only: RGB split, 6 convolutions, branch sums.

    Deliberately omits EmbeddingLogitsHead's feOffset/feMerge of the negative
    branch to x=cols -- here each probe already owns a 2*cols-wide tile, so the
    negative branch is placed by the same offset but within that tile.
    """
    region = f'x="0" y="0" width="{W}" height="{H}"'
    out = ''
    for ch, mat in (('R', '1 0 0 0 0  1 0 0 0 0  1 0 0 0 0  0 0 0 1 0'),
                    ('G', '0 1 0 0 0  0 1 0 0 0  0 1 0 0 0  0 0 0 1 0'),
                    ('B', '0 0 1 0 0  0 0 1 0 0  0 0 1 0 0  0 0 0 1 0')):
        out += (f'<feColorMatrix in="SourceGraphic" type="matrix" values="{mat}" '
                f'{region} result="hd_{ch}"/>')
    for sign, kernel in (('pos', head.kernel_pos), ('neg', head.kernel_neg)):
        names = []
        for ci, ch in enumerate('RGB'):
            k = ' '.join(f'{float(v):.8f}' for v in kernel[:, ci][::-1])
            nm = f'{sign}_c{ch}'
            out += (f'<feConvolveMatrix in="hd_{ch}" order="{cols} {rows}" '
                    f'kernelMatrix="{k}" divisor="1" bias="0" targetX="0" targetY="0" '
                    f'edgeMode="none" preserveAlpha="true" {region} result="{nm}"/>')
            names.append(nm)
        out += (f'<feComposite in="{names[0]}" in2="{names[1]}" operator="arithmetic" '
                f'k1="0" k2="1" k3="1" k4="0" {region} result="{sign}_rg"/>')
        out += (f'<feComposite in="{sign}_rg" in2="{names[2]}" operator="arithmetic" '
                f'k1="0" k2="1" k3="1" k4="0" {region} result="score_{sign}"/>')
    # Put the two branches in DIFFERENT CHANNELS of the same pixel instead of
    # offsetting one into a neighbouring tile and merging.
    #
    # EmbeddingLogitsHead can offset score_neg by +cols because it clips that
    # feOffset to a single tile-sized region. Here many probes are tiled on one
    # canvas, so no single region clips correctly: with a full-canvas region the
    # shifted branch carries alpha everywhere and the feMerge paints it over
    # score_pos across the whole canvas, making every "pos" read a neg value.
    # That produced AUC 0.6433 with 8700/10000 branch tiles reading as
    # saturated.
    #
    # score_pos and score_neg are grayscale (R=G=B), so keeping pos in R and
    # moving neg into G, then feBlend lighten, gives one pixel carrying both --
    # the same trick final_filter_xml uses, and it needs no offset at all.
    out += (f'<feColorMatrix in="score_pos" type="matrix" values="'
            f'1 0 0 0 0  0 0 0 0 0  0 0 0 0 0  0 0 0 1 0" '
            f'{region} result="pos_in_R"/>')
    out += (f'<feColorMatrix in="score_neg" type="matrix" values="'
            f'0 0 0 0 0  1 0 0 0 0  0 0 0 0 0  0 0 0 1 0" '
            f'{region} result="neg_in_G"/>')
    out += (f'<feBlend in="pos_in_R" in2="neg_in_G" mode="lighten" '
            f'{region} result="score_pair"/>')
    return out


if __name__ == '__main__':
    main()
