"""Inference time for the word-search row of `tab:inference-time-complexity`,
BOTH origins in one driver (`--origin cross` / `--origin same`).

The `cross` target is a genuine cross-origin `<iframe>` on a different host AND
port (`xo/origins.py`), serving one `<img>` and no script, with
`Cross-Origin-Resource-Policy: same-origin` and no CORS headers -- the attacker
holds none of its pixels. The `same` target is an `<img>` served over http from
the ATTACKER'S OWN origin -- genuinely same-origin, the same policy the other
three scenarios' same-origin arm uses (`analysis/timing_sameorigin.py` serves
attacker_dir == victim_dir == image_dir over http). It is the exact origin-flip
of the cross-origin arm: same http mechanism, target on the attacker origin
instead of the victim origin. Everything else (the combined backdrop, the RAF
measurement, the stripe read) is IDENTICAL, so the two inference times are
directly comparable and differ only in the target's origin.

ALL SEVEN BITS IN ONE BACKDROP PASS. ONE combined filter
(`run_fixed_codebook_accuracy.combined_stripes_filter`) reads the target once,
runs all seven bit-detectors in parallel (127 shared word detectors fanned out
to seven OR-trees, 339 convolves), and paints each bit's flood into its own
horizontal stripe of one 600x800 layer. One screenshot reads all seven stripes.
This is why the SAME-ORIGIN arm also runs here and NOT as a canvas: a single
~1,400-primitive filter exceeds the per-filter cap in the canvas `<image>` /
`ctx.filter` path (the filter is silently dropped, or hangs), so the fan-out
combined filter only runs under `backdrop-filter` on the GPU.

SETTLE IS RAF, the method the three other model rows use (`bench_xo.py`):
`timing.record_raf_window` + `timing.raf_inference_end`. The combined chain is
one heavy 1,400-primitive filter released in a single DOM mutation (removing the
suppressor stylesheet), which stalls the main thread once (~330 ms) -- RAF
catches that as the inference time. The earlier seven-sequential-passes design
released seven tiny chains that never stalled, so RAF read 0 ms; collapsing to
one heavy pass is what makes RAF work here. (An earlier "16.5 s forcing
screenshot" was a cold-capture artifact, NOT compute -- a wait-then-screenshot
sweep read correct codes at every wait down to 0.3 s. Pixels are ready fast; RAF
~400 ms is the real number. The `pixels` settle signal is kept only for A/B.)

GPU RESILIENCE. A heavy backdrop chain can kill Chrome's GPU process on a
screenshot (`Page.captureScreenshot: Unable to capture screenshot`,
`[[face-backdrop-needs-disable-gpu]]`); `--disable-gpu` fixes it but is a
forbidden rendering flag. Instead each probe runs in a fresh Chrome (teardown),
and a browser/GPU crash relaunches and retries the SAME probe up to
`--max-attempts` times before the probe is marked `failed` and the run CONTINUES
-- one hiccup never aborts an N=100 collection. `--cooldown-ms` idles the GPU
between probes. The fan-out (339 vs 1208 convolves) also makes the chain light
enough to largely avoid the death.

READBACK IS A FULL-FRAME PLAYWRIGHT SCREENSHOT, SLICED IN PYTHON. Never a clipped
capture: a clipped screenshot of a `backdrop-filter` layer cannot see the stack
below it. On THIS page shape (`xo_page`'s -- one backdrop layer over an iframe in
a `#stage`, the shape face/cup/cats-dogs already capture with `pg.screenshot()`)
the full-frame capture is pixel-exact against the victim PNG chain-off (MAE 0.00)
and reads white_frac 1.0/0.0 per stripe. `mss` is NOT used here: on this shape it
grabbed whatever OS window was on top, not the automation window.

THE CAPTURE IS GATED. Before release the layer is transparent, so the chain-off
capture must equal the victim page; the driver checks that against the source PNG
(`--calib-mae`, measured 0.00 on a healthy probe) before trusting any stripe.

THE FLOOD/STRIPE TERMINAL. Each bit floods its whole region white if fired (five
chained `dilate radius="250"` + 255-matrix, from `poc_split_28x9.html`), then the
flood is clipped to that bit's stripe. A fired stripe reads white_frac > 0.5; the
accuracy runner's 25x25 blob would be 0.13% of a stripe and would not survive a
screenshot.

    python experiments/_shared/wordsearch/bench_xo_text.py --n 10
    python experiments/_shared/wordsearch/bench_xo_text.py
"""
from __future__ import annotations

import argparse
import base64
import csv
import io as _io
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"models/wordsearch"))
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parents[3] / "models/wordsearch"
REPO = HERE.parents[1]
OUT = HERE / "artifacts" / "fixed_codebook127"
DATASET = HERE / "artifacts" / "canonical_600x800"
WORK = HERE / "_bench_xo_work"
sys.path.insert(0, str(HERE))
for extra in ("analysis", "compiler", "xo"):
    sys.path.insert(0, str(REPO / extra if extra=='compiler' else REPO / "experiments/_shared" / extra))

import origins  # noqa: E402
import proc_cost  # noqa: E402
import run_fixed_codebook_accuracy as acc  # noqa: E402
import timing  # noqa: E402
import xo_page  # noqa: E402
import xo_proof  # noqa: E402


class _Retry(Exception):
    """A per-probe failure worth relaunching for (GPU/capture/transient)."""


def _kill_orphan_chrome():
    """Kill leftover automation Chrome so a wedged GPU process is fully reset.

    A crashed backdrop render leaves chrome.exe children that br.close() does not
    reap; they pin the GPU process, so every relaunch keeps failing until they
    are gone. Matches only Playwright's automation Chrome (--enable-automation /
    --remote-debugging-port / --headless), never the user's own browser.
    """
    ps = (r"Get-CimInstance Win32_Process -Filter \"Name='chrome.exe'\" | "
          r"Where-Object { $_.CommandLine -match "
          r"'enable-automation|--remote-debugging-port|--headless' } | "
          r"ForEach-Object { try { Stop-Process -Id $_.ProcessId -Force "
          r"-ErrorAction Stop } catch {} }")
    try:
        subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                       timeout=30, capture_output=True)
    except Exception:
        pass

WIDTH, HEIGHT = acc.WIDTH, acc.HEIGHT
N_BITS = 7
BANDS = [(round(k * HEIGHT / N_BITS), round((k + 1) * HEIGHT / N_BITS))
         for k in range(N_BITS)]

FIELDS = (["page_id", "expected_word", "expected_code", "frozen_code", "xo_code",
           "xo_bits_lsb_first", "agree_expected", "agree_frozen",
           "inference_metric", "inference_ms", "settle_polls",
           "forcing_screenshot_ms", "converged"]
          + [f"bit{bit}_white_frac" for bit in range(N_BITS)]
          + ["device_pixel_ratio", "frame_period_ms", "calib_mae", "nodes", "js_heap_mb", "layout_ms",
             "recalc_style_ms", "script_ms", "cpu_seconds", "peak_rss_mb",
             "cost_window_ms", "xo_verified", "xo_page_origin", "xo_frame_origin",
             "xo_doc_blocked", "xo_loc_blocked", "xo_control_verified",
             "attempts", "failed"])

# xo_page.build_backdrop_page's shape, verbatim except that one backdrop layer
# carries the ONE combined filter and is toggled on from JS. Every other rule
# (isolation, contain, the stage covering the source, the pixelated iframe) is
# load-bearing and kept.
PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><title>word-search cross-origin</title><style>
 html,body{{margin:0;padding:0;background:#000;overflow:hidden}}
 #stage{{position:absolute;left:0;top:0;width:{w}px;height:{h}px}}
 .ti{{position:absolute;left:0;top:0;width:{w}px;height:{h}px;
   image-rendering:pixelated;display:block;border:none}}
 #lyr{{position:absolute;left:0;top:0;width:{w}px;height:{h}px;
   background:transparent;pointer-events:none;isolation:isolate;contain:layout paint;
   will-change:transform;
   -webkit-backdrop-filter:none;backdrop-filter:none}}
 #lyr.on{{backdrop-filter:url(#combined)}}
</style></head><body>
<svg width="0" height="0" xmlns="http://www.w3.org/2000/svg"><defs id="runtime-defs"></defs></svg>
<div id="stage">
  {payload}
  <div id="lyr"></div>
</div>
<script>
const displayDpr = window.devicePixelRatio || 1;
// Keep the learned detector on its canonical 600x800 integer pixel grid.
// The browser may paint that CSS grid to a larger physical backing store; the
// driver normalizes only the screenshot readback, never the detector input.
const dpr = 1;
document.body.style.zoom = 1 / displayDpr;
document.getElementById('runtime-defs').innerHTML = `{defs}`;
window.__release = function () {{ document.getElementById('lyr').className = 'on'; }};
window.__reset   = function () {{ document.getElementById('lyr').className = '';   }};
// RAF path: arm the combined chain through the class while the suppressor
// stylesheet (`*{{backdrop-filter:none!important}}`) is still in the document, so
// arming paints nothing; the release is one DOM mutation that removes the
// suppressor and makes the whole chain live at once, exactly as bench_xo.py
// times the other three models. `#lyr.on` uses ONLY the unprefixed
// `backdrop-filter`, because the suppressor covers only that property -- a
// `-webkit-` copy would stay live under suppression and every measurement would
// time the full chain.
window.__armed = function () {{
  return document.getElementById('lyr').className === 'on'
      && !!document.getElementById('__chain_off');
}};
</script>
</body></html>
"""


def build_combined_defs() -> str:
    manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    specs = json.loads((OUT / "split7x9_kernels.json").read_text(encoding="utf-8"))
    thresholds = {w: float(v) for w, v in
                  json.loads((OUT / "per_word_thresholds.json").read_text(
                      encoding="utf-8"))["thresholds"].items()}
    return acc.combined_stripes_filter(manifest["bit_groups"], specs, thresholds,
                                       filter_id="combined")


def grab(page) -> np.ndarray:
    """The transformed stage, RGB float, from a whole-frame capture."""
    png = page.screenshot()
    frame = np.asarray(Image.open(_io.BytesIO(png)).convert("RGB"), dtype=np.float64)
    return frame[:HEIGHT, :WIDTH, :]


def stripe_fracs(frame: np.ndarray) -> list[float]:
    return [float((frame[y0:y1].max(axis=2) >= 128).mean()) for (y0, y1) in BANDS]


def load_sample(path: Path, limit: int) -> list[dict]:
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    if not rows:
        raise SystemExit(f"{path} is empty; run build_textsearch_sample.py")
    return rows[:limit] if limit else rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sample", default=str(HERE / "samples" / "textsearch_100.csv"))
    ap.add_argument("--n", type=int, default=0, help="0 = the whole frozen sample")
    ap.add_argument("--settle-ms", type=int, default=4000,
                    help="chain-off dwell so the victim iframe is fully loaded")
    ap.add_argument("--settle-signal", default="raf", choices=("raf", "pixels"),
                    help="'raf': bench_xo.py's protocol -- arm the combined chain "
                         "under the suppressor, release it with one DOM mutation, "
                         "record the RAF window (the method the other three model "
                         "rows use). 'pixels': poll the composited output mean.")
    ap.add_argument("--raf-window-ms", type=int, default=5000,
                    help="raf signal: fixed RAF recording window (settle is <0.5 s, "
                         "so 5 s gives a long steady tail with minimal GPU load)")
    ap.add_argument("--poll-ms", type=int, default=100, help="pixels signal: poll interval")
    ap.add_argument("--stable-polls", type=int, default=5)
    ap.add_argument("--min-change", type=float, default=1.0,
                    help="stage-mean change (0-255) below which a poll is stable")
    ap.add_argument("--max-settle-ms", type=int, default=30000)
    ap.add_argument("--calib-mae", type=float, default=2.0,
                    help="ceiling on |chain-off capture - source PNG|; ~0 when healthy")
    ap.add_argument("--origin", default="cross", choices=("cross", "same"),
                    help="'cross': target is a cross-origin <iframe> on the victim "
                         "origin (the attacker cannot read the pixels). 'same': target "
                         "is an <img> served over http from the ATTACKER'S OWN origin "
                         "(same-origin, as the other 3 scenarios' same-origin arm is). "
                         "SAME COMBINED backdrop + RAF measurement either "
                         "way, so the two inference times are directly comparable "
                         "and differ only in the target's origin.")
    ap.add_argument("--timing-only", action="store_true",
                    help="skip the chain-ON stripe screenshot (the GPU killer) and "
                         "record only the RAF settle time; codes are left blank. Use "
                         "for the N=100 timing collection; correctness comes from a "
                         "separate low-N pass. Keeps the GPU alive over a long run.")
    ap.add_argument("--max-attempts", type=int, default=4,
                    help="relaunch+retry a probe this many times on a browser/GPU "
                         "crash (Page.captureScreenshot etc.) before marking it failed")
    ap.add_argument("--cooldown-ms", type=int, default=8000,
                    help="after EACH probe: kill orphan Chrome + idle this long so "
                         "GPU/RAM never accumulate to the death threshold")
    ap.add_argument("--gpu-reset-every", type=int, default=0,
                    help="every N probes, proactively kill orphan Chrome and cool "
                         "down so the GPU never reaches its death threshold (0=off)")
    ap.add_argument("--fail-cooldown-ms", type=int, default=12000,
                    help="after a crash: kill orphan Chrome then idle this long so "
                         "the GPU process fully restarts before the retry")
    ap.add_argument("--window-x", type=int, default=1930)
    ap.add_argument("--window-y", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    if not args.out:
        args.out = str(OUT / (f"textsearch_sameorigin_100.csv" if args.origin == "same"
                              else "textsearch_xo_100.csv"))

    from playwright.sync_api import Error as PWError, sync_playwright

    probes = load_sample(Path(args.sample), args.n)
    frozen_rows = json.loads((OUT / "n329_full28_results.json").read_text(encoding="utf-8"))
    frozen_codes = {int(row["page_id"]): int(row["code"]) for row in frozen_rows}
    WORK.mkdir(exist_ok=True)
    out = Path(args.out)

    timing.require_headed(False)
    print(f"probes {len(probes)}  origin={args.origin}  stage {WIDTH}x{HEIGHT}  ONE combined backdrop pass  "
          f"settle poll {args.poll_ms}ms x{args.stable_polls}  TEARDOWN per probe", flush=True)

    rows, traces = [], []
    with origins.serve(attacker_dir=WORK, victim_dir=DATASET / "pages") as o, \
            sync_playwright() as p:
        defs = build_combined_defs()
        for i, probe in enumerate(probes):
            page_id = int(probe["page_id"])
            name = Path(probe["image"]).name
            if args.gpu_reset_every and i > 0 and i % args.gpu_reset_every == 0:
                # Proactive GPU reset: the death is cumulative over ~5-7 heavy
                # backdrop captures, so clear orphans and let the GPU settle
                # BEFORE it reaches the threshold, not only after it dies.
                print(f"  [{i+1}/{len(probes)}] proactive GPU reset", flush=True)
                _kill_orphan_chrome()
                time.sleep(args.fail_cooldown_ms / 1000.0)
            if args.origin == "same":
                # Serve the target image over http from the ATTACKER'S OWN origin
                # (copied into the attacker dir), so it is genuinely same-origin
                # the way the other three scenarios' same-origin arm is
                # (analysis/timing_sameorigin.py serves attacker_dir == victim_dir
                # == image_dir over http). This is the exact origin-flip of the
                # cross-origin arm below -- same http mechanism, target on the
                # attacker origin instead of the victim origin -- not a data: URI.
                import shutil
                shutil.copyfile(DATASET / probe["image"], WORK / name)
                payload = (f'<img class="ti" src="{name}" '
                           f'width="{WIDTH}" height="{HEIGHT}">')
            else:
                payload = xo_page.payload_element(frame_src=o.frame_url(name),
                                                  w=WIDTH, h=HEIGHT)
            (WORK / "bench.html").write_text(
                PAGE.format(w=WIDTH, h=HEIGHT, defs=defs, payload=payload),
                encoding="utf-8")

            row = None
            trace = None
            attempts_used = 0
            for attempt in range(1, args.max_attempts + 1):
                attempts_used = attempt
                br = None
                try:
                    # FRESH Chrome per probe: no compositor or JIT cache carried over.
                    br = p.chromium.launch(headless=False, channel="chrome",
                                           args=[f"--window-position={args.window_x},{args.window_y}",
                                                 f"--window-size={WIDTH + 40},{HEIGHT + 120}"])
                    ctx = br.new_context(no_viewport=True)
                    if args.settle_signal == "raf":
                        # Chain inert before first paint, so the release is the first time
                        # the combined chain runs -- bench_xo.py does the same.
                        timing.install_suppressor(ctx)
                    pg = ctx.new_page()
                    pg.set_default_timeout(180000)
                    pg.goto(o.attacker + "bench.html", wait_until="load")
                    if i == 0:
                        # channel='chrome' is the REAL installed Chrome, not the bundled
                        # Playwright Chromium. Printed so the run states its browser.
                        print(f"  browser: {br.version}  ua: "
                              f"{pg.evaluate('navigator.userAgent')}", flush=True)
                    dpr = pg.evaluate("window.devicePixelRatio")
                    if not dpr or dpr <= 0:
                        br.close()
                        raise SystemExit(f"invalid devicePixelRatio reported by Chrome: {dpr}")
                    pg.wait_for_timeout(args.settle_ms)          # victim loaded, chain still off
                    if args.origin == "same":
                        xo_ok = False   # a same-origin <img> is readable BY DEFINITION;
                                        # recorded, not gated -- this arm is not isolated.
                        xo_cols = {key: "" for key in (
                            "xo_page_origin", "xo_frame_origin", "xo_doc_blocked",
                            "xo_loc_blocked")}
                        xo_control = "N/A"
                    else:
                        rec = xo_proof.check(pg, "iframe.ti")
                        xo_proof.assert_isolated(rec)
                        xo_ok = True
                        xo_cols = xo_proof.columns(rec)
                        xo_cols.pop("xo_verified")
                        if i == 0:
                            xo_proof.assert_non_vacuous(pg)
                        xo_control = "YES"

                    # Capture gate: chain off must equal the victim page.
                    source = np.asarray(Image.open(DATASET / probe["image"]).convert("RGB"),
                                        dtype=np.float64)
                    before = grab(pg)
                    calib_mae = (float(np.abs(before - source).mean())
                                 if before.shape == source.shape else float("inf"))
                    if calib_mae > args.calib_mae:
                        raise _Retry(
                            f"chain-off capture differs from victim by MAE {calib_mae:.1f} "
                            f"(limit {args.calib_mae})")

                    met = timing.cdp_metrics(pg)
                    base = proc_cost.idle_rate(os.getpid(), seconds=1.5)
                    fp, _ = timing.measure_frame_period(pg)      # idle period, chain off
                    idle_thresh = fp * 1.5

                    def read_tile():
                        return float(grab(pg).mean())

                    settle_trace = []
                    if args.settle_signal == "raf":
                        # Arm the combined chain under the suppressor (paints nothing),
                        # confirm it is still inert, then release with ONE DOM mutation
                        # and record the whole RAF window. This is a heavy 3,638-primitive
                        # chain released at once, the same shape the other three models
                        # time, so the main thread should stall on the release.
                        pg.evaluate("() => window.__release()")   # add class, still suppressed
                        pg.wait_for_timeout(200)
                        if not pg.evaluate("() => window.__armed()"):
                            raise _Retry("chain not armed-under-suppressor")
                        still = grab(pg)
                        if float(np.abs(still - source).mean()) > args.calib_mae:
                            raise _Retry("chain painting while suppressed")
                        with proc_cost.TimelineSampler(os.getpid()) as samp:
                            deltas = timing.record_raf_window(
                                pg, "var e=document.getElementById('%s'); if(e)e.remove();"
                                    % timing.SUPPRESS_ID,
                                window_ms=args.raf_window_ms)
                        rr = timing.raf_inference_end(deltas, idle_thresh)
                        settle_ms = rr["inference_end_ms"]
                        converged = rr["steady_tail_ok"] and rr["n_slow_frames"] > 0
                        polls = rr["frames"]
                        forcing_ms = rr["max_frame_ms"]
                        settle_trace = deltas
                    else:
                        with proc_cost.TimelineSampler(os.getpid()) as samp:
                            r = timing.measure_render_settle(
                                pg, read_tile,
                                t0_release=lambda: pg.evaluate("() => window.__release()"),
                                poll_ms=args.poll_ms, stable_polls=args.stable_polls,
                                max_ms=args.max_settle_ms, min_change=args.min_change)
                        settle_ms = r["settle_ms"] if r["converged"] else float("nan")
                        converged = r["converged"]
                        polls = r["polls"]
                        forcing_ms = r["trace"][0][0] if r["trace"] else float("nan")
                        settle_trace = r["trace"]
                    cost = samp.window_cost(
                        settle_ms if (converged and settle_ms == settle_ms) else args.max_settle_ms,
                        baseline_rate=base)

                    # ONE read of the seven stripes -- SKIPPED in --timing-only.
                    # This chain-ON screenshot forces a full raster of the heavy
                    # combined backdrop, and THAT capture (not the RAF display
                    # compositing) is what wedges Chrome's GPU over a long run.
                    # The timing is the RAF settle above, which needs no capture;
                    # per-probe code verification is redundant with the separate
                    # correctness pass (10/10), so a timing-only run omits it and
                    # the GPU survives. Codes are left blank on those rows.
                    if args.timing_only:
                        fracs = [None] * N_BITS
                        bits, code = None, None
                    else:
                        fracs = stripe_fracs(grab(pg))
                        bits = [1 if f > 0.5 else 0 for f in fracs]
                        code = sum(bit << index for index, bit in enumerate(bits))
                    br.close()                                   # TEARDOWN

                    row = {"page_id": page_id, "expected_word": probe["expected_word"],
                           "expected_code": int(probe["expected_code"]),
                           "frozen_code": frozen_codes[page_id],
                           "xo_code": "" if code is None else code,
                           "xo_bits_lsb_first": "" if bits is None else "".join(str(b) for b in bits),
                           "agree_expected": "" if code is None else int(code == int(probe["expected_code"])),
                           "agree_frozen": "" if code is None else int(code == frozen_codes[page_id]),
                           "inference_metric": ("first_slow_raf_ms" if args.settle_signal == "raf"
                                                else "render_settle_ms"),
                           "inference_ms": round(settle_ms, 1) if converged else "",
                           "settle_polls": polls,
                           "forcing_screenshot_ms": round(forcing_ms, 1),
                           "converged": "YES" if converged else "NO",
                           "device_pixel_ratio": float(dpr),
                           "frame_period_ms": round(fp, 2), "calib_mae": round(calib_mae, 3),
                           "nodes": met["nodes"], "js_heap_mb": met["js_heap_mb"],
                           "layout_ms": met["layout_ms"], "recalc_style_ms": met["recalc_style_ms"],
                           "script_ms": met["script_ms"], "cpu_seconds": cost["cpu_seconds"],
                           "peak_rss_mb": cost["peak_rss_mb"],
                           "cost_window_ms": cost["cost_window_ms"],
                           "xo_verified": "YES" if xo_ok else "NO",
                           **xo_cols, "xo_control_verified": xo_control}
                    row.update({f"bit{bit}_white_frac":
                                ("" if fracs[bit] is None else round(fracs[bit], 4))
                                for bit in range(N_BITS)})
                    trace = {"page_id": page_id, "signal": args.settle_signal,
                             "trace": settle_trace}
                    row["attempts"] = attempt
                    row["failed"] = "NO"
                    print(f"  [{i+1}/{len(probes)}] page {page_id:>4}  settle "
                          f"{('%.0f' % settle_ms) if converged else 'NO':>6}ms  "
                          f"polls {polls:>4}  code {('---' if code is None else str(code)):>3} "
                          f"(expected {probe['expected_code']:>3})  calib {calib_mae:.2f}  "
                          f"iso {'YES' if xo_ok else 'no'}"
                          f"{'  [retry %d]' % attempt if attempt > 1 else ''}", flush=True)
                    break
                except SystemExit:
                    raise
                except (PWError, _Retry) as exc:
                    try:
                        if br is not None:
                            br.close()
                    except Exception:
                        pass
                    print(f"  [{i+1}/{len(probes)}] page {page_id} attempt {attempt}/"
                          f"{args.max_attempts} failed: {str(exc)[:90]} -- killing "
                          f"orphan Chrome, cooling down, relaunching", flush=True)
                    _kill_orphan_chrome()
                    time.sleep(args.fail_cooldown_ms / 1000.0)
            if row is None:
                row = {k: "" for k in FIELDS}
                row.update({"page_id": page_id, "expected_word": probe["expected_word"],
                            "expected_code": int(probe["expected_code"]),
                            "frozen_code": frozen_codes[page_id],
                            "converged": "NO", "attempts": args.max_attempts,
                            "failed": "YES", "xo_verified": "NO"})
                trace = {"page_id": page_id, "failed": True}
                print(f"  [{i+1}/{len(probes)}] page {page_id} FAILED after "
                      f"{args.max_attempts} attempts", flush=True)
            rows.append(row)
            traces.append(trace)
            with out.open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=FIELDS)
                w.writeheader()
                w.writerows(rows)
            # Clean state after EVERY probe: crashed backdrops leave chrome
            # orphans that pin GPU/RAM, and the death is cumulative -- so reap
            # them and let the GPU settle each time, not only after a visible
            # failure. This is what keeps a 100-probe run from degrading.
            _kill_orphan_chrome()
            time.sleep(args.cooldown_ms / 1000.0)

    for png in WORK.glob("*.png"):        # the same-origin http copies
        try:
            png.unlink()
        except OSError:
            pass
    out.with_name(out.stem + "_traces.json").write_text(
        json.dumps({"n": len(rows), "rows": traces}), encoding="utf-8")

    def _nums(key, src):
        return sorted(r[key] for r in src if isinstance(r[key], (int, float)))

    settled = [r for r in rows if r["converged"] == "YES" and r["failed"] != "YES"]
    failed = [r for r in rows if r["failed"] == "YES"]
    ms = _nums("inference_ms", settled)
    forcing = _nums("forcing_screenshot_ms", settled)
    summary = {
        "origin": args.origin,
        "n_probes": len(rows), "n_converged": len(settled), "n_failed": len(failed),
        "failed_pages": [r["page_id"] for r in failed],
        "inference_metric": ("first_slow_raf_ms" if args.settle_signal == "raf"
                             else "render_settle_ms"),
        "inference_ms_median": statistics.median(ms) if ms else None,
        "inference_ms_p90": ms[int(0.9 * (len(ms) - 1))] if ms else None,
        "inference_ms_min": ms[0] if ms else None,
        "inference_ms_max": ms[-1] if ms else None,
        "forcing_screenshot_ms_median": statistics.median(forcing) if forcing else None,
        "settle_polls_set": sorted({r["settle_polls"] for r in settled}),
        "xo_verified": sum(r["xo_verified"] == "YES" for r in rows),
        "agree_expected": sum(r["agree_expected"] for r in rows if r["agree_expected"] != ""),
        "agree_frozen": sum(r["agree_frozen"] for r in rows if r["agree_frozen"] != ""),
        "pixels_processed": WIDTH * HEIGHT,
        "xo_processing_rate_px_per_s": (round(WIDTH * HEIGHT / (statistics.median(ms) / 1000.0), 1)
                                        if ms else None),
    }
    out.with_name(out.stem + "_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n--- word-search {args.origin}-origin, {len(rows)} probes "
          f"({len(settled)} converged) ---")
    if ms:
        print(f"  {summary['inference_metric']} : median {summary['inference_ms_median']:.0f}  "
              f"p90 {summary['inference_ms_p90']:.0f}")
    print(f"  settle poll counts seen  : {summary['settle_polls_set']}")
    if args.origin == "cross":
        print(f"  isolation verified       : {summary['xo_verified']}/{len(rows)}")
        compared = sum(r["agree_frozen"] != "" for r in rows)
        if compared:
            print(f"  frozen output reproduced : {summary['agree_frozen']}/{compared}")
    else:
        print("  isolation verified       : N/A (same-origin control)")
    print(f"  failed (GPU) probes      : {summary['n_failed']}  {summary['failed_pages']}")
    print(f"  saved -> {out}")


if __name__ == "__main__":
    main()
