"""Word-search inference time, same-origin and cross-origin. Self-contained:

    python compute_wordsearch_timing.py

No torch, no browser, no imports from the rest of the tree. If the paper and this script
disagree, the paper is wrong.

THE NUMBER IS THE FIRST SLOW RAF FRAME, RECOMPUTED HERE FROM THE RAW TRACES.

Both arms release a suppressed backdrop chain and record every `requestAnimationFrame`
interval afterwards. The inference stall is the FIRST frame slower than 1.5x that probe's own
idle period. Median 349.8 ms same-origin, 349.9 ms cross-origin, N=100 each.

WHY NOT THE DRIVER'S OWN SUMMARY. `bench_xo_text.py` also writes
`textsearch_{sameorigin,xo}_100_summary.json`, and those report ~4766 ms. That column is
`raf_inference_end`'s LAST slow frame, which is only correct when the page returns to a steady
60 FPS after the render. Under the sustained GPU load of a back-to-back N=100 run the browser
drops frames through the whole RAF window, so the last slow frame lands near the window end and
the median inflates to roughly the window length. It is an artifact of the measurement, not the
render. Do not quote it, and do not average or reconcile it with 349.8.

THREE OTHER FILES IN THE SOURCE DIRECTORY LOOK LIKE THIS RESULT AND ARE NOT. See README.md;
the short version is that `textsearch_sameorigin_50_summary.json` is a different mechanism with
n=2, and `textsearch_xo_correctness_summary.json`'s 349.8 comes from a single probe out of 40.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIXELS = 600 * 800          # the target page area, processed once per classification
N_EXPECTED = 100


def idle_thresholds(csv_path: Path) -> dict[int, float]:
    """Each probe's own idle frame period x 1.5. Measured per probe, never assumed to be 16.7."""
    out = {}
    for row in csv.DictReader(csv_path.open(encoding="utf-8")):
        period = float(row["frame_period_ms"]) if row["frame_period_ms"] else 16.7
        out[int(row["page_id"])] = period * 1.5
    return out


def arm(name: str, traces_path: Path, csv_path: Path, expected_n: int) -> dict:
    thresholds = idle_thresholds(csv_path)
    rows = json.loads(traces_path.read_text(encoding="utf-8"))["rows"]
    if len(rows) != expected_n:
        raise SystemExit(f"{traces_path}: expected {expected_n} probes, got {len(rows)}")

    firsts = []
    for row in rows:
        trace = row.get("trace") or []
        limit = thresholds.get(row["page_id"], 16.7 * 1.5)
        slow = [timestamp for timestamp, delta in trace if delta > limit]
        if slow:
            firsts.append(slow[0])
    firsts.sort()
    if not firsts:
        raise SystemExit(f"{traces_path}: no probe ever stalled -- nothing was measured")
    median = statistics.median(firsts)
    return {
        "arm": name, "n": len(firsts),
        "median_ms": round(median, 1),
        "p25_ms": round(firsts[len(firsts) // 4], 1),
        "p75_ms": round(firsts[3 * len(firsts) // 4], 1),
        "min_ms": round(firsts[0], 1),
        "max_ms": round(firsts[-1], 1),
        "px_per_s": round(PIXELS / (median / 1000.0)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--same-traces", type=Path,
                    default=HERE / "textsearch_sameorigin_100_traces.json")
    ap.add_argument("--same-csv", type=Path, default=HERE / "textsearch_sameorigin_100.csv")
    ap.add_argument("--cross-traces", type=Path,
                    default=HERE / "textsearch_xo_100_traces.json")
    ap.add_argument("--cross-csv", type=Path, default=HERE / "textsearch_xo_100.csv")
    ap.add_argument("--n", type=int, default=N_EXPECTED,
                    help="expected probe count in each trace (default: 100)")
    args = ap.parse_args()
    same = arm("same-origin", args.same_traces, args.same_csv, args.n)
    cross = arm("cross-origin", args.cross_traces, args.cross_csv, args.n)

    deployed = json.loads((HERE / "textsearch_complexity.json").read_text(encoding="utf-8"))
    fanout = json.loads((HERE / "textsearch_complexity_fanout.json").read_text(encoding="utf-8"))

    print("Word search -- inference time (first slow RAF frame after chain release)\n")
    print(f"  {'arm':13} {'n':>4} {'median':>9} {'IQR':>15} {'range':>16} {'px/s':>12}")
    for a in (same, cross):
        print(f"  {a['arm']:13} {a['n']:>4} {a['median_ms']:>8.1f}ms "
              f"{a['p25_ms']:>7.1f}-{a['p75_ms']:<7.1f} "
              f"{a['min_ms']:>7.1f}-{a['max_ms']:<8.1f} {a['px_per_s']:>12,d}")

    print(f"\n  pixels processed   {PIXELS:,d} (600x800 target page, once per classification)")
    print("\n  filter complexity")
    print(f"    timed graph      {fanout['filter_element_count']:,d} primitives / "
          f"{fanout['filter_size_bytes']:,d} bytes   "
          f"({fanout['feConvolveMatrix']} convolves, one combined fan-out filter)")
    print(f"    deployed payload {deployed['filter_element_count']:,d} primitives / "
          f"{deployed['filter_size_bytes']:,d} bytes   "
          f"({deployed['n_bit_filters']} separate bit filters)")
    print("\n  The timed graph is the fan-out filter: 127 word detectors computed once and"
          "\n  shared across the seven bit trees. The deployed per-bit payload rebuilds each"
          "\n  word inside every bit that contains it, which is why it is 3.6x the primitives.")


if __name__ == "__main__":
    main()
