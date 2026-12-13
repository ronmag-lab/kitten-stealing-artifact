"""Freeze the N=50 probe set the two timing drivers share.

Both `timing_sameorigin_text.py` and `bench_xo_text.py` read this CSV; neither
samples. A frozen list is what `experiments/_shared/samples/*_100.csv` does for the
other three models, and it is the only way the same-origin and cross-origin
numbers can be compared page-by-page.

Stratified on the manifest's positive/none split (254/75 over 329 pages). A
`none` page carries no word from the codebook, so nothing crosses a threshold and
the terminal dilate floods nothing -- plausibly a different render cost than a
page that fires. Leaving that split to an unstratified draw would let it land
anywhere; here it is 39 positive + 11 none, the population ratio.

    python models/wordsearch/build_textsearch_sample.py
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "artifacts" / "fixed_codebook127"
SAMPLES = HERE / "samples"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0,
                    help="0 = use the manifest's own seed, so the probe set is "
                         "tied to the codebook it probes")
    ap.add_argument("--out", default=str(SAMPLES / "textsearch_50.csv"))
    args = ap.parse_args()

    manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    pages = manifest["pages"]
    seed = args.seed or int(manifest["seed"])

    positive = [p for p in pages if p["expected_code"] != 0]
    none = [p for p in pages if p["expected_code"] == 0]
    if len(positive) != manifest["positive_pages"] or len(none) != manifest["none_pages"]:
        raise SystemExit("manifest positive/none counts disagree with its own page list")

    # Proportional allocation, rounding the positive stratum and giving the
    # remainder to `none`, so the two strata always sum to exactly n.
    n_pos = round(args.n * len(positive) / len(pages))
    n_none = args.n - n_pos
    if n_none > len(none) or n_pos > len(positive):
        raise SystemExit(f"cannot draw {n_pos}+{n_none} from {len(positive)}+{len(none)}")

    rng = np.random.default_rng(seed)
    pick = sorted(
        [positive[i] for i in rng.choice(len(positive), size=n_pos, replace=False)]
        + [none[i] for i in rng.choice(len(none), size=n_none, replace=False)],
        key=lambda p: p["page_id"])

    SAMPLES.mkdir(exist_ok=True)
    out = Path(args.out)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["page_id", "image", "expected_word",
                                           "expected_code", "expected_bits_lsb_first"])
        w.writeheader()
        for p in pick:
            w.writerow({"page_id": p["page_id"], "image": p["image"],
                        "expected_word": p["expected_word"],
                        "expected_code": p["expected_code"],
                        "expected_bits_lsb_first": "".join(
                            str(b) for b in p["expected_bits_lsb_first"])})

    print(f"seed {seed}  n {len(pick)}  positive {n_pos}  none {n_none}")
    print(f"population ratio {len(positive)}/{len(pages)} = "
          f"{len(positive) / len(pages):.3f}; sample {n_pos}/{len(pick)} = "
          f"{n_pos / len(pick):.3f}")
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
