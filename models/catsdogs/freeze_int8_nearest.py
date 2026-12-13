#!/usr/bin/env python3
"""Freeze the Cats/Dogs NEAREST INT8 instance that produced the frozen Table 3 record.

PTQ is deterministic on one machine but not across CPUs (HistogramObserver bin
choice follows float rounding). Run this on the machine that produced
`experiments/01_model_accuracy/recorded/cnn/catsdogs_nearest_test_4360_calibration_640.csv`. It
rebuilds the INT8 model, compares its logits with all 5,000 frozen INT8 logits,
and writes the frozen instance only if every one is reproduced. No browser.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import catsdogs_model_kit as K  # noqa: E402

FROZEN = ROOT / "experiments/01_model_accuracy/recorded/cnn/catsdogs_nearest_test_4360_calibration_640.csv"
STAGE = HERE / "val_svg_batch_nearest"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=K.CKPT_NEAREST_INT8)
    parser.add_argument("--check-only", action="store_true", help="compare without writing")
    args = parser.parse_args()
    model = K.load_int8_nearest(rebuild=True)
    to_tensor = K.transforms.ToTensor()
    rows = list(csv.DictReader(FROZEN.open(encoding="utf-8")))
    identical = decisions = 0
    worst = 0.0
    for index, row in enumerate(rows, 1):
        with K.Image.open(STAGE / row["image"]) as image:
            logits = [float(v) for v in K.logits(model, to_tensor(image.convert("L")).unsqueeze(0))]
        frozen = [float(row["pt_logit0"]), float(row["pt_logit1"])]
        delta = max(abs(a - b) for a, b in zip(logits, frozen))
        worst = max(worst, delta)
        identical += delta < 5e-6          # frozen logits are printed to 6 decimals
        decisions += (logits[1] > logits[0]) == (frozen[1] > frozen[0])
        if index % 1000 == 0:
            print(f"  compared {index:,}/{len(rows):,}", flush=True)
    print(f"INT8 logits reproduced: {identical}/{len(rows)}  decisions: {decisions}/{len(rows)}  "
          f"max |delta| {worst:.6f}")
    if identical != len(rows):
        print("NOT FROZEN: this machine does not rebuild the INT8 instance behind the frozen record. "
              "Run on the machine that produced catsdogs_nearest_test_4360_calibration_640.csv.")
        return 2
    if args.check_only:
        print("check-only: this machine reproduces the frozen INT8 instance exactly")
        return 0
    torch.save(model.state_dict(), args.out)
    digest = hashlib.sha256(args.out.read_bytes()).hexdigest()
    print(f"wrote {args.out}\nsha256 {digest}\n"
          "Keep this newly generated checkpoint separate from the supplied official files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
