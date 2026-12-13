#!/usr/bin/env python3
"""Reconstruct the fixed 127-word SVG encoder from frozen canonical inputs."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parents[1]
CANONICAL = HERE / "artifacts" / "canonical_600x800"
CANDIDATES = HERE / "artifacts" / "canonical_encoder_queries"
OFFICIAL = HERE / "artifacts" / "fixed_codebook127"

EXPECTED_HASHES = {
    CANONICAL / "manifest.json": "71eef576927e3b34ad0c829ce98dc80f1e494d1ffd1a69f22d08755eb49bc934",
    CANONICAL / "ground_truth.json": "deaa574135054ca3ac083f38bf9dd44498beb712b685799d5e71aa33e0276969",
    CANDIDATES / "query_manifest.json": "b6ac869e6399c8f6068973c56c7fa5b79d7e2fcfd3d859f3e6f95a87b9640e8f",
    CANDIDATES / "split7x9_kernels.json": "f05d5e69fa4ec6940ceabb403e7c6320dc5f139a1346e37fa61fbd2eb2e69443",
    CANDIDATES / "per_word_thresholds.json": "468b2bf5547a17c84c91bcc17e6cba3c90694828a48e06f17ba04d8c22fb5ee3",
    OFFICIAL / "manifest.json": "e944d13120d1b38edaf346bff18c4ec16fde4ff08f967ccb79777d40d0b441f1",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_inputs() -> dict:
    for path, expected in EXPECTED_HASHES.items():
        actual = sha256(path)
        if actual != expected:
            raise RuntimeError(f"frozen input changed: {path}: {actual}")
        print(f"[OK] {path.relative_to(HERE)}: {actual}", flush=True)
    metadata = json.loads((CANONICAL / "manifest.json").read_text(encoding="utf-8"))
    ground_truth = json.loads((CANONICAL / "ground_truth.json").read_text(encoding="utf-8"))
    if (metadata["n_pages"], metadata["width"], metadata["height"],
            metadata["device_scale_factor"]) != (329, 600, 800, 1):
        raise RuntimeError("canonical rendering contract changed")
    pages = [CANONICAL / page["path"] for page in ground_truth["pages"]]
    if len(pages) != 329 or len(set(pages)) != 329:
        raise RuntimeError("canonical page index is not exactly 329 unique pages")
    for index, path in enumerate(pages):
        if not path.is_file():
            raise RuntimeError(f"canonical page missing: {path}")
        with Image.open(path) as image:
            if image.size != (600, 800):
                raise RuntimeError(f"canonical page {index} has size {image.size}")
    return {"pages": len(pages), "size": [600, 800], "dpr": 1,
            "source_sha256": metadata["source_sha256"],
            "font_sha256": metadata["font_sha256"],
            "candidate_vocabulary": 512}


def reconstruct(output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=False)
    import prepare_fixed_codebook127 as prepare
    import build_fixed_codebook127 as build

    prepare.DATASET, prepare.CANDIDATES, prepare.OUT = CANONICAL, CANDIDATES, output
    prepare.main()
    generated = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    official = json.loads((OFFICIAL / "manifest.json").read_text(encoding="utf-8"))
    if generated != official:
        raise RuntimeError("reconstructed codebook differs from the official manifest")
    build.DATASET, build.OUT = CANONICAL, output
    build.main()
    filters = sorted(output.glob("bit_*_filter.svg"))
    if len(filters) != 7 or [path.name for path in filters] != [f"bit_{i}_filter.svg" for i in range(7)]:
        raise RuntimeError(f"expected seven bit filters, found {[path.name for path in filters]}")
    report = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "method": "deterministic reconstruction from frozen canonical pages and font-calibrated 512-word candidate bank",
        "official_manifest_exact_match": True,
        "codebook": {"words": generated["n_words"], "bits": generated["n_bits"],
                     "positive_pages": generated["positive_pages"],
                     "none_pages": generated["none_pages"],
                     "ambiguous_pages": generated["ambiguous_pages"]},
        "outputs": {path.name: sha256(path) for path in [output / "manifest.json", *filters]},
    }
    (output / "reconstruction_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    audit = validate_inputs()
    print(f"[INPUT] {audit}", flush=True)
    if args.verify_only:
        return 0
    report = reconstruct(args.output_dir.resolve())
    print(json.dumps(report, indent=2), flush=True)
    print(f"[DONE] {args.output_dir.resolve()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
