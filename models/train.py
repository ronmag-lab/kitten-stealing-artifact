#!/usr/bin/env python3
"""Prepare a dataset, train a CNN, or reconstruct the Word Search detector."""
from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def cup_command(args: argparse.Namespace) -> list[str]:
    data_dir = args.data_dir.resolve()
    images = sorted(path for path in data_dir.rglob("*") if path.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if len(images) != 606:
        raise RuntimeError(f"Cup full training requires exactly 606 images; found {len(images)} in {data_dir}")
    output = args.output_dir or (
        ROOT / "evaluation_outputs/training/full" / "cup" /
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    )
    command = [
        sys.executable, str(ROOT / "models/cup/train_cup_detector.py"),
        "--data-dir", str(data_dir), "--ckpt-dir", str(output.resolve()),
        "--epochs", str(args.epochs), "--batch", str(args.batch),
        "--lr", str(args.lr), "--seed", str(args.seed),
    ]
    if args.resume:
        command.extend(["--resume", str(args.resume.resolve())])
    return command


def catsdogs_command(args: argparse.Namespace) -> list[str]:
    output = args.output_dir or (
        ROOT / "evaluation_outputs/training/full" / "catsdogs" /
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    )
    command = [sys.executable, str(ROOT / "models/catsdogs/train_full.py"),
               "--data-dir", str(args.data_dir.resolve()),
               "--output-dir", str(output.resolve()), "--epochs", str(args.epochs),
               "--batch", str(args.batch), "--lr", str(args.lr), "--seed", str(args.seed)]
    if args.download: command.append("--download")
    if args.prepare_only: command.append("--prepare-only")
    return command


def face_command(args: argparse.Namespace) -> list[str]:
    output = args.output_dir or (
        ROOT / "evaluation_outputs/training/full" / "face" /
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    )
    command = [sys.executable, str(ROOT / "models/face/train_full.py"),
               "--data-dir", str(args.data_dir.resolve()),
               "--output-dir", str(output.resolve()),
               "--base-epochs", str(args.base_epochs), "--aug-epochs", str(args.aug_epochs),
               "--qat-epochs", str(args.qat_epochs), "--batch", str(args.batch),
               "--workers", str(args.workers), "--seed", str(args.seed)]
    if args.prepare_only:
        command.append("--prepare-only")
    if args.stop_after:
        command.extend(["--stop-after", args.stop_after])
    return command


def wordsearch_command(args: argparse.Namespace) -> list[str]:
    output = args.output_dir or (
        ROOT / "evaluation_outputs/training/full" / "wordsearch" /
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    )
    command = [sys.executable, str(ROOT / "models/wordsearch/_build/reconstruct_full.py"),
               "--output-dir", str(output.resolve())]
    if args.verify_only:
        command.append("--verify-only")
    return command


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Example from the repository root: python models/train.py wordsearch --prepare",
    )
    subparsers = parser.add_subparsers(dest="model", required=True)
    cup = subparsers.add_parser("cup", help="full 606-image Object Presence training and PTQ")
    cup.add_argument("--data-dir", type=Path,
                     default=ROOT / "models/cup/data/everyday-object-catalog")
    cup.add_argument("--output-dir", type=Path)
    cup.add_argument("--epochs", type=int, default=60)
    cup.add_argument("--batch", type=int, default=32)
    cup.add_argument("--lr", type=float, default=1e-3)
    cup.add_argument("--seed", type=int, default=42)
    cup.add_argument("--resume", type=Path)
    cup.add_argument("--prepare", action="store_true", help="check the bundled or supplied image population and exit")
    cup.add_argument("--dry-run", action="store_true",
                     help="validate the dataset and print the exact producer command")
    cats = subparsers.add_parser("catsdogs", help="full 24,998-image Cats/Dogs training and PTQ")
    cats.add_argument("--data-dir", type=Path, default=ROOT / "models/datasets/local/PetImages")
    cats.add_argument("--output-dir", type=Path)
    cats.add_argument("--download", action="store_true")
    cats.add_argument("--prepare", "--prepare-only", dest="prepare_only", action="store_true",
                      help="validate and audit the dataset. Add --download to fetch it if missing")
    cats.add_argument("--epochs", type=int, default=10)
    cats.add_argument("--batch", type=int, default=64)
    cats.add_argument("--lr", type=float, default=2e-3)
    cats.add_argument("--seed", type=int, default=777)
    cats.add_argument("--dry-run", action="store_true")
    face = subparsers.add_parser("face", help="full identity-disjoint CelebA ArcFace + QAT training")
    face.add_argument("--data-dir", type=Path, default=ROOT / "models/datasets/local/celeba")
    face.add_argument("--output-dir", type=Path)
    face.add_argument("--base-epochs", type=int, default=15)
    face.add_argument("--aug-epochs", type=int, default=25)
    face.add_argument("--qat-epochs", type=int, default=5)
    face.add_argument("--batch", type=int, default=64)
    face.add_argument("--workers", type=int, default=2)
    face.add_argument("--seed", type=int, default=777)
    face.add_argument("--prepare", "--prepare-only", dest="prepare_only", action="store_true",
                      help="validate the CelebA dataset and write the identity-split audit")
    face.add_argument("--stop-after", choices=["base"])
    face.add_argument("--dry-run", action="store_true")
    wordsearch = subparsers.add_parser(
        "wordsearch", help="rebuild the Word Search detector from the bundled inputs")
    wordsearch.add_argument("--output-dir", type=Path)
    wordsearch.add_argument("--prepare", "--verify-only", dest="verify_only", action="store_true",
                            help="verify the frozen input records and exit")
    wordsearch.add_argument("--dry-run", action="store_true")
    if len(sys.argv) == 1:
        parser.print_help()
        return 0
    args = parser.parse_args()
    command = {"cup": cup_command, "catsdogs": catsdogs_command, "face": face_command,
               "wordsearch": wordsearch_command}[args.model](args)
    if args.model == "cup" and args.prepare and not args.dry_run:
        print(f"[OK] Cup dataset contains 606 images: {args.data_dir.resolve()}")
        return 0
    print("Command: " + subprocess.list2cmdline(command), flush=True)
    if args.dry_run:
        if args.model == "cup":
            print("[OK] dataset contract and command validated", flush=True)
        elif args.model == "catsdogs":
            print("[OK] command validated; the producer validates all 24,998 images", flush=True)
        elif args.model == "face":
            print("[OK] command validated; the producer enforces 202,599 images and the seed-777 identity split", flush=True)
        else:
            print("[OK] command validated; reconstruction uses the frozen 329-page canonical dataset", flush=True)
        return 0
    subprocess.run(command, cwd=ROOT, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
