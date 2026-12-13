#!/usr/bin/env python3
"""Adapted full Cats/Dogs training and leakage-free PTQ evaluation."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import requests
import torch
import torch.nn as nn
from PIL import Image
from torch.ao.quantization.qconfig_mapping import get_default_qconfig_mapping
from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

sys.path.insert(0, str(Path(__file__).resolve().parent))
from catsdogs_model_kit import SVG_DeepMicroStudent_Expanded  # noqa: E402


DOWNLOAD_URL = (
    "https://download.microsoft.com/download/3/E/1/"
    "3E1C3F21-ECDB-4869-8368-6DEBA77B919F/kagglecatsanddogs_5340.zip"
)
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}


class ApplyTransform(Dataset):
    def __init__(self, dataset, transform):
        self.dataset, self.transform = dataset, transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        image, label = self.dataset[index]
        return self.transform(image), label


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_and_extract(data_dir: Path) -> None:
    data_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="catsdogs_download_") as temp_name:
        archive = Path(temp_name) / "kagglecatsanddogs_5340.zip"
        print(f"[DOWNLOAD] {DOWNLOAD_URL}", flush=True)
        with requests.get(DOWNLOAD_URL, stream=True, timeout=120) as response:
            response.raise_for_status()
            with archive.open("wb") as output:
                for chunk in response.iter_content(1024 * 1024):
                    if chunk:
                        output.write(chunk)
        print(f"[DOWNLOAD] bytes={archive.stat().st_size} sha256={sha256(archive)}", flush=True)
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(data_dir.parent)
    if not data_dir.is_dir():
        raise RuntimeError(f"archive did not create {data_dir}")


def validate_and_quarantine(data_dir: Path, rejected_dir: Path) -> tuple[list[Path], list[str]]:
    paths = sorted(path for path in data_dir.rglob("*") if path.suffix.lower() in VALID_EXTENSIONS)
    corrupt = []
    for index, path in enumerate(paths, 1):
        try:
            with Image.open(path) as image:
                image.verify()
        except Exception:
            corrupt.append(path)
        if index % 2500 == 0:
            print(f"[VERIFY] {index}/{len(paths)}", flush=True)
    corrupt_relative = [path.relative_to(data_dir).as_posix() for path in corrupt]
    if len(paths) == 25_000:
        if len(corrupt) != 2:
            raise RuntimeError(f"expected two corrupt files in 25,000-image archive, found {len(corrupt)}")
        rejected_dir.mkdir(parents=True, exist_ok=False)
        for path in corrupt:
            relative = path.relative_to(data_dir)
            destination = rejected_dir / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(path), str(destination))
            print(f"[QUARANTINE] {relative.as_posix()}", flush=True)
    elif len(paths) == 24_998 and corrupt:
        raise RuntimeError(f"cleaned population still contains {len(corrupt)} corrupt image(s)")
    elif len(paths) != 24_998:
        raise RuntimeError(f"expected 25,000 raw or 24,998 cleaned images, found {len(paths)}")
    cleaned = sorted(path for path in data_dir.rglob("*") if path.suffix.lower() in VALID_EXTENSIONS)
    if len(cleaned) != 24_998:
        raise RuntimeError(f"expected 24,998 valid images after cleanup, found {len(cleaned)}")
    return cleaned, corrupt_relative


def loaders(data_dir: Path, batch: int, seed: int):
    full = datasets.ImageFolder(root=str(data_dir), transform=None)
    if full.classes != ["Cat", "Dog"] or len(full) != 24_998:
        raise RuntimeError(f"unexpected ImageFolder population/classes: {len(full)}, {full.classes}")
    indices = torch.randperm(len(full), generator=torch.Generator().manual_seed(seed)).tolist()
    split = int(len(full) * 0.8)
    train_indices, validation_indices = indices[:split], indices[split:]
    if (len(train_indices), len(validation_indices)) != (19_998, 5_000):
        raise RuntimeError("seeded split size contract failed")
    train_tf = transforms.Compose([
        transforms.Resize((64, 64), interpolation=transforms.InterpolationMode.NEAREST),
        transforms.Grayscale(num_output_channels=1), transforms.RandomHorizontalFlip(0.5),
        transforms.RandomRotation(15), transforms.ToTensor(),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((64, 64), interpolation=transforms.InterpolationMode.NEAREST),
        transforms.Grayscale(num_output_channels=1), transforms.ToTensor(),
    ])
    train = ApplyTransform(Subset(full, train_indices), train_tf)
    validation = ApplyTransform(Subset(full, validation_indices), eval_tf)
    train_loader = DataLoader(train, batch_size=batch, shuffle=True, num_workers=0)
    validation_loader = DataLoader(validation, batch_size=batch, shuffle=False, num_workers=0)
    return full, train_indices, validation_indices, train_loader, validation_loader


def evaluate(model, loader, skip: int = 0) -> dict:
    correct = total = seen = 0
    model.eval()
    with torch.no_grad():
        for images, labels in loader:
            output = model(images)
            if hasattr(output, "dequantize"):
                output = output.dequantize()
            predictions = output.argmax(1)
            for prediction, label in zip(predictions, labels):
                if seen >= skip:
                    correct += int(prediction == label)
                    total += 1
                seen += 1
    return {"skip": skip, "correct": correct, "n": total, "accuracy": correct / total}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=777)
    args = parser.parse_args()
    data_dir, output = args.data_dir.resolve(), args.output_dir.resolve()
    if not data_dir.is_dir():
        if not args.download:
            raise RuntimeError(f"dataset missing: {data_dir}; pass --download to acquire it")
        download_and_extract(data_dir)
    output.mkdir(parents=True, exist_ok=False)
    valid_paths, corrupt_relative = validate_and_quarantine(
        data_dir, output / "rejected_corrupt")
    (output / "dataset_audit.json").write_text(json.dumps({
        "source": DOWNLOAD_URL,
        "valid_images": len(valid_paths),
        "classes": {name: sum(path.parent.name == name for path in valid_paths)
                    for name in ("Cat", "Dog")},
        "corrupt_files_found_this_run": corrupt_relative,
        "validation": "Pillow Image.verify over every image",
    }, indent=2), encoding="utf-8")
    if args.prepare_only:
        print(f"[OK] prepared {len(valid_paths)} valid images at {data_dir}")
        return 0

    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full, train_idx, val_idx, train_loader, val_loader = loaders(data_dir, args.batch, args.seed)
    manifest = []
    for split, indexes in (("train", train_idx), ("calibration", val_idx[:640]),
                           ("test", val_idx[640:])):
        manifest.extend({"path": Path(full.samples[i][0]).relative_to(data_dir).as_posix(),
                         "label": int(full.samples[i][1]), "split": split} for i in indexes)
    (output / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    model = SVG_DeepMicroStudent_Expanded().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train(); loss_sum = correct = total = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(); logits = model(images); loss = criterion(logits, labels)
            loss.backward(); optimizer.step()
            loss_sum += float(loss) * labels.numel(); total += labels.numel()
            correct += int((logits.argmax(1) == labels).sum())
        scheduler.step()
        row = {"epoch": epoch, "loss": loss_sum / total, "train_accuracy": correct / total,
               "lr": scheduler.get_last_lr()[0]}
        history.append(row); print(f"[EPOCH] {epoch}/{args.epochs} {row}", flush=True)
        torch.save({"epoch": epoch, "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()},
                   output / "latest.pt")
    fp32_path = output / "catsdogs_fp32_nearest.pth"
    torch.save(model.cpu().state_dict(), fp32_path)
    fp32_test = evaluate(model.cpu(), val_loader, skip=640)

    prepared = prepare_fx(model.cpu().eval(), get_default_qconfig_mapping("fbgemm"),
                          (torch.randn(1, 1, 64, 64),))
    calibrated = 0
    with torch.no_grad():
        for images, _labels in val_loader:
            remaining = 640 - calibrated
            if remaining <= 0: break
            prepared(images[:remaining]); calibrated += min(len(images), remaining)
    if calibrated != 640:
        raise RuntimeError(f"PTQ calibrated on {calibrated}, expected 640")
    int8 = convert_fx(prepared)
    int8_path = output / "catsdogs_int8_nearest.pth"
    torch.save(int8.state_dict(), int8_path)
    int8_test = evaluate(int8, val_loader, skip=640)
    report = {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
              "provenance": "adapted: notebook preprocessing/model + paper optimizer schedule",
              "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "population": {"valid": 24998, "train": 19998, "held_out": 5000,
                             "ptq_calibration": 640, "test": 4360},
              "history": history, "fp32_test_excluding_calibration": fp32_test,
              "int8_test_excluding_calibration": int8_test,
              "outputs": {"fp32": fp32_path.name, "fp32_sha256": sha256(fp32_path),
                          "int8": int8_path.name, "int8_sha256": sha256(int8_path)}}
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DONE] {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
