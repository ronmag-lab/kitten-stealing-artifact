"""
train_cup_detector.py
=====================
Binary classifier: cup (1) vs not-cup (0)
Dataset : arpitatomar04/everyday-object-catalog (Kaggle)
Backbone: SVG_DeepMicroStudent_Expanded — identical to cats/dogs SVG pipeline

Works on: local Windows/Mac  AND  AIRCC Slurm cluster (power-gpu, PyTorch 25.10 container)

Usage — local:
    KAGGLE_USERNAME=xxx KAGGLE_KEY=yyy python train_cup_detector.py

Usage — cluster (called from sbatch, paths injected by the .sbatch file):
    python train_cup_detector.py \
        --data-dir /oren_prj/data/everyday-object-catalog \
        --ckpt-dir /oren_prj/checkpoints/cup-detector \
        --epochs 60

Resume after preemption (handled automatically by the .sbatch file):
    python train_cup_detector.py ... --resume /oren_prj/checkpoints/cup-detector/latest.pt
"""

import os
import sys
import copy
import json
import signal
import zipfile
import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.ao.quantization.quantize_fx import prepare_fx, convert_fx
from torch.ao.quantization.qconfig_mapping import get_default_qconfig_mapping



# ──────────────────────────────────────────────────────────────────────────────
# 0.  CLI args  (paths + hyper-params all overridable)
# ──────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    # credentials
    p.add_argument("--username", default=os.environ.get("KAGGLE_USERNAME", ""))
    p.add_argument("--key",      default=os.environ.get("KAGGLE_KEY",      ""))
    # paths
    p.add_argument("--data-dir", default="./data/everyday-object-catalog", type=Path)
    p.add_argument("--ckpt-dir", default="./checkpoints",                  type=Path)
    # training
    p.add_argument("--epochs",   type=int,   default=60)
    p.add_argument("--batch",    type=int,   default=32)
    p.add_argument("--lr",       type=float, default=1e-3)
    p.add_argument("--seed",     type=int,   default=42)
    # preemption / resume
    p.add_argument("--resume",   type=Path,  default=None,
                   help="Path to latest.pt checkpoint to resume from")
    return p.parse_args()


# ──────────────────────────────────────────────────────────────────────────────
# 1.  SIGTERM handler  (required by AIRCC cluster contract)
# ──────────────────────────────────────────────────────────────────────────────

_SAVE_STATE = {}   # filled in during training

def _sigterm_handler(signum, frame):
    """
    Called when Slurm preempts the job.
    Atomically saves checkpoint to latest.pt and exits cleanly.
    The sbatch script's trap will forward SIGTERM here, wait, then exit 0.
    """
    print(f"\n[SIGTERM] preemption signal received - saving checkpoint ...", flush=True)
    st = _SAVE_STATE
    if st.get("model") is not None:
        _save_checkpoint(
            ckpt_dir  = st["ckpt_dir"],
            model     = st["model"],
            optimizer = st["optimizer"],
            scheduler = st["scheduler"],
            epoch     = st["epoch"],
            best_f1   = st["best_f1"],
            tag       = "latest",
        )
    print("[SIGTERM] checkpoint saved - exiting", flush=True)
    sys.exit(0)

signal.signal(signal.SIGTERM, _sigterm_handler)


# ──────────────────────────────────────────────────────────────────────────────
# 2.  Checkpoint helpers
# ──────────────────────────────────────────────────────────────────────────────

def _save_checkpoint(ckpt_dir, model, optimizer, scheduler, epoch, best_f1, tag):
    """
    Atomic write: write to a tmp file then os.replace — safe against SIGTERM
    mid-write leaving a corrupt file.
    """
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch":     epoch,
        "best_f1":   best_f1,
        "model":     model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
    }
    final_path = ckpt_dir / f"{tag}.pt"
    with tempfile.NamedTemporaryFile(dir=ckpt_dir, delete=False, suffix=".tmp") as tf:
        temp_path = Path(tf.name)
    try:
        torch.save(payload, temp_path)
        os.replace(temp_path, final_path)
    finally:
        temp_path.unlink(missing_ok=True)
    print(f"[ckpt] saved -> {final_path}", flush=True)
    return final_path


def _load_checkpoint(resume_path, model, optimizer, scheduler):
    print(f"[ckpt] resuming from {resume_path}", flush=True)
    ckpt = torch.load(resume_path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    return ckpt["epoch"], ckpt["best_f1"]


# ──────────────────────────────────────────────────────────────────────────────
# 3.  Kaggle download
# ──────────────────────────────────────────────────────────────────────────────

DATASET_SLUG = "arpitatomar04/everyday-object-catalog"

def download_dataset(username, key, data_dir):
    if not username or not key:
        # On cluster the data may already be staged — check first
        if any(data_dir.rglob("*.jpg")):
            print("[kaggle] dataset already present - skipping download")
            return
        sys.exit(
            "ERROR: Kaggle credentials required.\n"
            "  Set KAGGLE_USERNAME + KAGGLE_KEY env vars, or pass --username / --key\n"
        )

    try:
        import kaggle  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Kaggle is required only when downloading the Cup dataset. "
            "Install the declared training dependencies with "
            "'python -m pip install -r requirements-training.txt'.") from exc

    # Write credentials
    kaggle_dir = Path.home() / ".kaggle"
    kaggle_dir.mkdir(exist_ok=True)
    cred = kaggle_dir / "kaggle.json"
    cred.write_text(json.dumps({"username": username, "key": key}))
    cred.chmod(0o600)

    data_dir.mkdir(parents=True, exist_ok=True)

    if any(data_dir.rglob("*.jpg")):
        print("[kaggle] dataset already present - skipping download")
        return

    print(f"[kaggle] downloading {DATASET_SLUG} ...")
    subprocess.run(
        ["kaggle", "datasets", "download", "-d", DATASET_SLUG, "-p", str(data_dir)],
        check=True,
    )
    zips = list(data_dir.glob("*.zip"))
    if not zips:
        raise FileNotFoundError("No .zip found after kaggle download")
    print(f"[kaggle] extracting {zips[0].name} ...")
    with zipfile.ZipFile(zips[0]) as zf:
        zf.extractall(data_dir)
    print("[kaggle] done")


# ──────────────────────────────────────────────────────────────────────────────
# 4.  Dataset
# ──────────────────────────────────────────────────────────────────────────────

def find_images(data_dir):
    EXTS = {".jpg", ".jpeg", ".png"}
    samples = []
    for p in sorted(data_dir.rglob("*")):
        if p.suffix.lower() in EXTS:
            label = 1 if "cup" in p.stem.lower() else 0
            samples.append((p, label))
    return samples


class CupDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples   = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("L")   # grayscale — 1-ch SVG entry conv
        if self.transform:
            img = self.transform(img)
        return img, label


def make_loaders(data_dir, batch_size, seed):
    all_samples = find_images(data_dir)
    if not all_samples:
        raise RuntimeError(f"No images found under {data_dir}")

    labels = [lbl for _, lbl in all_samples]
    cups   = sum(labels)
    total  = len(labels)
    print(f"[data] total={total}  cup={cups}  not-cup={total - cups}  "
          f"ratio=1:{(total - cups) / max(cups, 1):.1f}")

    paths_a, labels_a = [s[0] for s in all_samples], [s[1] for s in all_samples]
    tr_paths, va_paths, tr_labels, va_labels = train_test_split(
        paths_a, labels_a, test_size=0.2, random_state=seed, stratify=labels_a,
    )
    print(f"[data] train={len(tr_labels)}  val={len(va_labels)}")

    train_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.RandomPerspective(distortion_scale=0.4, p=0.5),
        transforms.RandomResizedCrop(96, scale=(0.75, 1.0)),
        transforms.ColorJitter(brightness=0.3, contrast=0.3),
        transforms.ToTensor(),
    ])
    val_tf = transforms.Compose([
        transforms.ToTensor(),
    ])

    train_ds = CupDataset(list(zip(tr_paths, tr_labels)), transform=train_tf)
    val_ds   = CupDataset(list(zip(va_paths, va_labels)), transform=val_tf)

    tr_counts = np.bincount(tr_labels)
    # water_bottle is the hardest negative (cylindrical, similar shape to cup)
    # → double its sampling weight so the model sees it more often
    sample_weights = [
        (2.0 / tr_counts[lbl]) if "water_bottle" in str(tr_paths[i]).lower()
        else (1.0 / tr_counts[lbl])
        for i, lbl in enumerate(tr_labels)
    ]
    n_wb = sum(1 for p in tr_paths if "water_bottle" in str(p).lower())
    print(f"[data] hard negatives (water_bottle) in train: {n_wb} -> weight x2")
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

    # num_workers=0 on Windows (notebook), 4 on Linux (cluster)
    nw = 0 if os.name == "nt" else 4
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler,
                              num_workers=nw, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=nw, pin_memory=True)
    return train_loader, val_loader, tr_counts


# ──────────────────────────────────────────────────────────────────────────────
# 5.  Model
# ──────────────────────────────────────────────────────────────────────────────

def channel_shuffle(x, groups):
    B, C, H, W = x.size()
    cpg = C // groups
    x = x.view(B, groups, cpg, H, W)
    x = x.transpose(1, 2).contiguous()
    return x.view(B, -1, H, W)


class SVG_DepthwiseSeparableBlock_Residual(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=5, stride=1):
        super().__init__()
        padding        = kernel_size // 2
        self.groups_in = in_channels // 3
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride,
                                   padding, groups=in_channels, bias=False)
        self.bn1  = nn.BatchNorm2d(in_channels)
        self.act1 = nn.ReLU(inplace=True)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1,
                                   groups=self.groups_in, bias=False)
        self.bn2  = nn.BatchNorm2d(out_channels)
        self.act2 = nn.ReLU(inplace=True)
        self.use_res_connect = (stride == 1 and in_channels == out_channels)

    def forward(self, x):
        residual = x
        out = self.act1(self.bn1(self.depthwise(x)))
        out = self.act2(self.bn2(self.pointwise(out)))
        if self.use_res_connect:
            out = 0.5 * out + 0.5 * residual
        return channel_shuffle(out, groups=out.size(1) // 3)


class SVG_DeepMicroStudent_Expanded(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.entry = nn.Sequential(
            nn.Conv2d(1, 24, 3, 1, 1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
        )
        self.features = nn.Sequential(
            SVG_DepthwiseSeparableBlock_Residual(24,  48),
            nn.MaxPool2d(2, 2),
            SVG_DepthwiseSeparableBlock_Residual(48,  48),
            SVG_DepthwiseSeparableBlock_Residual(48,  96),
            nn.MaxPool2d(2, 2),
            SVG_DepthwiseSeparableBlock_Residual(96,  96),
            SVG_DepthwiseSeparableBlock_Residual(96,  192),
            nn.MaxPool2d(2, 2),
            SVG_DepthwiseSeparableBlock_Residual(192, 384),
        )
        self.pool       = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(384, num_classes)

    def forward(self, x):
        x = self.entry(x)
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(torch.flatten(x, 1))


# ──────────────────────────────────────────────────────────────────────────────
# 6.  Train / eval helpers
# ──────────────────────────────────────────────────────────────────────────────

def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = correct = total = 0
    for imgs, lbls in loader:
        imgs, lbls = imgs.to(device), lbls.to(device)
        optimizer.zero_grad()
        out  = model(imgs)
        loss = criterion(out, lbls)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * imgs.size(0)
        correct    += (out.argmax(1) == lbls).sum().item()
        total      += lbls.size(0)
    return total_loss / total, 100.0 * correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = correct = total = 0
    tp = fp = fn = 0
    for imgs, lbls in loader:
        imgs, lbls = imgs.to(device), lbls.to(device)
        out  = model(imgs)
        pred = out.argmax(1)
        total_loss += criterion(out, lbls).item() * imgs.size(0)
        correct    += (pred == lbls).sum().item()
        total      += lbls.size(0)
        tp += ((pred == 1) & (lbls == 1)).sum().item()
        fp += ((pred == 1) & (lbls == 0)).sum().item()
        fn += ((pred == 0) & (lbls == 1)).sum().item()
    prec = tp / (tp + fp + 1e-8)
    rec  = tp / (tp + fn + 1e-8)
    f1   = 2 * prec * rec / (prec + rec + 1e-8)
    return total_loss / total, 100.0 * correct / total, prec, rec, f1


# ──────────────────────────────────────────────────────────────────────────────
# 7.  Main training loop
# ──────────────────────────────────────────────────────────────────────────────

def train(train_loader, val_loader, class_counts, args, device):
    model = SVG_DeepMicroStudent_Expanded(num_classes=2).to(device)
    print(f"[model] parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Sampler balances batches; moderate cup weight (2x) reduces missed cups
    # without causing the Recall=1.0 collapse that 9x caused previously
    w = torch.tensor([1.0, 2.0]).to(device)
    print(f"[train] CE weights - not_cup: 1.0   cup: 2.0")
    criterion = nn.CrossEntropyLoss(weight=w)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    start_epoch = 1
    best_f1     = 0.0
    best_state  = None

    # ── Resume from checkpoint if requested ───────────────────────────────────
    if args.resume and args.resume.exists():
        start_epoch, best_f1 = _load_checkpoint(args.resume, model, optimizer, scheduler)
        start_epoch += 1   # continue from next epoch
        best_state = copy.deepcopy(model.state_dict())
        print(f"[resume] continuing from epoch {start_epoch}  best_f1={best_f1:.4f}")
    else:
        print(f"[train] fresh start - {args.epochs} epochs")

    # ── Register state for SIGTERM handler ────────────────────────────────────
    _SAVE_STATE.update({
        "model": model, "optimizer": optimizer, "scheduler": scheduler,
        "epoch": start_epoch - 1, "best_f1": best_f1, "ckpt_dir": args.ckpt_dir,
    })

    for epoch in range(start_epoch, args.epochs + 1):
        _SAVE_STATE["epoch"] = epoch   # keep handler up to date

        tr_loss, tr_acc            = train_epoch(model, train_loader, criterion, optimizer, device)
        va_loss, va_acc, P, R, F1  = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        print(
            f"Epoch {epoch:3d}/{args.epochs}  "
            f"train_loss={tr_loss:.4f} acc={tr_acc:.1f}%  |  "
            f"val_loss={va_loss:.4f} acc={va_acc:.1f}%  "
            f"P={P:.3f} R={R:.3f} F1={F1:.3f}",
            flush=True,
        )

        # Best checkpoint (by F1)
        if F1 > best_f1:
            best_f1              = F1
            best_state           = copy.deepcopy(model.state_dict())
            _SAVE_STATE["best_f1"] = best_f1
            _save_checkpoint(args.ckpt_dir, model, optimizer, scheduler,
                             epoch, best_f1, tag="best")
            print(f"  new best F1={best_f1:.4f}", flush=True)

        # Periodic save every 10 epochs + always update latest.pt
        if epoch % 10 == 0:
            _save_checkpoint(args.ckpt_dir, model, optimizer, scheduler,
                             epoch, best_f1, tag=f"epoch{epoch:03d}")
        _save_checkpoint(args.ckpt_dir, model, optimizer, scheduler,
                         epoch, best_f1, tag="latest")

    # Save final FP32 weights only (for SVGCNNGenerator)
    model.load_state_dict(best_state)
    fp32_path = args.ckpt_dir / "cup_detector_fp32.pth"
    torch.save(model.state_dict(), fp32_path)
    print(f"\n[train] done - best F1={best_f1:.4f} -> {fp32_path}")
    return model


# ──────────────────────────────────────────────────────────────────────────────
# 8.  PTQ (INT8, fbgemm)
# ──────────────────────────────────────────────────────────────────────────────

def quantize(fp32_model, train_loader, val_loader, ckpt_dir):
    print("\n[ptq] fbgemm INT8 quantization ...")
    cpu_model = copy.deepcopy(fp32_model).cpu().eval()
    qcfg      = get_default_qconfig_mapping("fbgemm")
    prepared  = prepare_fx(cpu_model, qcfg, (torch.randn(1, 1, 96, 96),))

    print("[ptq] calibrating ...")
    with torch.no_grad():
        for i, (imgs, _) in enumerate(train_loader):
            prepared(imgs.cpu())
            if i >= 9:
                break

    int8_model = convert_fx(prepared)

    correct = total = tp = fp = fn = 0
    with torch.no_grad():
        for imgs, lbls in val_loader:
            out  = int8_model(imgs.cpu())
            pred = out.argmax(1)
            correct += (pred == lbls).sum().item()
            total   += lbls.size(0)
            tp += ((pred == 1) & (lbls == 1)).sum().item()
            fp += ((pred == 1) & (lbls == 0)).sum().item()
            fn += ((pred == 0) & (lbls == 1)).sum().item()

    prec = tp / (tp + fp + 1e-8)
    rec  = tp / (tp + fn + 1e-8)
    f1   = 2 * prec * rec / (prec + rec + 1e-8)
    print(f"[ptq] INT8 - acc={100.0*correct/total:.2f}%  P={prec:.3f}  R={rec:.3f}  F1={f1:.3f}")

    int8_path = ckpt_dir / "cup_detector_int8.pth"
    torch.save(int8_model.state_dict(), int8_path)
    print(f"[ptq] saved -> {int8_path}")
    return int8_model


# ──────────────────────────────────────────────────────────────────────────────
# 9.  Entry point
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    args = parse_args()
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[config] device={device}  epochs={args.epochs}  "
          f"batch={args.batch}  lr={args.lr}  img=96x96")
    print(f"[config] data-dir={args.data_dir}")
    print(f"[config] ckpt-dir={args.ckpt_dir}")

    download_dataset(args.username, args.key, args.data_dir)
    train_loader, val_loader, class_counts = make_loaders(args.data_dir, args.batch, args.seed)
    fp32_model = train(train_loader, val_loader, class_counts, args, device)
    quantize(fp32_model, train_loader, val_loader, args.ckpt_dir)

    print("\n[done]")
    print(f"  {args.ckpt_dir}/cup_detector_fp32.pth  <- SVGCNNGenerator input")
    print(f"  {args.ckpt_dir}/cup_detector_int8.pth  <- PTQ INT8 for SVG pipeline")
