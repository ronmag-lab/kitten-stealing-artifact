import argparse
import torch
from pathlib import Path
from torch.ao.quantization.quantize_fx import prepare_fx, convert_fx
from torch.ao.quantization.qconfig_mapping import get_default_qconfig_mapping

# Share the training model and dataset split.
from train_cup_detector import SVG_DeepMicroStudent_Expanded, make_loaders

def run_ptq(data_dir: Path, ckpt_dir: Path, batch_size: int = 32, seed: int = 42):
    device = torch.device("cpu")
    
    print("[load] Loading cluster FP32 model...")
    fp32_model = SVG_DeepMicroStudent_Expanded(num_classes=2)
    fp32_model.load_state_dict(torch.load(ckpt_dir / "cup_detector_fp32.pth", map_location=device, weights_only=True))
    fp32_model.eval()

    print("[data] Preparing DataLoaders...")
    # Calibrate on the training split.
    train_loader, val_loader, _ = make_loaders(data_dir, batch_size=batch_size, seed=seed)

    print("\n[ptq] fbgemm INT8 quantization (Corrected Calibration) ...")
    qcfg = get_default_qconfig_mapping("fbgemm")
    
    # Prepare the model for post-training quantization.
    prepared = prepare_fx(fp32_model, qcfg, (torch.randn(1, 1, 96, 96),))

    print("[ptq] calibrating on TRAIN set (No Leakage) ...")
    with torch.no_grad():
        for i, (imgs, _) in enumerate(train_loader):
            prepared(imgs)
            if i >= 9:  # Calibrate on up to ten batches.
                break

    int8_model = convert_fx(prepared)

    print("[ptq] evaluating on VAL set ...")
    correct = total = tp = fp = fn = 0
    with torch.no_grad():
        for imgs, lbls in val_loader:
            out = int8_model(imgs)
            pred = out.argmax(1)
            correct += (pred == lbls).sum().item()
            total += lbls.size(0)
            tp += ((pred == 1) & (lbls == 1)).sum().item()
            fp += ((pred == 1) & (lbls == 0)).sum().item()
            fn += ((pred == 0) & (lbls == 1)).sum().item()

    prec = tp / (tp + fp + 1e-8)
    rec  = tp / (tp + fn + 1e-8)
    f1   = 2 * prec * rec / (prec + rec + 1e-8)
    
    print(f"[ptq] INT8 — acc={100.0*correct/total:.2f}%  P={prec:.3f}  R={rec:.3f}  F1={f1:.3f}")

    int8_path = ckpt_dir / "cup_detector_int8.pth"
    torch.save(int8_model.state_dict(), int8_path)
    print(f"[ptq] saved → {int8_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rebuild the Cup INT8 checkpoint from FP32")
    parser.add_argument("--data-dir", type=Path,
                        default=Path(__file__).resolve().parent / "data/everyday-object-catalog")
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    run_ptq(args.data_dir, args.ckpt_dir, args.batch, args.seed)
