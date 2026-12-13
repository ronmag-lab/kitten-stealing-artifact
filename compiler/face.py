"""Compute-only Face model/protocol loading and SVG verification-head compilation."""
import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import chains
FACE=Path(__file__).resolve().parents[1]/"models/face"

def clip01(v):
    return np.minimum(1.0, np.maximum(0.0, v))



def load_fixed_fpr_protocol(path):
    """Load a fixed-FPR protocol from either its Colab ZIP or extracted JSON."""
    path = Path(path).resolve()
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            candidates = [name for name in archive.namelist()
                          if name.endswith("_protocol.json")]
            if len(candidates) != 1:
                raise SystemExit(
                    f"expected exactly one *_protocol.json in {path}, got {candidates}")
            protocol = json.loads(archive.read(candidates[0]).decode("utf-8"))
    else:
        protocol = json.loads(path.read_text(encoding="utf-8"))
    if protocol.get("acceptance_comparator") != ">=":
        raise SystemExit("fixed-FPR protocol must use the >= acceptance comparator")
    if not protocol.get("heads"):
        raise SystemExit("fixed-FPR protocol contains no per-identity heads")
    return protocol



def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()



def build_face_context(calibration_count=200, protocol_path=None, fp32_checkpoint=None, qat_checkpoint=None):
    """Self-contained face backbone/calibration/weights (replaces the retired
    orchestrated_face.prepare_face_context). Compute-only: no server, no browser.
    Mirrors chains._load_face + the kernel calibration."""
    import torchvision.transforms as T
    from PIL import Image

    protocol_path = Path(protocol_path).resolve() if protocol_path else None
    fp32_checkpoint = Path(fp32_checkpoint).resolve() if fp32_checkpoint else None
    qat_checkpoint = Path(qat_checkpoint).resolve() if qat_checkpoint else None

    cwd = Path.cwd()
    sys.path.insert(0, str(FACE))
    os.chdir(FACE)
    try:
        K = chains._load("face_model_kit", "./face_model_kit.py")
        fgen = chains._load("face_svg_generator", Path(__file__).resolve().parent / "backends/face_svg.py")
        int8_enc = K.load_int8(checkpoint=qat_checkpoint)
        fp32_enc = K.load_fp32(checkpoint=fp32_checkpoint)
        _residual, raw_scales = K.block_scales(int8_enc)
        input_scale = float(raw_scales["blk_8"])
        tf = T.Compose([
            T.Resize((K.IMG_H, K.IMG_W), interpolation=T.InterpolationMode.NEAREST),
            T.ToTensor()])
        protocol = load_fixed_fpr_protocol(protocol_path) if protocol_path else None
        if protocol is None:
            names = sorted(os.listdir(K.DEMO_FACES_DIR))[:calibration_count]
            if len(names) != calibration_count:
                raise SystemExit("not enough local face images for the frozen calibration set")
            calibration = tuple(
                fgen.capture_pooled_activation(
                    int8_enc, tf(Image.open(Path(K.DEMO_FACES_DIR) / n).convert("RGB")).unsqueeze(0))
                for n in names)
            identities = json.loads(Path(K.JSON_PATH).read_text(encoding="utf-8"))["identities"]
            centroids = {
                str(it["identity_id"]): np.asarray(it["fp32"]["centroid"], dtype=np.float64)
                for it in identities
            }
            protocol_heads = {}
        else:
            expected_hashes = protocol.get("checkpoint_sha256", {})
            actual_hashes = {
                "fp32": sha256_file(fp32_checkpoint or K.FP32_CKPT),
                "int8_qat": sha256_file(qat_checkpoint or K.QAT_CKPT),
            }
            for name, expected in expected_hashes.items():
                if name in actual_hashes and actual_hashes[name] != expected:
                    raise SystemExit(
                        f"{name} checkpoint does not match fixed-FPR protocol: "
                        f"expected {expected}, got {actual_hashes[name]}")
            calibration = None
            protocol_heads = protocol["heads"]
            centroids = {
                str(identity): np.asarray(head["fp32_centroid"], dtype=np.float64)
                for identity, head in protocol_heads.items()
            }
    finally:
        os.chdir(cwd)
    return SimpleNamespace(
        generator=fgen, int8_encoder=int8_enc,
        embedding_weight=fp32_enc.embedding.weight.detach().numpy(),
        embedding_bias=fp32_enc.embedding.bias.detach().numpy(),
        input_scale=input_scale, identity_centroids=centroids,
        calibration_activations=calibration, K=K,
        protocol=protocol, protocol_heads=protocol_heads)



def build_scored_gen(ctx, identity):
    """Fresh backbone gen + EmbeddingLogitsHead for one identity (mirrors _load_face)."""
    cwd = Path.cwd()
    sys.path.insert(0, str(FACE))
    os.chdir(FACE)
    try:
        K = ctx.K
        fgen = ctx.generator
        residual_scales, _raw = K.block_scales(ctx.int8_encoder)
        centroid = ctx.identity_centroids[identity]
        if identity in ctx.protocol_heads:
            record = ctx.protocol_heads[identity]
            norm = float(record["norm"])
            w_eff = ctx.embedding_weight.T @ centroid
            b_eff = float(ctx.embedding_bias @ centroid)
            scale = ctx.input_scale * 255.0 / norm
            kp = (np.maximum(w_eff, 0.0) * scale).reshape(-1, 3)
            kn = (np.maximum(-w_eff, 0.0) * scale).reshape(-1, 3)
            bias = b_eff / norm
        else:
            kp, kn, bias, _norm = fgen.compute_embedding_score_kernel(
                ctx.embedding_weight, ctx.embedding_bias, centroid, ctx.input_scale,
                calibration_activations=ctx.calibration_activations)
        gen = fgen.GenericSVGCNNGenerator(
            ctx.int8_encoder, K.dummy_input(), block_scales=residual_scales,
            split_after_depthwise_blocks={"blk_8"})
        head = fgen.EmbeddingLogitsHead(kp, kn, bias)
        gen.generate(head)
        resize_xml = fgen.build_resize_filter_xml(178, 218, gen.input_w, gen.input_h)
    finally:
        os.chdir(cwd)
    return gen, head, kp.reshape(-1), kn.reshape(-1), float(bias), resize_xml, K



def torch_score(ctx, K, probe_path, kpv, knv, bias):
    import torchvision.transforms as T
    from PIL import Image
    tf = T.Compose([T.Resize((K.IMG_H, K.IMG_W), interpolation=T.InterpolationMode.NEAREST),
                    T.ToTensor()])
    a = ctx.generator.capture_pooled_activation(
        ctx.int8_encoder, tf(Image.open(probe_path).convert("RGB")).unsqueeze(0))
    v = np.asarray(a, dtype=np.float64).reshape(-1) * 255.0  # code units
    pos = float(clip01(kpv @ (v / 255.0)))
    neg = float(clip01(knv @ (v / 255.0)))
    return pos - neg + bias, pos, neg

