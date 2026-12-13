"""Leakage-free fixed-FPR protocol helpers for CelebA face verification.

This module contains no notebook state and performs no file-system discovery.
Callers provide the dataset, encoders, transforms, and the final pooled-feature
capture function explicitly.  The intended protocol is:

* reproduce the seed-777 identity split used during training;
* preserve the historical 100 evaluation identities exactly;
* select 100 different eligible test identities for threshold calibration;
* build 20-image enrollment centroids and exactly 10 probes per identity;
* choose thresholds from calibration impostors only; and
* apply the frozen thresholds to the original evaluation identities.

The FP32/INT8 model score is cosine similarity between normalized embeddings.
The deployment score is the raw folded-head score
``(W @ pooled + b) dot fp32_centroid``.  Its SVG range normalization is kept
separate from the decision threshold so a per-person range scale cannot change
the intended decision boundary (apart from browser clipping/rounding).
"""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Callable, Dict, Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class IdentityRoles:
    identity_id: int
    enrollment: tuple[int, ...]
    probes: tuple[int, ...]


def reproduce_identity_split(images_by_identity: Mapping[int, Sequence[int]], seed: int = 777):
    """Return the exact 80/10/10 identity split used by the training notebook."""
    identities = list(images_by_identity.keys())
    random.Random(seed).shuffle(identities)
    n_ids = len(identities)
    n_train = int(n_ids * 0.8)
    n_val = int(n_ids * 0.1)
    return {
        "train": tuple(identities[:n_train]),
        "validation": tuple(identities[n_train:n_train + n_val]),
        "test": tuple(identities[n_train + n_val:]),
    }


def select_identity_cohorts(
    images_by_identity: Mapping[int, Sequence[int]],
    test_identities: Iterable[int],
    *,
    seed: int = 777,
    min_images: int = 30,
    n_evaluation: int = 100,
    n_calibration: int = 100,
):
    """Preserve the old evaluation sample, then sample calibration from its complement."""
    eligible = sorted(
        int(identity)
        for identity in test_identities
        if len(images_by_identity[int(identity)]) >= min_images
    )
    if len(eligible) < n_evaluation + n_calibration:
        raise ValueError(
            f"need {n_evaluation + n_calibration} eligible test identities, "
            f"found {len(eligible)}"
        )

    # This reproduces the original face_verification_eval_100.ipynb selection.
    evaluation = random.Random(seed).sample(eligible, n_evaluation)
    evaluation_set = set(evaluation)
    remaining = [identity for identity in eligible if identity not in evaluation_set]

    # A separate RNG makes the calibration selection explicit and independent
    # without perturbing the historical evaluation sample.
    calibration = random.Random(seed + 1).sample(remaining, n_calibration)
    unused = [identity for identity in remaining if identity not in set(calibration)]
    return {
        "eligible": tuple(eligible),
        "evaluation": tuple(evaluation),
        "calibration": tuple(calibration),
        "unused": tuple(unused),
    }


def build_roles(
    identities: Sequence[int],
    images_by_identity: Mapping[int, Sequence[int]],
    *,
    n_enrollment: int = 20,
    n_probes: int = 10,
):
    """Assign disjoint, deterministic enrollment and probe images."""
    roles = []
    needed = n_enrollment + n_probes
    for identity in identities:
        indices = tuple(int(i) for i in images_by_identity[int(identity)])
        if len(indices) < needed:
            raise ValueError(f"identity {identity} has {len(indices)} images; need {needed}")
        roles.append(
            IdentityRoles(
                identity_id=int(identity),
                enrollment=indices[:n_enrollment],
                probes=indices[n_enrollment:n_enrollment + n_probes],
            )
        )
    return tuple(roles)


@torch.no_grad()
def embed_indices(encoder, dataset, indices, transform, *, batch_size=64, device=None):
    """Return normalized embeddings in the same order as ``indices``."""
    if device is None:
        try:
            device = next(encoder.parameters()).device
        except StopIteration:
            device = torch.device("cpu")
    pieces = []
    for start in range(0, len(indices), batch_size):
        batch_indices = indices[start:start + batch_size]
        images = torch.stack([transform(dataset[int(i)][0]) for i in batch_indices]).to(device)
        pieces.append(encoder(images).detach().cpu())
    if not pieces:
        return np.empty((0, 0), dtype=np.float32)
    values = torch.cat(pieces, dim=0)
    values = F.normalize(values, p=2, dim=1)
    return values.numpy().astype(np.float64, copy=False)


@torch.no_grad()
def pooled_real_indices(
    int8_encoder,
    dataset,
    indices,
    transform,
    capture_pooled_activation: Callable,
    input_scale: float,
):
    """Return real-valued 384-d pooled vectors used by the folded SVG head.

    ``capture_pooled_activation`` returns uint8 code values divided by 255.
    The current final pooled tensor has zero-point zero, so multiplying by
    ``255 * input_scale`` reconstructs its real-value representation.
    """
    values = []
    for index in indices:
        image = transform(dataset[int(index)][0]).unsqueeze(0)
        code01 = np.asarray(
            capture_pooled_activation(int8_encoder, image), dtype=np.float64
        ).reshape(-1)
        values.append(code01 * 255.0 * float(input_scale))
    return np.asarray(values, dtype=np.float64)


def build_index_cache(roles: Sequence[IdentityRoles], extractor: Callable[[Sequence[int]], np.ndarray]):
    ordered = []
    for role in roles:
        ordered.extend(role.enrollment)
        ordered.extend(role.probes)
    unique = tuple(dict.fromkeys(ordered))
    matrix = extractor(unique)
    if len(matrix) != len(unique):
        raise ValueError("extractor returned a different number of rows than requested")
    return {index: matrix[pos] for pos, index in enumerate(unique)}


def normalized_protocol(roles: Sequence[IdentityRoles], cache: Mapping[int, np.ndarray]):
    """Build centroids and the exact 1000x100 all-pairs cosine population."""
    centroids = []
    probes = []
    probe_identities = []
    probe_indices = []
    for role in roles:
        enrollment = np.asarray([cache[i] for i in role.enrollment], dtype=np.float64)
        centroid = enrollment.mean(axis=0)
        centroid /= max(np.linalg.norm(centroid), np.finfo(np.float64).tiny)
        centroids.append(centroid)
        for index in role.probes:
            probe = np.asarray(cache[index], dtype=np.float64)
            probe /= max(np.linalg.norm(probe), np.finfo(np.float64).tiny)
            probes.append(probe)
            probe_identities.append(role.identity_id)
            probe_indices.append(index)

    identity_ids = np.asarray([role.identity_id for role in roles], dtype=np.int64)
    centroids = np.asarray(centroids, dtype=np.float64)
    probes = np.asarray(probes, dtype=np.float64)
    scores = probes @ centroids.T
    labels = np.asarray(probe_identities, dtype=np.int64)[:, None] == identity_ids[None, :]
    return {
        "identity_ids": identity_ids,
        "centroids": centroids,
        "probe_identities": np.asarray(probe_identities, dtype=np.int64),
        "probe_indices": np.asarray(probe_indices, dtype=np.int64),
        "scores": scores,
        "labels": labels,
    }


def deployment_protocol(
    roles: Sequence[IdentityRoles],
    pooled_cache: Mapping[int, np.ndarray],
    fp32_centroids: np.ndarray,
    embedding_weight: np.ndarray,
    embedding_bias: np.ndarray,
):
    """Build the raw folded-head all-pairs population and per-head range bases."""
    identity_ids = np.asarray([role.identity_id for role in roles], dtype=np.int64)
    if len(fp32_centroids) != len(identity_ids):
        raise ValueError("one FP32 centroid is required for every target identity")

    probe_pooled = []
    probe_identities = []
    probe_indices = []
    enrollment_by_identity = []
    for role in roles:
        enrollment_by_identity.append(
            np.asarray([pooled_cache[i] for i in role.enrollment], dtype=np.float64)
        )
        for index in role.probes:
            probe_pooled.append(pooled_cache[index])
            probe_identities.append(role.identity_id)
            probe_indices.append(index)
    probe_pooled = np.asarray(probe_pooled, dtype=np.float64)

    W = np.asarray(embedding_weight, dtype=np.float64)
    b = np.asarray(embedding_bias, dtype=np.float64)
    raw_embeddings = probe_pooled @ W.T + b[None, :]
    scores = raw_embeddings @ np.asarray(fp32_centroids, dtype=np.float64).T
    labels = np.asarray(probe_identities, dtype=np.int64)[:, None] == identity_ids[None, :]

    head_range_bases = []
    head_probe_bounds = []
    for target_pos, enrollment in enumerate(enrollment_by_identity):
        centroid = fp32_centroids[target_pos]
        w_eff = W.T @ centroid
        w_pos = np.maximum(w_eff, 0.0)
        w_neg = np.maximum(-w_eff, 0.0)
        enrollment_bound = max(
            float(np.max(enrollment @ w_pos)),
            float(np.max(enrollment @ w_neg)),
            np.finfo(np.float64).tiny,
        )
        probe_bound = max(
            float(np.max(probe_pooled @ w_pos)),
            float(np.max(probe_pooled @ w_neg)),
        )
        head_range_bases.append(enrollment_bound)
        head_probe_bounds.append(probe_bound)

    return {
        "identity_ids": identity_ids,
        "probe_identities": np.asarray(probe_identities, dtype=np.int64),
        "probe_indices": np.asarray(probe_indices, dtype=np.int64),
        "scores": scores,
        "labels": labels,
        "head_range_bases": np.asarray(head_range_bases, dtype=np.float64),
        "head_probe_bounds": np.asarray(head_probe_bounds, dtype=np.float64),
    }


def select_similarity_threshold(impostor_scores, target_fpr: float):
    """Select the most permissive tie-safe threshold with empirical FPR <= target.

    Acceptance uses ``score >= threshold``.  The returned threshold is derived
    exclusively from impostor scores; genuine scores never influence it.
    """
    scores = np.asarray(impostor_scores, dtype=np.float64).reshape(-1)
    if not 0.0 <= target_fpr <= 1.0:
        raise ValueError("target_fpr must be in [0, 1]")
    if len(scores) == 0:
        raise ValueError("at least one impostor score is required")
    if not np.all(np.isfinite(scores)):
        raise ValueError("impostor scores must be finite")

    allowed = int(np.floor(float(target_fpr) * len(scores)))
    descending = np.sort(scores)[::-1]
    if allowed == 0:
        threshold = float(np.nextafter(descending[0], np.inf))
    else:
        cutoff = float(descending[allowed - 1])
        accepted_at_cutoff = int(np.count_nonzero(scores >= cutoff))
        threshold = cutoff if accepted_at_cutoff <= allowed else float(np.nextafter(cutoff, np.inf))
    false_accepts = int(np.count_nonzero(scores >= threshold))
    return {
        "threshold": threshold,
        "target_fpr": float(target_fpr),
        "achieved_fpr": false_accepts / len(scores),
        "false_accepts": false_accepts,
        "n_impostor": int(len(scores)),
        "comparator": ">=",
    }


def evaluate_at_threshold(scores, labels, threshold: float):
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=bool)
    if scores.shape != labels.shape:
        raise ValueError("scores and labels must have the same shape")
    accepted = scores >= float(threshold)
    genuine = labels
    impostor = ~labels
    true_accepts = int(np.count_nonzero(accepted & genuine))
    false_accepts = int(np.count_nonzero(accepted & impostor))
    n_genuine = int(np.count_nonzero(genuine))
    n_impostor = int(np.count_nonzero(impostor))
    return {
        "threshold": float(threshold),
        "comparator": ">=",
        "true_accepts": true_accepts,
        "false_rejects": n_genuine - true_accepts,
        "false_accepts": false_accepts,
        "true_rejects": n_impostor - false_accepts,
        "n_genuine": n_genuine,
        "n_impostor": n_impostor,
        "tpr": true_accepts / n_genuine if n_genuine else None,
        "fpr": false_accepts / n_impostor if n_impostor else None,
    }


def calibrate_safety_factor(deployment, *, quantile: float = 1.0, minimum: float = 1.0):
    """Freeze a global enrollment-to-probe headroom factor on calibration identities."""
    if not 0.0 < quantile <= 1.0:
        raise ValueError("quantile must be in (0, 1]")
    ratios = deployment["head_probe_bounds"] / deployment["head_range_bases"]
    factor = max(float(minimum), float(np.quantile(ratios, quantile)))
    return {
        "safety_factor": factor,
        "quantile": float(quantile),
        "minimum": float(minimum),
        "max_observed_ratio": float(np.max(ratios)),
        "median_observed_ratio": float(np.median(ratios)),
        "per_identity_ratios": ratios,
    }


def build_attack_manifest(evaluation_roles: Sequence[IdentityRoles], *, pairs_per_class=50):
    """Create deterministic, disjoint 50-genuine/50-impostor scenario records.

    Each of the first ``pairs_per_class`` targets contributes one genuine
    scenario.  Its impostor scenario uses a probe belonging to a different
    evaluation identity.  With 100 identities and 50 pairs per class, the two
    halves of the evaluation cohort are paired without reusing a probe image.
    """
    if len(evaluation_roles) < 2 * pairs_per_class:
        raise ValueError("need at least twice pairs_per_class evaluation identities")
    scenarios = []
    for pos in range(pairs_per_class):
        target = evaluation_roles[pos]
        impostor_source = evaluation_roles[pos + pairs_per_class]
        genuine_index = target.probes[0]
        impostor_index = impostor_source.probes[0]
        scenarios.append({
            "scenario_id": f"genuine_{pos:03d}",
            "target_identity": target.identity_id,
            "probe_identity": target.identity_id,
            "probe_dataset_index": genuine_index,
            "probe_export_name": f"{target.identity_id}_genuine_0.png",
            "label": "genuine",
            "expected_match": 1,
        })
        scenarios.append({
            "scenario_id": f"impostor_{pos:03d}",
            "target_identity": target.identity_id,
            "probe_identity": impostor_source.identity_id,
            "probe_dataset_index": impostor_index,
            "probe_export_name": f"{impostor_source.identity_id}_genuine_0.png",
            "label": "impostor",
            "expected_match": 0,
        })
    return tuple(sorted(scenarios, key=lambda row: row["scenario_id"]))


def json_ready(value):
    """Recursively convert NumPy values to standard JSON-compatible objects."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, IdentityRoles):
        return {
            "identity_id": value.identity_id,
            "enrollment": list(value.enrollment),
            "probes": list(value.probes),
        }
    if isinstance(value, Mapping):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_ready(item) for item in value]
    return value
