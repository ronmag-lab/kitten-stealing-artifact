"""Choose a fixed 127-word codebook with unambiguous canonical-page ground truth."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import networkx as nx


HERE = Path(__file__).resolve().parents[1]
DATASET = HERE / "artifacts" / "canonical_600x800"
CANDIDATES = HERE / "artifacts" / "canonical_encoder_queries"
OUT = HERE / "artifacts" / "fixed_codebook127"
SEED = 20260822
N_WORDS = 127


def digest(label: str) -> str:
    return hashlib.sha256(f"{SEED}:{label}".encode()).hexdigest()


def main() -> None:
    gt = json.loads((DATASET / "ground_truth.json").read_text(encoding="utf-8"))
    candidate_manifest = json.loads(
        (CANDIDATES / "query_manifest.json").read_text(encoding="utf-8"))
    vocabulary = set(candidate_manifest["vocabulary"])

    words_by_edge: dict[tuple[int, int], list[str]] = {}
    for word in vocabulary:
        entry = gt["word_dict"][word]
        if entry["count"] != 2 or len(entry["pages"]) != 2:
            continue
        edge = tuple(sorted(entry["pages"]))
        words_by_edge.setdefault(edge, []).append(word)

    graph = nx.Graph()
    for edge, words in sorted(words_by_edge.items()):
        representative = min(words, key=lambda word: digest(f"edge-word:{word}"))
        # Unique deterministic weights break ties while maxcardinality preserves
        # the primary objective of finding as many disjoint page pairs as possible.
        weight = int(digest(f"matching:{edge[0]}:{edge[1]}:{representative}")[:13], 16)
        graph.add_edge(*edge, word=representative, weight=weight)
    matching = nx.max_weight_matching(graph, maxcardinality=True, weight="weight")
    matched = []
    for left, right in matching:
        a, b = sorted((left, right))
        matched.append((graph[a][b]["word"], a, b))
    matched.sort(key=lambda item: digest(f"select:{item[0]}:{item[1]}:{item[2]}"))
    if len(matched) < N_WORDS:
        raise RuntimeError(f"only {len(matched)} disjoint candidate words")
    selected = matched[:N_WORDS]

    code_order = sorted((word for word, _, _ in selected),
                        key=lambda word: digest(f"code:{word}"))
    codes = {word: index + 1 for index, word in enumerate(code_order)}
    bit_groups = [[word for word in code_order if codes[word] & (1 << bit)]
                  for bit in range(7)]
    if any(len(group) != 64 for group in bit_groups):
        raise AssertionError("codes 1..127 must yield seven OR-64 groups")

    expected_by_page = {page_id: None for page_id in range(len(gt["pages"]))}
    occurrences = {}
    for word, page_a, page_b in selected:
        occurrences[word] = [page_a, page_b]
        for page_id in (page_a, page_b):
            if expected_by_page[page_id] is not None:
                raise AssertionError(f"page {page_id} contains two selected words")
            expected_by_page[page_id] = word
    pages = []
    for page_id in range(len(gt["pages"])):
        word = expected_by_page[page_id]
        code = 0 if word is None else codes[word]
        pages.append({"page_id": page_id, "image": gt["pages"][page_id]["path"],
                      "expected_word": word, "expected_code": code,
                      "expected_bits_lsb_first": [(code >> bit) & 1 for bit in range(7)]})

    manifest = {
        "experiment": "fixed-codebook127-canonical-v1",
        "dataset": gt["manifest"]["dataset"],
        "dataset_source_sha256": gt["manifest"]["source_sha256"],
        "seed": SEED,
        "selection": "127 font-calibrated count-2 words whose two-page occurrence sets are pairwise disjoint",
        "codebook": [{"word": word, "code": codes[word], "pages": occurrences[word]}
                     for word in code_order],
        "bit_groups": bit_groups,
        "pages": pages,
        "n_words": N_WORDS,
        "n_bits": 7,
        "words_per_bit": [len(group) for group in bit_groups],
        "positive_pages": sum(page["expected_code"] != 0 for page in pages),
        "none_pages": sum(page["expected_code"] == 0 for page in pages),
        "ambiguous_pages": 0,
        "candidate_matching_size": len(matched),
        "threshold_source": "frozen per-word font-only synthetic calibration",
        "document_calibration": False,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    all_specs = json.loads(
        (CANDIDATES / "split7x9_kernels.json").read_text(encoding="utf-8"))
    all_thresholds = json.loads(
        (CANDIDATES / "per_word_thresholds.json").read_text(encoding="utf-8"))
    (OUT / "split7x9_kernels.json").write_text(
        json.dumps({word: all_specs[word] for word in code_order}, indent=2), encoding="utf-8")
    threshold_subset = {
        **{key: value for key, value in all_thresholds.items()
           if key not in ("thresholds", "details")},
        "thresholds": {word: all_thresholds["thresholds"][word] for word in code_order},
        "details": {word: all_thresholds["details"][word] for word in code_order},
    }
    (OUT / "per_word_thresholds.json").write_text(
        json.dumps(threshold_subset, indent=2), encoding="utf-8")
    print(json.dumps({key: manifest[key] for key in
                      ("n_words", "positive_pages", "none_pages",
                       "ambiguous_pages", "candidate_matching_size")}, indent=2))


if __name__ == "__main__":
    main()
