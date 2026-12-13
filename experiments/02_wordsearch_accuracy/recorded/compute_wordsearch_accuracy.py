"""Word-search accuracy: the two cells the word-search row contributes to
`tab:classification-accuracy`. Self-contained:

    python compute_wordsearch_accuracy.py

No torch, no browser, no imports from the rest of the tree. If the paper and this script
disagree, the paper is wrong.

THE TWO NUMBERS ARE THE SAME DETECTORS MEASURED TWICE.

  single-word  one detector per word, run alone: "does THIS word appear on THIS page".
               One decision per (word, page): 127 x 329 = 41,783.
  dense        those same detectors OR-ed into seven bit groups and read as a 7-bit code.
               One decision per page: 329.

`report_identity()` checks the claim rather than assuming it: OR-ing the single-word results
over `bit_groups` should reproduce, page for page, the `bits_lsb_first` the dense run
recorded. It very nearly does, and where it does not the dense run is the one that slipped --
see that function for why this reports instead of aborting.

THE DENSE RUN IS NOT DETERMINISTIC. Two runs of the identical code over the identical 329
pages gave 279/329 (84.80%, the number the paper prints) and 283/329 (86.02%). The
single-word run is stable by comparison. Quote the dense number with that spread in mind.

The paper's table calls the first cell "one-hot". That is the paper's word; what is measured
is a single-word detector, and the artifacts are named that way.
"""
from __future__ import annotations

import ast
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Populations are fixed by the dataset and are asserted, not discovered: a short CSV is a
# normal intermediate state of a resumable run and must never be summarised as if complete.
N_PAGES = 329
N_WORDS = 127
N_DECISIONS = N_WORDS * N_PAGES          # 41,783
N_POSITIVE = 254                         # each codebook word occurs on exactly two pages


def load_rows(name: str, expected: int) -> list[dict]:
    path = HERE / name
    if not path.exists():
        raise SystemExit(f"missing input: {name}")
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    if len(rows) != expected:
        raise SystemExit(f"{name}: expected {expected} rows, got {len(rows)} "
                         "-- a resumable run that has not finished is not a population")
    return rows


def bits_of(cell: str) -> list[int]:
    cell = cell.strip()
    return [int(x) for x in (ast.literal_eval(cell) if cell.startswith("[") else list(cell))]


def dense(rows: list[dict]) -> dict:
    exact = sum(row["correct"].strip().lower() == "true" for row in rows)
    bit_correct = bit_total = 0
    for row in rows:
        for got, want in zip(bits_of(row["bits_lsb_first"]),
                             bits_of(row["expected_bits_lsb_first"])):
            bit_total += 1
            bit_correct += got == want
    return {
        "pages": len(rows),
        "exact_code_correct": exact,
        "exact_code_accuracy": exact / len(rows),
        "bit_correct": bit_correct, "bit_total": bit_total,
        "bit_accuracy": bit_correct / bit_total,
    }


def single_word(rows: list[dict]) -> dict:
    tp = tn = fp = fn = 0
    for row in rows:
        expected, observed = int(row["expected"]), int(row["observed"])
        if expected and observed:
            tp += 1
        elif expected:
            fn += 1
        elif observed:
            fp += 1
        else:
            tn += 1
    if tp + fn != N_POSITIVE:
        raise SystemExit(f"expected {N_POSITIVE} positive decisions, got {tp + fn}")
    recall = tp / (tp + fn)
    precision = tp / (tp + fp) if tp + fp else float("nan")
    return {
        "decisions": len(rows),
        "confusion": {"TP": tp, "TN": tn, "FP": fp, "FN": fn},
        "accuracy": (tp + tn) / len(rows),
        "recall": recall,
        "precision": precision,
        "specificity": tn / (tn + fp),
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else float("nan"),
    }


def per_word(word_rows: list[dict], dense_rows: list[dict], codebook: list[dict]) -> list[dict]:
    """Both encodings broken down per word.

    Each codebook word occupies exactly two pages, so its dense score is out of 2: did the
    7-bit code read correctly on the pages where that word is the one present. The
    single-word columns are that word's own detector over all 329 pages.
    """
    fired: dict[str, list[dict]] = {}
    for row in word_rows:
        fired.setdefault(row["word"], []).append(row)
    dense_by_page = {int(row["page_id"]): row for row in dense_rows}

    out = []
    for entry in codebook:
        word, pages = entry["word"], entry["pages"]
        rows = fired.get(word, [])
        tp = sum(int(r["expected"]) and int(r["observed"]) for r in rows)
        fn = sum(int(r["expected"]) and not int(r["observed"]) for r in rows)
        fp = sum((not int(r["expected"])) and int(r["observed"]) for r in rows)
        dense_ok = sum(
            dense_by_page[p]["correct"].strip().lower() == "true"
            for p in pages if p in dense_by_page)
        out.append({
            "word": word, "code": entry["code"], "pages": ";".join(str(p) for p in pages),
            "singleword_TP": tp, "singleword_FN": fn, "singleword_FP": fp,
            "dense_pages_correct": dense_ok, "dense_pages": len(pages),
            "false_positive_pages": ";".join(
                r["page_id"] for r in rows
                if not int(r["expected"]) and int(r["observed"])),
        })
    return out


def report_identity(word_rows: list[dict], dense_rows: list[dict],
                    groups: list[list[str]]) -> None:
    """OR the single-word results into the seven bit groups and compare to the dense run.

    In principle these are the same detectors and must agree on every page. In practice they
    do not quite, and the disagreement is a measurement about the dense encoder, not a bug in
    this comparison: the dense run is not deterministic. Two runs of the identical code over
    the identical 329 pages produced 279/329 and 283/329. Every disagreement seen so far runs
    the same way -- the single-word detector fires cleanly on the true word (a saturated
    625 px blob, max 255) and the dense run drops one of that word's bits.

    So this reports rather than aborts. A rising count, or a disagreement in the OTHER
    direction (dense sees a bit no single word explains), would mean something else is wrong
    and is worth stopping for.
    """
    fired: dict[int, set[str]] = {}
    for row in word_rows:
        page = int(row["page_id"])
        fired.setdefault(page, set())
        if int(row["observed"]):
            fired[page].add(row["word"])

    dense_missed, dense_extra = [], []
    for row in dense_rows:
        page = int(row["page_id"])
        recon = [1 if fired[page] & set(group) else 0 for group in groups]
        have = bits_of(row["bits_lsb_first"])
        if recon == have:
            continue
        (dense_missed if any(r and not h for r, h in zip(recon, have))
         else dense_extra).append(page)

    agree = len(dense_rows) - len(dense_missed) - len(dense_extra)
    print(f"identity check: {agree}/{len(dense_rows)} pages agree "
          "(single-word ORed over bit_groups vs the dense bits)")
    if dense_missed:
        print(f"  dense dropped a bit the single-word detector found: "
              f"{len(dense_missed)} pages {dense_missed[:8]}")
    if dense_extra:
        print(f"  !! dense set a bit no single word explains: "
              f"{len(dense_extra)} pages {dense_extra[:8]} -- investigate, this is not flake")
    print()


def main() -> None:
    manifest = json.loads((HERE / "codebook127_manifest.json").read_text(encoding="utf-8"))
    groups, codebook = manifest["bit_groups"], manifest["codebook"]
    dense_rows = load_rows("wordsearch_dense_recheck_329_pages.csv", N_PAGES)
    word_rows = load_rows("wordsearch_onehot_evaluation_41783_decisions.csv", N_DECISIONS)

    report_identity(word_rows, dense_rows, groups)

    # Per-word breakdown of both encodings, written next to the table it explains.
    breakdown = per_word(word_rows, dense_rows, codebook)
    with (HERE / "per_word_both_encodings.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(breakdown[0]))
        writer.writeheader()
        writer.writerows(sorted(
            breakdown, key=lambda r: (r["dense_pages_correct"], -r["singleword_FP"], r["word"])))
    perfect = sum(r["dense_pages_correct"] == r["dense_pages"] for r in breakdown)
    clean = sum(r["singleword_FN"] == 0 and r["singleword_FP"] == 0 for r in breakdown)
    print(f"per word ({len(breakdown)} words) -> per_word_both_encodings.csv")
    print(f"  dense code right on both its pages : {perfect}/{len(breakdown)}")
    print(f"  single-word detector with no error : {clean}/{len(breakdown)}\n")

    d, w = dense(dense_rows), single_word(word_rows)
    c = w["confusion"]

    print("Word search -- tab:classification-accuracy, Filter Acc. cell")
    print(f"  dataset       canonical-oliver-twist-mini-pages-v1, {N_PAGES} pages, "
          f"{N_WORDS} codebook words\n")
    print("  single-word detectors (paper: \"one-hot\")")
    print(f"    unit          one (word, page) search")
    print(f"    population    {w['decisions']:,d} decisions "
          f"({c['TP'] + c['FN']} positive, {c['TN'] + c['FP']:,d} negative)")
    print(f"    accuracy      {w['accuracy'] * 100:.2f}%")
    print(f"    recall        {w['recall'] * 100:.2f}%   ({c['TP']}/{c['TP'] + c['FN']})")
    print(f"    precision     {w['precision'] * 100:.2f}%   ({c['TP']}/{c['TP'] + c['FP']})")
    print(f"    specificity   {w['specificity'] * 100:.2f}%")
    print(f"    F1            {w['f1'] * 100:.2f}%")
    print(f"    confusion     TP {c['TP']}  FN {c['FN']}  FP {c['FP']}  TN {c['TN']:,d}\n")
    print("  dense 7-bit code")
    print(f"    unit          one page")
    print(f"    population    {d['pages']} pages")
    print(f"    exact code    {d['exact_code_accuracy'] * 100:.2f}%   "
          f"({d['exact_code_correct']}/{d['pages']})")
    print(f"    per bit       {d['bit_accuracy'] * 100:.2f}%   "
          f"({d['bit_correct']}/{d['bit_total']})")


if __name__ == "__main__":
    main()
