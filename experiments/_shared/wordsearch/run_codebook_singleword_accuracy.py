"""Single-word detector accuracy for the 127 fixed-codebook words: every word, every page.

WHAT THIS MEASURES. One detector per word, run on its own -- "does THIS word appear on THIS page".
No OR across words, no code. That is the missing half of the word-search evaluation: the dense
7-bit code number is `fixed_codebook127/n329_full28_summary.json` (84.80%, 279/329 pages), and the
per-word number had never been run on the codebook words at all. The 97% the paper currently prints
for that cell comes from `or127_load`, which is a DIFFERENT 127 words (9 in common) and is a single
127-way OR giving one decision per page -- not a per-word measurement.

The paper's table calls this cell "one-hot" (`tab:classification-accuracy`). That is the paper's
word for it; what is measured here is plainly a single-word detector, and the artifacts are named
that way.

THE UNIT IS ONE (word, page) SEARCH. 127 words x 329 pages = 41,783 decisions; the decision agrees
with ground truth or it does not. 254 of them are positive -- each codebook word occurs on exactly
two pages and the occurrence sets are pairwise disjoint -- so accuracy alone reads ~99% on the
imbalance and the confusion matrix is what carries the meaning. `summary.json` reports both.

WHY IT IS COMPARABLE TO THE 84.80%. Same detectors, same harness, same dataset:

  * the detector is `full28_filter([word], specs, thresholds)`. `balanced_reduce` over a single hit
    returns that hit unchanged, so a one-word filter is byte-identical to that word's contribution
    to its bit in the run that produced 84.80%. No filter code is duplicated here.
  * kernels and thresholds are the deployed `split7x9_kernels.json` and `per_word_thresholds.json`,
    loaded exactly as `build_dynamic_runner` loads them.
  * the browser is `run_fixed_codebook_accuracy.driver()` UNCHANGED -- headless Selenium with
    `--force-device-scale-factor=1`. This deliberately does not follow the headed-Chrome
    rule: that rule governs the timing and cross-origin experiments, where the claim is about what
    a real browser does. This number goes in the same table cell as 84.80%, so it has to come off
    the same harness, and 84.80% came off this one. Do not "fix" it.

NO TILING. `DYNAMIC_APP` injects one filter at a time into a 600x800 canvas and scans it, so the
127 detectors cost 127 sequential renders per page and never touch a canvas-size limit. Tiling
detectors side by side would cap out at four per pass and buys nothing.

GROUND TRUTH IS CROSS-CHECKED BEFORE ANY RENDER. `manifest["codebook"]` page lists must agree with
`canonical_600x800/ground_truth.json`'s `word_dict` AND with the `expected_word` column of
`manifest["pages"]`. A run against drifted labels is worthless, so a mismatch aborts.

    python experiments/_shared/wordsearch/run_codebook_singleword_accuracy.py --limit-words 8
    python experiments/_shared/wordsearch/run_codebook_singleword_accuracy.py
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"models/wordsearch"))
sys.path.insert(0,str(Path(__file__).resolve().parent))

from run_fixed_codebook_accuracy import DATASET, HEIGHT, WIDTH, driver, full28_filter

HERE = Path(__file__).resolve().parents[3] / "models/wordsearch"
CODEBOOK_DIR = HERE / "artifacts" / "fixed_codebook127"
GT_JSON = HERE / "artifacts" / "canonical_600x800" / "ground_truth.json"

# `DYNAMIC_APP`, with the seven bit filters replaced by N word filters and the code/bit
# bookkeeping dropped -- a word either fired on this page or it did not.
SINGLEWORD_APP = r"""
const CFG=__CONFIG__,defs=document.getElementById('dynamic-defs');
window.__done=false;window.__fatal=null;window.__results=[];
window.__progress={done:0,total:CFG.pages.length,page:null,word:null};
const frame=()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));
function load(src){return new Promise((resolve,reject)=>{const image=new Image();
  image.onload=()=>resolve(image);image.onerror=reject;image.src=src})}
function scan(data){let active=0,maxValue=0;
  for(let offset=0;offset<data.length;offset+=4){
    const value=Math.max(data[offset],data[offset+1],data[offset+2]);
    if(value){active++;if(value>maxValue)maxValue=value;}}
  return {received:active>0,active_pixels:active,max_value:maxValue};}
async function run(){
  for(const page of CFG.pages){
    const image=await load(page.image),signals=[];
    for(let w=0;w<CFG.words.length;w++){
      window.__progress.page=page.page_id;window.__progress.word=CFG.words[w];
      defs.innerHTML=CFG.filterXML[w];await frame();
      const canvas=document.createElement('canvas');canvas.width=CFG.width;canvas.height=CFG.height;
      const ctx=canvas.getContext('2d');ctx.filter='url(#bank)';
      ctx.drawImage(image,0,0,CFG.width,CFG.height);ctx.filter='none';
      signals.push(scan(ctx.getImageData(0,0,canvas.width,canvas.height).data));
      canvas.width=1;canvas.height=1;canvas.remove();defs.replaceChildren();await frame();
    }
    window.__results.push({page_id:page.page_id,signals});window.__progress.done++;
  }
  window.__progress.word=null;window.__done=true;
}
run().catch(error=>{window.__fatal=String(error&&error.stack?error.stack:error);
  window.__done=true;});
"""


def load_inputs() -> tuple[dict, list[str], dict, dict]:
    manifest = json.loads((CODEBOOK_DIR / "manifest.json").read_text(encoding="utf-8"))
    specs = json.loads((CODEBOOK_DIR / "split7x9_kernels.json").read_text(encoding="utf-8"))
    threshold_data = json.loads(
        (CODEBOOK_DIR / "per_word_thresholds.json").read_text(encoding="utf-8"))
    thresholds = {word: float(value) for word, value in threshold_data["thresholds"].items()}
    words = [entry["word"] for entry in manifest["codebook"]]
    return manifest, words, specs, thresholds


def verify_labels(manifest: dict) -> dict[str, set[int]]:
    """Positive page set per word, agreed by three independent sources or the run aborts."""
    word_dict = json.loads(GT_JSON.read_text(encoding="utf-8"))["word_dict"]
    by_expected_word: dict[str, set[int]] = {}
    for page in manifest["pages"]:
        if page["expected_word"]:
            by_expected_word.setdefault(page["expected_word"], set()).add(page["page_id"])

    truth: dict[str, set[int]] = {}
    problems = []
    for entry in manifest["codebook"]:
        word, pages = entry["word"], set(entry["pages"])
        if set(word_dict.get(word, {}).get("pages", [])) != pages:
            problems.append(f"{word}: ground_truth.json word_dict disagrees with the codebook")
        if by_expected_word.get(word, set()) != pages:
            problems.append(f"{word}: manifest expected_word column disagrees with the codebook")
        truth[word] = pages
    if problems:
        raise SystemExit("ground-truth cross-check failed:\n  " + "\n  ".join(problems[:20]))
    print(f"[LABELS] {len(truth)} words agreed by codebook, word_dict and expected_word; "
          f"{sum(len(v) for v in truth.values())} positive (word, page) pairs", flush=True)
    return truth


def build_runner(out_dir: Path, pages: list[dict], words: list[str],
                 filter_xml: list[str]) -> Path:
    config = {
        "pages": [{"page_id": page["page_id"],
                   "image": (DATASET / page["image"]).resolve().as_uri()}
                  for page in pages],
        "words": words, "filterXML": filter_xml,
        "width": WIDTH, "height": HEIGHT,
    }
    first = pages[0]["page_id"] if pages else "empty"
    last = pages[-1]["page_id"] if pages else "empty"
    runner = out_dir / f"_singleword_runner_{first}_{last}.html"
    runner.write_text(
        '<!doctype html><meta charset="utf-8"><svg width="0" height="0">'
        '<defs id="dynamic-defs"></defs></svg><script>'
        + SINGLEWORD_APP.replace("__CONFIG__", json.dumps(config)) + '</script>',
        encoding="utf-8")
    return runner


def run_chunk(out_dir: Path, pages: list[dict], words: list[str],
              filter_xml: list[str]) -> list[dict]:
    """One bounded page batch in a fresh Chrome process."""
    runner = build_runner(out_dir, pages, words, filter_xml)
    browser = driver()
    try:
        browser.get(runner.resolve().as_uri())
        deadline = time.monotonic() + max(600, 6.0 * len(words) * len(pages))
        last = None
        while time.monotonic() < deadline:
            state = browser.execute_script(
                "return {done:window.__done,fatal:window.__fatal,"
                "progress:window.__progress,results:window.__results}")
            if state["fatal"]:
                raise RuntimeError(state["fatal"])
            progress = state.get("progress")
            if progress and progress != last:
                print(f"[PROGRESS] pages={progress.get('done')}/{progress.get('total')} "
                      f"page={progress.get('page')} word={progress.get('word')}", flush=True)
                last = progress
            if state["done"]:
                return state.get("results") or []
            time.sleep(0.25)
        raise TimeoutError(f"single-word chunk of {len(pages)} pages timed out")
    finally:
        browser.quit()
        # A generated page left in an artifact directory gets copied into the artifact
        # repo. Chrome has released it by the time quit() returns.
        runner.unlink(missing_ok=True)


def evaluate(out_dir: Path, words: list[str], specs: dict, thresholds: dict,
             pages: list[dict], batch_size: int) -> list[dict]:
    """Resumable: one checkpoint line per page, keyed by page_id."""
    filter_xml = [full28_filter([word], specs, thresholds) for word in words]
    checkpoint = out_dir / "checkpoint.jsonl"
    done: dict[int, dict] = {}
    if checkpoint.exists():
        for line in checkpoint.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("words") == words:      # a different word set is a different run
                    done[row["page_id"]] = row
        print(f"[RESUME] {len(done)}/{len(pages)} pages from {checkpoint.name}", flush=True)

    pending = [page for page in pages if page["page_id"] not in done]
    with checkpoint.open("a", encoding="utf-8") as handle:
        for start in range(0, len(pending), batch_size):
            chunk = pending[start:start + batch_size]
            rows = run_chunk(out_dir, chunk, words, filter_xml)
            if len(rows) != len(chunk):
                raise RuntimeError(f"expected {len(chunk)} chunk rows, got {len(rows)}")
            for row in rows:
                record = {"page_id": row["page_id"], "words": words, "signals": row["signals"]}
                done[row["page_id"]] = record
                handle.write(json.dumps(record) + "\n")
            handle.flush()
            print(f"[CHECKPOINT] {len(done)}/{len(pages)} pages", flush=True)
    return [done[page["page_id"]] for page in pages]


def write_results(out_dir: Path, manifest: dict, words: list[str], pages: list[dict],
                  truth: dict[str, set[int]], records: list[dict], wall_seconds: float) -> dict:
    decisions = []
    for record in records:
        page_id = record["page_id"]
        for word, signal in zip(words, record["signals"]):
            expected = 1 if page_id in truth[word] else 0
            observed = 1 if signal["received"] else 0
            decisions.append({
                "word": word, "page_id": page_id,
                "expected": expected, "observed": observed,
                "correct": int(expected == observed),
                "active_pixels": signal["active_pixels"],
                "max_value": signal["max_value"],
            })

    tp = sum(d["expected"] == 1 and d["observed"] == 1 for d in decisions)
    tn = sum(d["expected"] == 0 and d["observed"] == 0 for d in decisions)
    fp = sum(d["expected"] == 0 and d["observed"] == 1 for d in decisions)
    fn = sum(d["expected"] == 1 and d["observed"] == 0 for d in decisions)
    n = len(decisions)
    recall = tp / (tp + fn) if tp + fn else None
    precision = tp / (tp + fp) if tp + fp else None
    summary = {
        "label": "codebook127_singleword",
        "protocol": (f"{len(words)} independent one-word SVG detectors from the deployed "
                     f"fixed-codebook127 kernels x {len(pages)} canonical pages; Canvas readback; "
                     "no cross-word OR and no code; one decision = one (word, page) search; frozen per-word "
                     "font-only thresholds; same detectors, harness and dataset as the dense "
                     "n329_full28 run"),
        "dataset": manifest["dataset"],
        "dataset_source_sha256": manifest["dataset_source_sha256"],
        "n_words": len(words), "n_pages": len(pages), "decisions": n,
        "confusion": {"TP": tp, "TN": tn, "FP": fp, "FN": fn},
        "accuracy": (tp + tn) / n if n else None,
        "recall": recall,
        "precision": precision,
        "specificity": tn / (tn + fp) if tn + fp else None,
        "f1": (2 * precision * recall / (precision + recall) if precision and recall else None),
        "positive_decisions": tp + fn,
        "negative_decisions": tn + fp,
        "wall_seconds_this_invocation": wall_seconds,
    }

    with (out_dir / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "word", "page_id", "expected", "observed", "correct", "active_pixels", "max_value"])
        writer.writeheader()
        writer.writerows(decisions)

    per_word = []
    for word in words:
        rows = [d for d in decisions if d["word"] == word]
        w_tp = sum(d["expected"] == 1 and d["observed"] == 1 for d in rows)
        w_fn = sum(d["expected"] == 1 and d["observed"] == 0 for d in rows)
        w_fp = sum(d["expected"] == 0 and d["observed"] == 1 for d in rows)
        per_word.append({
            "word": word, "positives": w_tp + w_fn, "TP": w_tp, "FN": w_fn, "FP": w_fp,
            "false_positive_pages": ";".join(
                str(d["page_id"]) for d in rows if d["expected"] == 0 and d["observed"] == 1),
        })
    with (out_dir / "per_word.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "word", "positives", "TP", "FN", "FP", "false_positive_pages"])
        writer.writeheader()
        writer.writerows(sorted(per_word, key=lambda r: (-r["FP"], -r["FN"], r["word"])))

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit-words", type=int, default=0,
                        help="smoke test: only the first N codebook words (0 = all 127)")
    parser.add_argument("--limit-pages", type=int, default=0,
                        help="only the first N pages (0 = all 329)")
    parser.add_argument("--batch-size", type=int, default=10,
                        help="pages per fresh Chrome process")
    parser.add_argument("--out-dir", default="codebook127_singleword")
    args = parser.parse_args()
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be positive")

    manifest, words, specs, thresholds = load_inputs()
    truth = verify_labels(manifest)
    pages = manifest["pages"]
    if args.limit_words:
        words = words[:args.limit_words]
    if args.limit_pages:
        pages = pages[:args.limit_pages]

    out_dir = HERE / "artifacts" / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[RUN] {len(words)} words x {len(pages)} pages = "
          f"{len(words) * len(pages):,d} decisions", flush=True)

    started = time.monotonic()
    records = evaluate(out_dir, words, specs, thresholds, pages, args.batch_size)
    summary = write_results(out_dir, manifest, words, pages, truth, records,
                            time.monotonic() - started)
    print(json.dumps({k: v for k, v in summary.items() if k != "protocol"}, indent=2))


if __name__ == "__main__":
    main()
