# Run the experiments

This guide links every result in the paper to the command that reproduces it.
The numerical replay needs only the Python standard library and the saved
records; the live commands re-measure in a real browser. All commands run from
the repository root with Python 3.11.

## Start here: verify every paper number

```sh
python -B review_results.py
```

This recomputes classification accuracy, inference and trial timings,
end-to-end correctness, and the Face Verification ROC from the saved records.
It needs none of the withheld face data, takes about 5 seconds, and ends with
`PASS: Archived results checks completed.` Add `--experiment 06` (or 05, 07,
08, 09) to check one end-to-end study.

## What each paper result comes from

| Paper result | Experiment | How to reproduce it |
| --- | --- | --- |
| Table 2: classification accuracy and agreement | 01, 02 | replay 01 and 02, or re-measure live |
| Table 3: same-origin inference time and complexity | 03 | replay 03, or re-measure live |
| Table 4: platform timings and correctness | 04 | recorded `04_platforms/recorded/frame_timings.csv`, plus the live demo |
| Table 5(a): end-to-end outcomes and latency | 05-09 | replay 05-09 |
| Table 5(b): correct decisions by stage | 11 | `11_stage_attribution/compute.py` |
| Figure 3: Face Verification ROC | 10 | `10_face_roc/compute.py` |

The [results workbook](../paper_results.xlsx) collects the reported values.

## Replay from the saved measurements

Standard library only. Each command writes a `replay.log` with the aggregates;
the input population sizes are fixed by the records.

```sh
# accuracy and timing
python -B experiments/01_model_accuracy/run.py replay --out evaluation_outputs/replay_accuracy
python -B experiments/02_wordsearch_accuracy/run.py replay --out evaluation_outputs/replay_wordsearch
python -B experiments/03_inference_timing/run.py replay --out evaluation_outputs/replay_timing
# end-to-end: 05 Cats/Dogs, 06 Face GPU, 07 Word Search, 08 Face AMD, 09 Face Intel
python -B experiments/05_catsdogs_gpu_zip/run.py replay --out evaluation_outputs/replay_catsdogs
python -B experiments/06_face_gpu_zip/run.py replay --out evaluation_outputs/replay_face_gpu
python -B experiments/07_wordsearch_gpu_zip/run.py replay --out evaluation_outputs/replay_wordsearch_e2e
python -B experiments/08_face_dvfs_amd/run.py replay --out evaluation_outputs/replay_face_amd
python -B experiments/09_face_dvfs_intel/run.py replay --out evaluation_outputs/replay_face_intel
```

## Offline calculations

```sh
# Figure 3: Face ROC over 1,000 matching and 99,000 non-matching pairs
python experiments/10_face_roc/compute.py --out evaluation_outputs/face_roc
# Table 5(b): where predictions change, over all 400 paired cases
python experiments/11_stage_attribution/compute.py --out evaluation_outputs/accuracy_by_stage
```

Open `metrics.json` or `summary.json` in the output folder for the results.

## Re-measure live in Chrome (optional)

Install Google Chrome and `pip install -r requirements.txt`. Use
x86-64 with Python 3.11 for the INT8 checkpoints (FBGEMM). Run one at a time;
the checks share local ports. The original CNN runs used Chrome 151 — record
your browser version and device for comparison.

```sh
# 01 classification over the full populations (append --limit 1 for a one-image check)
python experiments/01_model_accuracy/run.py live cup -- --out evaluation_outputs/cup_full.csv
python experiments/01_model_accuracy/run.py live catsdogs -- --out evaluation_outputs/catsdogs_full.csv
# 02 Word Search: 329 dense pages, then all 41,783 word-page pairs
python experiments/02_wordsearch_accuracy/run.py live dense -- --limit 329 --out evaluation_outputs/word_pages_full
python experiments/02_wordsearch_accuracy/run.py live single-word -- --out-dir evaluation_outputs/word_single_full
# 03 same-origin timing, 100 images x 3 renders (add --window-x/--window-y after -- to pick a display)
python experiments/03_inference_timing/run.py live same-origin -- --model cup --n 100 --repeats 3 --out evaluation_outputs/cup_timing_100.csv
```

Each `--out` CSV has a matching JSON; read `sop_ms.median` for the timing
median. The Word Search same- and cross-origin RAF values (349.8 ms and
349.9 ms) are in
[the recorded summary](03_inference_timing/recorded/wordsearch/textsearch_timing_summary.json).

### Platform demo (experiment 04)

```sh
python experiments/04_platforms/run.py
```

Open http://127.0.0.1:8000/, click **Run all 10 frames**, then **Download JSON
report**; Ctrl+C stops the site. The published platform medians are in the
workbook.

## Inspect the end-to-end trials

Per-case decisions and durations:
[05 Cats/Dogs](05_catsdogs_gpu_zip/analysis/cases.csv),
[06 Face GPU](06_face_gpu_zip/analysis/per_index.csv),
[07 Word Search](07_wordsearch_gpu_zip/analysis/per_case.csv),
[08 Face AMD](08_face_dvfs_amd/analysis/per_case.csv),
[09 Face Intel](09_face_dvfs_intel/analysis/per_case.csv).
Paths in historical run metadata refer to the capture machine.

## Face end-to-end from restricted data

The replay of 06, 08 and 09 above needs no face data. To re-run them live from
the original probe inputs, an authorized evaluator follows
[FACE_RESTRICTED_DATA.md](../FACE_RESTRICTED_DATA.md): extract the withheld
archive at the artifact root, then

```sh
python experiments/_shared/current_face.py --study gpu --mode check   # gpu=06, amd=08, intel=09
```

and use its `oracle` and `attack` modes. Local Face training and evaluation
with independently obtained CelebA data is in the
[model guide](../models/README.md#face-verification).

## Layout

    01_model_accuracy/       CNN classification accuracy (Table 2)
    02_wordsearch_accuracy/  Word Search accuracy (Table 2)
    03_inference_timing/     same-origin timing and complexity (Table 3)
    04_platforms/            per-platform timing demo and records (Table 4)
    05_catsdogs_gpu_zip/     end-to-end Cats vs. Dogs (Table 5a)
    06_face_gpu_zip/         end-to-end Face, GPU (Table 5a)
    07_wordsearch_gpu_zip/   end-to-end Word Search (Table 5a)
    08_face_dvfs_amd/        end-to-end Face, AMD (Table 5a)
    09_face_dvfs_intel/      end-to-end Face, Intel (Table 5a)
    10_face_roc/             Face Verification ROC (Figure 3)
    11_stage_attribution/    correct decisions by stage (Table 5b)
    _shared/                 code shared across the experiments

Each numbered folder carries its `run.py` or `compute.py`, the `recorded/`
measurements, and an `analysis/` view of the results.
