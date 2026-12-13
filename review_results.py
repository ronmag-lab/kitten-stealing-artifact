#!/usr/bin/env python3
"""Recompute paper results from archived numerical records."""
import argparse
import csv
import json
import math
import shutil
import statistics
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CASE_RECORDS = {"gpu_text_linux": "experiments/07_wordsearch_gpu_zip/analysis/per_case.csv",
                "gpu_face_linux": "experiments/06_face_gpu_zip/analysis/per_index.csv",
                "2h2b_amd": "experiments/08_face_dvfs_amd/analysis/per_case.csv",
                "2h2b_intel": "experiments/09_face_dvfs_intel/analysis/per_case.csv"}
STAGES = ("fp32_dec", "int8_dec", "filter_dec", "recovered_dec")
STAGE_ANALYSIS = ROOT / "experiments/11_stage_attribution/analysis"
E2E_STUDIES = {"05": "catsdogs", "06": "gpu_face_linux", "07": "gpu_text_linux",
               "08": "2h2b_amd", "09": "2h2b_intel"}


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def json_data(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compare_numbers(actual, expected, name):
    require(math.isclose(actual, expected, rel_tol=0, abs_tol=1e-9),
            f"{name}: {actual} differs from archived {expected}")


def analysis(script, *args):
    subprocess.run([sys.executable, "-B", str(script), *args], cwd=ROOT, check=True)


def table(script):
    """Run self-contained numerical analysis on a disposable copy of its inputs."""
    with tempfile.TemporaryDirectory(prefix="kittenstealing-table-") as temporary:
        work = Path(temporary) / "recorded"
        shutil.copytree(script.parent, work)
        analysis(work / script.name)


def stage_outcome(row, stage):
    value = row[stage]
    if value:
        return "correct" if int(value) == int(row["truth"]) else "wrong"
    if row["study"] == "gpu_text_linux" and stage in STAGES[:2]:
        return "not applicable"
    if stage == "filter_dec":
        return "unobserved"
    return "unknown"


def study_keys(rows, column):
    keys = {(row["study"], row[column]) for row in rows}
    require(len(keys) == len(rows), "Duplicate study/case keys")


def check_catsdogs_e2e():
    original = csv_rows(ROOT / "experiments/05_catsdogs_gpu_zip/analysis/cases.csv")
    baseline = json_data(ROOT / "experiments/05_catsdogs_gpu_zip/analysis/summary.json")
    require(len({row["case"] for row in original}) == len(original), "Duplicate Cats/Dogs case")
    original_correct = sum(row["expected"] == row["saved_full_precision_prediction"] for row in original)
    require((original_correct, len(original)) == (baseline["saved_correct"], baseline["cases"]),
            "Original Cats/Dogs totals differ")
    print(f"Original Cats/Dogs: {original_correct}/{len(original)} correct")
    for field in ("launch_to_page_summary_s", "launch_to_driver_done_s"):
        value = statistics.median(float(row[field]) for row in original)
        compare_numbers(value, baseline[field[:-2] + "_median_s"], field)
        print(f"Cats/Dogs {field}: {value:.4f} s")


def check_platforms():
    rows = csv_rows(ROOT / "experiments/04_platforms/recorded/frame_timings.csv")
    for platform in sorted({row["platform"] for row in rows}):
        for origin in ("same-origin", "cross-origin"):
            selected = [row for row in rows
                        if (row["platform"], row["origin"]) == (platform, origin)]
            require(len(selected) == 10 and {int(row["frame"]) for row in selected} == set(range(10)),
                    f"{platform}, {origin}: expected ten distinct frames")
            median = statistics.median(float(row["classification_time_ms"]) for row in selected)
            print(f"{platform}, {origin}: {median:.2f} ms over 10 saved frames")


def check_cases_and_transitions(study_filter=None):
    rows = csv_rows(STAGE_ANALYSIS / "matched_cases.csv")
    summaries = json_data(STAGE_ANALYSIS / "summary.json")["table5b_stage_counts"]
    if study_filter is not None:
        rows = [row for row in rows if row["study"] == study_filter]
        summaries = {study_filter: summaries[study_filter]}
        require(rows, f"Missing archived records for {study_filter}")
    else:
        check_catsdogs_e2e()
    study_keys(rows, "index")
    require({row["study"] for row in rows} == set(summaries),
            "Study coverage differs between the paired cases and summary")
    flows = Counter()
    totals = Counter()
    correct = Counter()
    for row in rows:
        study = row["study"]
        outcomes = [stage_outcome(row, stage) for stage in STAGES]
        totals[study] += 1
        correct[study] += outcomes[-1] == "correct"
        for index in range(len(STAGES) - 1):
            flows[study, STAGES[index], outcomes[index], STAGES[index + 1], outcomes[index + 1]] += 1

    for study, summary in summaries.items():
        require((correct[study], totals[study]) == (summary["readout_correct"], summary["inputs"]),
                f"{study}: case counts differ")
        print(f"{study}: {correct[study]}/{totals[study]} correct")
    saved = csv_rows(STAGE_ANALYSIS / "flows.csv")
    if study_filter is not None:
        saved = [row for row in saved if row["study"] == study_filter]
    fields = ("study", "source", "source_outcome", "target", "target_outcome")
    expected = {tuple(row[key] for key in fields): int(row["count"]) for row in saved}
    require(len(expected) == len(saved) and flows == expected, "Stage transition counts differ")
    print(f"Stage transitions: {len(rows)} paired cases and {len(flows)} transition groups")


def check_archived_medians(study_filter=None):
    summaries = json_data(STAGE_ANALYSIS / "summary.json")["table5b_stage_counts"]
    for study, record in CASE_RECORDS.items():
        if study_filter is not None and study_filter != study:
            continue
        durations = [float(row["wall_seconds"]) for row in csv_rows(ROOT / record)]
        require(len(durations) == summaries[study]["inputs"],
                f"{study}: trial duration count differs")
        require(all(math.isfinite(duration) and duration > 0 for duration in durations),
                f"{study}: invalid trial duration")
        print(f"{study}: median recorded trial duration {statistics.median(durations):.3f} s")


def check_roc():
    expected = json_data(ROOT / "experiments/10_face_roc/analysis/metrics.json")
    with tempfile.TemporaryDirectory(prefix="usenix-roc-") as temporary:
        output = Path(temporary) / "roc"
        subprocess.run([sys.executable, "-B", str(ROOT / "experiments/10_face_roc/compute.py"),
                        "--out", str(output)], cwd=ROOT, check=True, capture_output=True, text=True)
        actual = json_data(output / "metrics.json")
    require(actual["input_sha256"] == expected["input_sha256"], "ROC input file hashes differ")
    require(set(actual["arms"]) == set(expected["arms"]), "ROC model arms differ")
    for arm, measured in actual["arms"].items():
        recorded = expected["arms"][arm]
        for field in ("auc", "genuine", "impostor"):
            compare_numbers(measured[field], recorded[field], f"{arm} ROC {field}")
        require(len(measured["operating_points"]) == len(recorded["operating_points"]),
                f"{arm}: ROC operating point count differs")
        for observed, saved in zip(measured["operating_points"], recorded["operating_points"]):
            for field in ("target_fpr", "achieved_fpr", "tpr", "conservative_roc_tpr"):
                compare_numbers(observed[field], saved[field], f"{arm} ROC {field}")
        print(f"Face ROC {arm}: AUC {measured['auc']:.6f}")


def check_e2e_experiment(experiment):
    study = E2E_STUDIES[experiment]
    if study == "catsdogs":
        check_catsdogs_e2e()
    else:
        check_cases_and_transitions(study)
        check_archived_medians(study)
    print(f"PASS: Experiment {experiment} archived results checks completed.")


def main(experiment=None):
    if experiment is not None:
        check_e2e_experiment(experiment)
        return
    for heading, check in (
        ("Same-origin fidelity", lambda: table(ROOT / 'experiments/01_model_accuracy/recorded/cnn/compute_table3.py')),
        ("Word Search accuracy", lambda: table(ROOT / "experiments/02_wordsearch_accuracy/recorded/compute_wordsearch_accuracy.py")),
        ("CNN inference measurements", lambda: table(ROOT / 'experiments/03_inference_timing/recorded/cnn/compute_table4.py')),
        ("Word Search inference measurements", lambda: table(ROOT / 'experiments/03_inference_timing/recorded/wordsearch/compute_wordsearch_timing.py')),
        ("Device timings with per-frame records", check_platforms),
        ("End-to-end accuracy and stage transitions", check_cases_and_transitions),
        ("Archived trial durations", check_archived_medians),
        ("Face verification", check_roc),
    ):
        print(f"\n=== {heading} ===", flush=True)
        check()
    print("\nPASS: Archived results checks completed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=E2E_STUDIES,
                        help="check one end-to-end experiment from its saved numerical results")
    args = parser.parse_args()
    try:
        main(args.experiment)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"FAIL: {error}") from None
