"""
Selenium automation for the official n=100 multi-frame GPU timing side-channel
experiment (10 frames x 10 repeats/frame). Each run forces the classifier to
the frame's own ground-truth color first, then flips once to the opposite --
no calibration-order axis to cross anymore (see index.html).

Serves the repo root over a local HTTP server (not file://, to match the
only previously-validated deployment origin type -- Netlify/https -- and
avoid untested file:// edge cases with cross-origin iframes/blob downloads),
launches a fresh headed Chrome per combination pointed at
    index.html?frameNumber=<0-9>&repeat=<0-9>
polls the download directory for the deterministic CSV filename the page
produces, and moves on to the next combination.

OPERATIONAL PREREQUISITES (read before running the full batch):
  - Must run HEADED, not headless. Headless Chrome can silently fall back to
    a software rasterizer (SwiftShader) instead of real GPU compositing,
    which would invalidate the entire timing side channel. Before trusting
    a full batch's results, open chrome://gpu in the same Chrome
    binary/profile and confirm hardware acceleration is active.
  - The Chrome window must stay focused/foregrounded for the whole run.
    measureGpuFilterLoop() in index.html relies on requestAnimationFrame,
    which Chrome throttles heavily for backgrounded/minimized tabs -- this
    would silently corrupt measurements rather than error out. Don't open
    other windows/tabs, don't let the OS switch focus away, and disable
    Windows sleep/screen-lock for the whole batch (~2.5-3 hours for 100
    runs at ~67s/run + 30s gap).
  - Don't run other GPU-heavy applications during the batch.

Usage:
    python run_multi_frame_experiment.py            # full 100-run batch
    python run_multi_frame_experiment.py --limit 3  # smoke test: first 3 combos only
"""
import argparse
import functools
import http.server
import itertools
import json
import random
import threading
import time
from datetime import datetime
from pathlib import Path

from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.common.exceptions import WebDriverException

REPO_ROOT = Path(__file__).resolve().parents[3]
DOWNLOAD_DIR = Path(__file__).resolve().parent / "downloads"
# Runtime state lives below downloads/ (excluded from releases) and is kept per site,
# so a live-site combination is never skipped as "done" by a replica run or vice versa.
def manifest_path(site):
    return DOWNLOAD_DIR / f"progress_manifest_{site}.json"


def results_path(site):
    return DOWNLOAD_DIR / f"e2e_results_{site}.jsonl"
PORT = 8743
REPLICA_PORT = 8787

NUM_FRAMES = 10
REPEATS_PER_FRAME = 10  # 10 repeats/frame, 100 total
HARD_TIMEOUT_S = 5 * 60  # generous fallback; estimated per-run wall clock is ~67s
POLL_INTERVAL_S = 3
GAP_BETWEEN_RUNS_S = 30
MAX_RETRIES = 1  # retry once (fresh browser) before marking a combo permanently failed


def start_local_server(directory, port):
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(directory))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def load_manifest(site):
    if manifest_path(site).exists():
        with open(manifest_path(site), encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_manifest(manifest, site):
    with open(manifest_path(site), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)


def combo_key(frame, repeat):
    return f"frame{frame}_rep{repeat}"


def expected_filename_prefix(frame, repeat):
    return f"gpu_filter_backdrop_sparse_benchmark_frame{frame}_rep{repeat}_"


def make_chrome_driver():
    options = Options()
    options.add_argument("--start-maximized")
    options.add_argument("--disable-session-crashed-bubble")
    options.add_argument("--disable-infobars")
    options.add_experimental_option("excludeSwitches", ["enable-automation"])
    prefs = {
        "download.default_directory": str(DOWNLOAD_DIR),
        "download.prompt_for_download": False,
        "download.directory_upgrade": True,
        "profile.default_content_setting_values.automatic_downloads": 1,
        "safebrowsing.enabled": True,
    }
    options.add_experimental_option("prefs", prefs)
    # Intentionally NOT headless -- see module docstring.
    return webdriver.Chrome(options=options)


def wait_for_download(prefix, timeout_s):
    """Poll DOWNLOAD_DIR for a file matching '{prefix}*.csv' that is no
    longer growing (stable size across two consecutive checks) and has no
    '.crdownload' sibling. Returns the matched Path, or None on timeout."""
    deadline = time.time() + timeout_s
    last_size = {}
    while time.time() < deadline:
        matches = sorted(DOWNLOAD_DIR.glob(f"{prefix}*.csv"))
        crdownloads = list(DOWNLOAD_DIR.glob(f"{prefix}*.crdownload"))
        if matches and not crdownloads:
            f = matches[-1]
            size = f.stat().st_size
            if last_size.get(f.name) == size and size > 0:
                return f
            last_size[f.name] = size
        time.sleep(POLL_INTERVAL_S)
    return None


def wait_for_summary(driver, timeout_s):
    """Read the in-page aggregate published by index.html."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            value = driver.execute_script("return window.__e2eResult || null;")
            if value and value.get('type') == 'e2e151-result':
                return value
        except WebDriverException:
            pass
        time.sleep(1)
    return None


def run_one_combo(frame, repeat, base_url):
    separator = "&" if "?" in base_url else "?"
    url = f"{base_url}{separator}frameNumber={frame}&repeat={repeat}"
    prefix = expected_filename_prefix(frame, repeat)
    print(f"[{datetime.now().isoformat(timespec='seconds')}] Launching frame={frame} repeat={repeat}")
    print(f"  URL: {url}")

    driver = make_chrome_driver()
    try:
        driver.get(url)
        found = wait_for_download(prefix, HARD_TIMEOUT_S)
        summary = wait_for_summary(driver, 10)
        if found is None:
            print(f"  TIMEOUT waiting for {prefix}*.csv after {HARD_TIMEOUT_S}s")
            return None
        if summary is None:
            print("  WARNING: CSV arrived without in-page summary")
        else:
            print(f"  Result: predicted={summary['predicted']} expected={summary['expected']} "
                  f"success={summary['success']} native_med={summary['nativeMedianMs']:.3f} "
                  f"flipped_med={summary['flippedMedianMs']:.3f}")
        print(f"  Done: {found.name}")
        return {'filename': found.name, 'summary': summary}
    except WebDriverException as e:
        print(f"  WebDriver error: {e}")
        return None
    finally:
        try:
            driver.quit()
        except Exception:
            pass


def main():
    global DOWNLOAD_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None,
                         help="Only run the first N combinations (smoke test before the full batch).")
    parser.add_argument("--site", choices=("replica", "live"), default="replica",
                        help="offline packaged replica (default) or live Wikimedia pages")
    parser.add_argument("--out",type=Path,help="fresh directory for all raw acquisitions and runtime state")
    args = parser.parse_args()
    if args.out:
        if args.out.exists():raise RuntimeError("Choose fresh output")
        DOWNLOAD_DIR=args.out.resolve()

    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    servers = [start_local_server(REPO_ROOT, PORT)]
    if args.site == "replica":
        servers.append(start_local_server(REPO_ROOT / "experiments/_shared/demos/wikipedia", REPLICA_PORT))
        base_url = (f"http://127.0.0.1:{PORT}/experiments/_shared/demos/e2e/"
                    "CatsDogs_Chrome151_E2E_Replica/index.html"
                    f"?replicaBase=http://127.0.0.1:{REPLICA_PORT}/index.html&autorun=1")
    else:
        base_url = (f"http://127.0.0.1:{PORT}/experiments/_shared/demos/e2e/"
                    "CatsDogs_Chrome151_E2E/index.html")
    print(f"Serving {args.site} E2E at {base_url}")
    print("REMINDER: run headed (not headless), keep the Chrome window focused/foregrounded,")
    print("disable sleep/screen-lock, and verify chrome://gpu shows hardware acceleration.")

    combos = list(itertools.product(range(NUM_FRAMES), range(REPEATS_PER_FRAME)))
    random.Random(0).shuffle(combos)  # fixed seed: reduces time-of-day/thermal confounding, reproducible across resumed runs
    if args.limit is not None:
        combos = combos[:args.limit]
    print(f"Total combinations this run: {len(combos)}")

    manifest = load_manifest(args.site)

    for frame, repeat in combos:
        key = combo_key(frame, repeat)
        if manifest.get(key, {}).get("status") == "done":
            print(f"Skipping {key} (already done: {manifest[key]['filename']})")
            continue

        attempt = 0
        result = None
        while attempt <= MAX_RETRIES and result is None:
            attempt += 1
            if attempt > 1:
                print(f"Retry {attempt - 1}/{MAX_RETRIES} for {key}")
            result = run_one_combo(frame, repeat, base_url)

        if result:
            manifest[key] = {
                "status": "done",
                "filename": result['filename'],
                "summary": result['summary'],
                "timestamp": datetime.now().isoformat(timespec="seconds"),
            }
        else:
            manifest[key] = {
                "status": "failed",
                "filename": None,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
            }
            print(f"PERMANENTLY FAILED: {key} (after {MAX_RETRIES + 1} attempts) -- continuing with next combination")

        save_manifest(manifest, args.site)
        if result:
            record = dict(result['summary'] or {})
            record.update({'frame': frame, 'repeat': repeat,
                           'csv': result['filename'], 'site': args.site})
            with open(results_path(args.site), 'a', encoding='utf-8') as fh:
                fh.write(json.dumps(record, sort_keys=True) + '\n')
        time.sleep(GAP_BETWEEN_RUNS_S)

    done = sum(1 for v in manifest.values() if v["status"] == "done")
    failed = sum(1 for v in manifest.values() if v["status"] == "failed")
    print(f"\nBatch complete: {done} done, {failed} failed.")
    print(f"Downloaded CSVs are in: {DOWNLOAD_DIR}")


if __name__ == "__main__":
    main()
