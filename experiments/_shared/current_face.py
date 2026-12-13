"""Run Face oracle/attack with installed Chrome, preserving frozen model and decoder."""
from __future__ import annotations
import argparse
import ast
import hashlib
import importlib.util
import inspect
import json
import platform
import time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
SOURCES = {'gpu': 'experiments/06_face_gpu_zip/source/bundle', 'amd': 'experiments/08_face_dvfs_amd/source', 'intel': 'experiments/09_face_dvfs_intel/source'}

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load_runner(study):
    base = ROOT / SOURCES[study]
    path = ROOT / 'experiments/_shared/runners' / f'face_{study}.py'
    spec = importlib.util.spec_from_file_location('current_face_' + study, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return (module, base, path, inspect.getsource(module.run_trial))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study', choices=SOURCES, required=True)
    p.add_argument('--mode', choices=['check', 'oracle', 'attack'], required=True)
    p.add_argument('--results', type=Path)
    p.add_argument('--limit', type=int, default=100)
    p.add_argument('--timeout', type=int, default=300)
    p.add_argument('--gap', type=float, default=30)
    p.add_argument('--chrome', type=Path)
    p.add_argument('--driver', type=Path)
    p.add_argument('--window-x', type=int, default=0)
    p.add_argument('--window-y', type=int, default=0)
    a = p.parse_args()
    if not 1 <= a.limit <= 100 or a.gap < 0:
        p.error('--limit must be 1..100 and --gap nonnegative')
    module, base, path, source = load_runner(a.study)
    manifest = module.verify_bundle(base)
    metadata = dict(adapter_sha256=sha(Path(__file__)), maintained_runner_sha256=sha(path), adapted_trial_sha256=hashlib.sha256(source.encode()).hexdigest(), os=platform.platform(), python=platform.python_version(), study=a.study, mode=a.mode, browser_selection='installed Chrome; Selenium Manager unless --driver supplied', deviations=['No Chrome version or GPU vendor gate', 'No fixed desktop dimensions or fullscreen requirement', 'Browser-target CDP SystemInfo', 'Attack independent of historical local oracle gate'], scope='Fresh current-device measurement, not an assertion of historical accuracy or universal compatibility', source_bundle=SOURCES[a.study], oracle_reference=None)
    if a.mode == 'check':
        print(json.dumps(metadata, indent=2))
        return
    if not a.results:
        p.error('--results is required')
    out = a.results.resolve()
    if out.exists() or not out.is_relative_to(ROOT / 'evaluation_outputs'):
        p.error('Use a fresh --results under evaluation_outputs/')
    out.mkdir(parents=True)
    (out / 'adapter.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    a.browser_zoom = 100
    a.page_query = 'stress=0'
    servers = module.start_servers(base, manifest['scenarios'])
    try:
        for row in manifest['scenarios'][:a.limit]:
            started = time.perf_counter()
            try:
                record = module.run_trial(a, row, out, a.mode)
            except Exception as exc:
                record = dict(index=row['index'], status='failed', error=f'{type(exc).__name__}: {exc}', wall_seconds=time.perf_counter() - started)
            record['provenance'] = metadata
            (out / f"{row['index']}.json").write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
            print(row['index'], record['status'], record.get('error', ''), flush=True)
            if row != manifest['scenarios'][:a.limit][-1]:
                time.sleep(a.gap)
    finally:
        for server in servers:
            server.shutdown()
            server.server_close()
if __name__ == '__main__':
    main()
