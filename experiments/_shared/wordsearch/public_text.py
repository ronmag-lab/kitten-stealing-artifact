"""Public-Gutenberg seven-bit acquisition with a matching supplied font model."""
from __future__ import annotations
import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
CODE = ROOT / 'experiments/07_wordsearch_gpu_zip/source/code'
LINUX_MODEL = ROOT / 'experiments/07_wordsearch_gpu_zip/source/model'
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(CODE), str(CODE / 'generation_project')]
from common import load, save, sha, serve
from font_profiles import identity
import public_layout as layout
import public_runtime as runtime

def bank_for_profile(profile):
    windows = CODE / 'reference/windows_times_model'
    if profile['family'] == identity(load(windows / 'FONT_PROFILE.json'))['family']:
        return windows
    if profile['family'] == identity(load(LINUX_MODEL / 'PREPARED.json')['font_profile'])['family']:
        return LINUX_MODEL / 'fit/candidate_model'
    raise RuntimeError('No supplied model matches the actual source font family; prepare a calibrated bank for that family')

def zero_padding(defs):
    defs, count = re.subn('(<filter id="bit_[0-6]"[^>]*>)', lambda m: m.group(1) + '<feFlood flood-color="black" flood-opacity="1" x="${0/dpr}" y="${0/dpr}" width="${600/dpr}" height="${800/dpr}" result="kernel_zero_padding"/>', defs)
    if count != 7:
        raise RuntimeError('Expected seven compiled bit filters')
    before = re.findall('<feConvolveMatrix\\b[^>]*/>', defs)

    def pad(match):
        name = match.group(1)
        shift = name + '_transparent_shift'
        return match.group(0).replace('result="' + name + '"', 'result="' + shift + '"') + ('<feComposite in="' + shift + '" in2="kernel_zero_padding" operator="over" x="${0/dpr}" y="${0/dpr}" width="${600/dpr}" height="${800/dpr}" result="' + name + '"/>')
    result, count = re.subn('<feOffset\\b[^>]*result="(a_[0-9]+_[0-9]+)"[^>]*/>', pad, defs)
    if count == 0 or before != re.findall('<feConvolveMatrix\\b[^>]*/>', result):
        raise RuntimeError('Zero-padding transform changed convolution coefficients')
    return result

def prepare_workspace(args):
    workspace = args.workspace.resolve()
    if workspace.exists():
        raise RuntimeError('Choose a fresh --workspace')
    workspace.mkdir(parents=True)
    diagnosis = layout.diagnose(args, workspace / 'diagnosis')
    profile = identity(diagnosis['font_profile'])
    bank = bank_for_profile(profile)
    if bank == LINUX_MODEL / 'fit/candidate_model':
        shutil.copytree(LINUX_MODEL / 'web', workspace / 'web')
    else:
        from vendor.svg_core import combined_stripes_filter
        from vendor.dpr_core import dpr_filter
        specs = load(bank / 'specs.json')
        thresholds = load(bank / 'thresholds.json')['thresholds']
        codes = load(CODE / 'codebook.json')
        if set(specs) != set(thresholds) or set(specs) != set(codes.values()):
            raise RuntimeError('Incomplete supplied font bank')
        defs = '\n'.join((dpr_filter(combined_stripes_filter([[w for c, w in codes.items() if int(c) & 1 << bit]], specs, thresholds, filter_id='bit_' + str(bit), flood_mode='axis_max')) for bit in range(7)))
        defs = zero_padding(defs)
        shutil.copytree(LINUX_MODEL / 'web', workspace / 'web')
        page = (workspace / 'web/cnn-times.html').read_text(encoding='utf-8')
        start = page.index('<defs><filter id="bit_0"') + len('<defs>')
        end = page.index('<filter id="amplify-pipeline"', start)
        (workspace / 'web/cnn-times.html').write_text(page[:start] + defs + page[end:], encoding='utf-8')
    model = workspace / 'fit/candidate_model'
    shutil.copytree(bank, model)
    trained = identity(load(bank / 'FONT_PROFILE.json')) if (bank / 'FONT_PROFILE.json').exists() else identity(load(LINUX_MODEL / 'PREPARED.json')['font_profile'])
    prepared = dict(status='SUPPLIED_MODEL_CURRENT_FONT', font_profile=profile, training_font_profile=trained, same_font_file_as_training=profile == trained, calibration_scope='Calibration belongs to the original font file; a different local font file is a new execution environment, not recalibration or historical accuracy reproduction', specs_sha256=sha(model / 'specs.json'), thresholds_sha256=sha(model / 'thresholds.json'), cnn_sha256=sha(workspace / 'web/cnn-times.html'), model_source=bank.relative_to(ROOT).as_posix(), oracle_required=False)
    save(workspace / 'PREPARED.json', prepared)
    layout.make_plan(args, diagnosis, workspace / 'labels')
    protocol = dict(protocol='public-Gutenberg reference snapshot', changes='Supplied bank selected by actual font identity; no threshold/kernel fitting or outcome selection', shell_sha256={n: sha(workspace / 'web' / n) for n in ['index.html', 'pulse-decoder.js', 'control.html', 'control-source.html']}, settings=load(CODE / 'TIMING_SETTINGS.json'), font_profile=profile)
    for name, value in protocol['shell_sha256'].items():
        if value != sha(LINUX_MODEL / 'web' / name):
            raise RuntimeError('Timing shell/decoder changed')
    save(workspace / 'PROTOCOL.json', protocol)
    return workspace

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workspace', type=Path, required=True)
    p.add_argument('--results', type=Path, required=True)
    p.add_argument('--indices', default='')
    p.add_argument('--chrome', type=Path)
    p.add_argument('--driver', type=Path)
    p.add_argument('--window-x', type=int)
    p.add_argument('--window-y', type=int, default=0)
    p.add_argument('--port', type=int, default=8895)
    p.add_argument('--timeout', type=float, default=1800)
    a = p.parse_args()
    a.expected_dpr = None
    for path in [a.workspace, a.results]:
        if not path.resolve().is_relative_to(ROOT / 'evaluation_outputs') or path.exists():
            p.error('Use fresh workspace/results under evaluation_outputs/')
    workspace = prepare_workspace(a)
    runtime.timing(a, workspace, workspace / 'labels/LABELS.json')
if __name__ == '__main__':
    main()
