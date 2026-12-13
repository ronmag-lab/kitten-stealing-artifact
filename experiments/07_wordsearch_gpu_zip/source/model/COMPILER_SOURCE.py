"""Align missing shifted SVG block samples with the CPU's existing zero padding.

No model, threshold, source geometry, source pixels, gain, backend, or timing
parameter changes. Synthetic font-only testing established the discrepancy.
"""
import argparse
import difflib
import hashlib
import json
from pathlib import Path
import re
import shutil


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--synthetic-proof', type=Path, required=True)
    a = p.parse_args()
    proof = json.loads(a.synthetic_proof.read_text())
    if not (proof['expected_code'] == proof['cpu_code'] == proof['browser_code'] == 62):
        raise RuntimeError('Mandatory mentioning synthetic proof failed')
    if a.out.exists():
        raise RuntimeError('Fresh runtime output required')
    shutil.copytree(a.baseline, a.out)
    page = a.out / 'web/cnn-times.html'
    original = page.read_text()
    compiled, filters = re.subn(
        r'(<filter id="bit_[0-6]"[^>]*>)',
        lambda m: m.group(1) + '<feFlood flood-color="black" flood-opacity="1" '
        'x="${0/dpr}" y="${0/dpr}" width="${600/dpr}" height="${800/dpr}" '
        'result="kernel_zero_padding"/>', original)
    def pad(match):
        name = match.group(1)
        transparent = name + '_transparent_shift'
        shifted = match.group(0).replace('result="' + name + '"', 'result="' + transparent + '"')
        return (shifted + '<feComposite in="' + transparent + '" in2="kernel_zero_padding" '
                'operator="over" x="${0/dpr}" y="${0/dpr}" width="${600/dpr}" '
                'height="${800/dpr}" result="' + name + '"/>')
    compiled, aligned = re.subn(r'<feOffset\b[^>]*result="(a_[0-9]+_[0-9]+)"[^>]*/>', pad, compiled)
    if filters != 7 or aligned != 795:
        raise RuntimeError('Unexpected detector graph; inspect instead of guessing')
    if re.findall(r'<feConvolveMatrix\b[^>]*/>', original) != re.findall(r'<feConvolveMatrix\b[^>]*/>', compiled):
        raise RuntimeError('Convolutions changed')
    original_thresholds = re.findall(r'<feColorMatrix\b[^>]*result="word_hit_[^"]+"[^>]*/>', original)
    if original_thresholds != re.findall(r'<feColorMatrix\b[^>]*result="word_hit_[^"]+"[^>]*/>', compiled):
        raise RuntimeError('Threshold matrices changed')
    page.write_text(compiled, newline='\n')
    for name in ['index.html', 'pulse-decoder.js', 'control.html', 'control-source.html']:
        if sha(a.baseline / 'web' / name) != sha(a.out / 'web' / name):
            raise RuntimeError('Imported timing shell/decoder changed')
    for name in ['specs.json', 'thresholds.json']:
        if sha(a.baseline / 'fit/candidate_model' / name) != sha(a.out / 'fit/candidate_model' / name):
            raise RuntimeError('Frozen bank changed')
    provenance = dict(
        status='ZERO_PADDING_FIXED_NEW_FONT_BANK_RENDERING_UNVERIFIED',
        baseline=str(a.baseline.resolve()), before_cnn_sha256=sha(a.baseline / 'web/cnn-times.html'),
        after_cnn_sha256=sha(page), compiler_source_sha256=sha(Path(__file__)),
        synthetic_proof_sha256=sha(a.synthetic_proof), synthetic_proof_scope='Reference-bank implementation regression; new bank still requires mentioning smoke', filters=filters, padded_alignments=aligned,
        reason='Transparent aligned samples were ignored by SVG darken alpha compositing; CPU minimum requires zero-valued missing samples',
        change='Composite shifted block responses over opaque zero across the unchanged full600x800 output domain',
        kernels_changed=False, thresholds_changed=False, source_input_crop=False,
        source_font_style_changed=False, architecture_changed=False, gain_changed=False,
        timing_shell_changed=False, decoder_changed=False, book_data_used_to_fit_or_select=False)
    (a.out / 'ZERO_PADDING_FIX.json').write_text(json.dumps(provenance, indent=2) + '\n')
    (a.out / 'DETECTOR_COMPILER.diff').write_text(''.join(difflib.unified_diff(
        original.splitlines(True), compiled.splitlines(True), fromfile='baseline/cnn-times.html',
        tofile='zero_padding/cnn-times.html')))
    shutil.copy2(__file__, a.out / 'COMPILER_SOURCE.py')
    prepared = json.loads((a.out / 'PREPARED.json').read_text())
    prepared.update(status=provenance['status'], cnn_sha256=sha(page),
                    detector_implementation_fix_sha256=sha(a.out / 'ZERO_PADDING_FIX.json'))
    (a.out / 'PREPARED.json').write_text(json.dumps(prepared, indent=2) + '\n')
    print(json.dumps(provenance, indent=2))


if __name__ == '__main__':
    main()
