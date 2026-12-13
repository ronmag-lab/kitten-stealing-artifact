"""Diagnose -> locally collect/fit -> compile DPR-aware pages -> direct RAF timing.

No rendered classifier oracle is required. Labels are external and are read only
for setup positions and, after acquisition, semantic scoring.
"""
import argparse
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback
ROOT = Path(__file__).resolve().parents[3] / 'experiments/07_wordsearch_gpu_zip/source/code'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'generation_project'))
from common import load, save, sha, serve, gpu, ready
from public_layout import victim, diagnose, make_plan, URL, VERSION
from text_browser import browser, display_gate
from timing_support import Sensors, replay, settled
from native_fonts import check as check_font




def labels(path):
    document = load(path)
    if document.get('viewport') != [600, 800]:
        raise RuntimeError('Labels must describe the canonical 600x800 source viewport')
    seen = set()
    codes = {w: int(c) for c, w in load(ROOT / 'codebook.json').items()}
    for case in document['cases']:
        if case['index'] in seen:
            raise RuntimeError('Duplicate label index')
        seen.add(case['index'])
        if not isinstance(case.get('scroll_y'), (int, float)) or case['scroll_y'] < 0:
            if case.get('eligible', True):
                raise RuntimeError('Missing/nonnegative source scroll_y')
        code = case.get('expected_code')
        if code is not None and (type(code) is not int or not 0 <= code <= 127):
            raise RuntimeError('Invalid external seven-bit code')
        word = case.get('expected_word')
        if word is not None and code is not None:
            if (0 if word == '' else codes.get(word)) != code:
                raise RuntimeError('External word/code mismatch')
    return document

def timing_case(args, workspace, case, out):
    out.mkdir(parents=True, exist_ok=False)
    downloads = out / 'downloads'
    downloads.mkdir()
    prepared = load(workspace / 'PREPARED.json')
    font = prepared['font_profile']
    check_font(font)
    if sha(workspace / 'fit/candidate_model/specs.json') != prepared['specs_sha256'] or sha(workspace / 'fit/candidate_model/thresholds.json') != prepared['thresholds_sha256'] or sha(workspace / 'web/cnn-times.html') != prepared['cnn_sha256']:
        raise RuntimeError('Prepared font/model/payload changed')
    record = dict(index=case['index'], original_page_id=case.get('original_page_id'), status='RUNNING', font_profile=font, identity=prepared, expected_labels_passed_to_page=False, oracle_required=False, source_setup='Privileged positioning only before timing; no victim access or screenshots during acquisition')
    driver = None
    sensor = Sensors(out / 'sensors.jsonl').start()
    start = time.monotonic()
    try:
        if not case.get('eligible', True):
            raise RuntimeError('Unresolved source mapping; retained in denominator. Supply corrected external/manual labels.')
        driver = browser(args, downloads)
        record['gpu_before'] = gpu(driver)
        if record['gpu_before']['featureStatus'].get('gpu_compositing') != 'enabled':
            raise RuntimeError('Hardware compositing required')
        driver.get(f'http://127.0.0.1:{args.port}/index.html?model=times&frameNumber=0&oracle=1&victim=' + __import__('urllib.parse', fromlist=['quote']).quote(URL, safe=''))
        ready(driver, timeout=180)
        record['display'] = display_gate(driver, args.expected_dpr, timing=True)
        record['isolation'] = driver.execute_script("const f=document.getElementById('cnn-frame').contentDocument.querySelector('iframe.ti');let blocked=false;try{void f.contentWindow.location.href}catch(e){blocked=e.name==='SecurityError'};return {blocked,documentBlocked:f.contentDocument===null,url:f.src}")
        if not record['isolation']['blocked'] or not record['isolation']['documentBlocked']:
            raise RuntimeError('Victim SOP isolation failed')
        settled(driver, 'await releaseSignalSnapshot();')
        driver.execute_script("document.getElementById('parent-amplifier').style.display='none'")
        driver.switch_to.frame(driver.find_element('id', 'cnn-frame'))
        driver.execute_script("document.getElementById('lyr').style.display='none'")
        victim(driver, detector=True)
        source = driver.execute_script('scrollTo(0,arguments[0]);return {y:scrollY,url:location.href,dpr:devicePixelRatio,viewport:[innerWidth,innerHeight],font:getComputedStyle(document.body).font}', case['scroll_y'])
        if abs(source['y'] - case['scroll_y']) > 1 or source['viewport'] != [600, 800] or abs(source['dpr'] - 1) > 1e-06 or (source['url'].split('#')[0] != URL.split('#')[0]):
            raise RuntimeError('Actual source geometry/scroll/URL differs from external plan')
        record['source_before_timing'] = source
        print('SOURCE_VIEW', case['index'], 'original_page_id', case.get('original_page_id'), 'actual_scroll_y', source['y'], 'native_dpr', args.expected_dpr, flush=True)
        driver.switch_to.default_content()
        driver.switch_to.frame(driver.find_element('id', 'cnn-frame'))
        driver.execute_script("document.getElementById('lyr').style.display='block'")
        driver.switch_to.default_content()
        driver.execute_script("document.getElementById('parent-amplifier').style.display='block';const p=document.getElementById('active-profile');if(p)p.textContent=arguments[0];const s=document.getElementById('profile-choice');if(s){s.disabled=true;if(s.selectedOptions[0])s.selectedOptions[0].textContent='Local model: '+arguments[0];}", font['family'])
        settled(driver, 'await selectBit(0);')
        display_gate(driver, args.expected_dpr, timing=True)
        driver.execute_script("window.__focusLost=0;addEventListener('blur',()=>window.__focusLost++);document.addEventListener('visibilitychange',()=>{if(document.hidden)window.__focusLost++});backdropProbe.style.display='block';startExperiment('Public-site fixed snapshot method');")
        deadline = time.monotonic() + args.timeout
        while time.monotonic() < deadline:
            if len(list(downloads.glob('*.csv'))) == 7 and (not list(downloads.glob('*.crdownload'))):
                break
            time.sleep(0.25)
        else:
            raise TimeoutError('Timing acquisition timeout; partial CSVs retained')
        ready(driver, 'return !!window.__wordsearchResult', timeout=15)
        result = driver.execute_script('return window.__wordsearchResult')
        record['result'] = result
        record['raw_csv_audit'] = replay(downloads, result)
        if [r['bit'] for r in result.get('summaries', [])] != list(range(7)):
            raise RuntimeError('Incomplete seven-bit result')
        record['focus_lost'] = driver.execute_script('return window.__focusLost')
        if record['focus_lost'] or not driver.execute_script('return document.hasFocus() && document.visibilityState==="visible"'):
            raise RuntimeError('Timing lost foreground focus')
        record['gpu_after'] = gpu(driver)
        before = record['gpu_before']['auxAttributes']
        after = record['gpu_after']['auxAttributes']
        if before.get('processCrashCount') != after.get('processCrashCount') or before.get('skiaBackendType') != after.get('skiaBackendType'):
            raise RuntimeError('GPU reset/backend changed during timing')
        bits = result['bits_lsb_first']
        expected = case.get('expected_code')
        if len(bits) != 7:
            raise RuntimeError('Incomplete seven-bit vector')
        replayed_bits = [1 if r['replayed']['predicted'] == 'one' else 0 if r['replayed']['predicted'] == 'zero' else None for r in record['raw_csv_audit']]
        if bits != replayed_bits:
            raise RuntimeError('Top-level result differs from independent raw CSV bits')
        victim(driver, detector=True)
        source_after = driver.execute_script('return {y:scrollY,url:location.href,dpr:devicePixelRatio,viewport:[innerWidth,innerHeight],font:getComputedStyle(document.body).font}')
        driver.switch_to.default_content()
        record['source_after_timing'] = source_after
        if abs(source_after['y'] - source['y']) > 1 or source_after['url'] != source['url'] or source_after['viewport'] != source['viewport'] or (abs(source_after['dpr'] - source['dpr']) > 1e-06) or (source_after['font'] != source['font']):
            raise RuntimeError('Source changed during timing; acquisition retained as invalid')
        record.update(expected_code=expected, expected_word=case.get('expected_word'), expected_bits=None if expected is None else [expected >> b & 1 for b in range(7)])
        if any((type(b) is not int or b not in [0, 1] for b in bits)):
            record['status'] = 'UNKNOWN'
        elif expected is None:
            record['status'] = 'MEASURED_UNLABELLED'
        else:
            record['status'] = 'CORRECT' if bits == record['expected_bits'] else 'WRONG'
    except BaseException as error:
        record.update(status='ERROR', error=str(error), traceback=traceback.format_exc())
        if driver:
            try:
                record['browser_errors_after_failure'] = driver.get_log('browser')
                record['attacker_after_failure'] = driver.execute_script('return {fatal:window.__fatal||null,focus:document.hasFocus(),focus_lost:window.__focusLost,visibility:document.visibilityState,title:document.title,result:window.__wordsearchResult||null,last_bit:window.__e2eResult||null,status:document.body.innerText.slice(-2000)}')
            except Exception as diagnostic_error:
                record['post_failure_diagnostic_error'] = str(diagnostic_error)
    finally:
        record['total_wall_seconds'] = time.monotonic() - start
        sensor.stop()
        save(out / 'report.json', record)
        if driver:
            try:
                driver.quit()
            except Exception:
                pass
    return record

def timing(args, workspace, label_file):
    external = labels(label_file)
    cases = external['cases']
    if external.get('font_profile') and external['font_profile'] != load(workspace / 'PREPARED.json')['font_profile']:
        raise RuntimeError('Labels positioned for a different font; remap or provide current manual labels')
    if args.indices:
        wanted = {int(x) for x in args.indices.split(',')}
        cases = [c for c in cases if c['index'] in wanted]
        if {c['index'] for c in cases} != wanted:
            raise RuntimeError('Requested indices missing from labels')
    out = args.results.resolve() if args.results else workspace / ('timing_' + time.strftime('%Y%m%d_%H%M%S'))
    out.mkdir(parents=True, exist_ok=False)
    save(out / 'EXTERNAL_LABELS.json', external)
    save(out / 'TIMING_SETTINGS.json', load(ROOT / 'TIMING_SETTINGS.json'))
    records = []
    with serve(workspace / 'web', args.port):
        for case_offset, case in enumerate(cases):
            record = timing_case(args, workspace, case, out / f"case_{case['index']:03}")
            records.append(record)
            save(out / 'LEDGER.json', records)
            print('TIMING', case['index'], record['status'], flush=True)
            if case_offset+1 < len(cases):
                time.sleep(120)  # Original inter-view idle interval; never part of a per-view measurement.
    summary = dict(status='COMPLETE', attempted=len(records), population_requested=len(cases), original_bank_size=100, correct=sum((r['status'] == 'CORRECT' for r in records)), wrong=sum((r['status'] == 'WRONG' for r in records)), unknown=sum((r['status'] == 'UNKNOWN' for r in records)), errors=sum((r['status'] == 'ERROR' for r in records)), unlabelled=sum((r['status'] == 'MEASURED_UNLABELLED' for r in records)), metric='End-to-end semantic code recovery against external labels; detector and timing errors are not separately identified without a local oracle', oracle_required=False, raw_csv_replayed=all((len(r.get('raw_csv_audit', [])) == 7 for r in records)), native_dpr=args.expected_dpr)
    save(out / 'SUMMARY.json', summary)
    print(json.dumps(summary, indent=2))
    return summary


