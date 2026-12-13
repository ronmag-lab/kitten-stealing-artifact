"""User-requested rendered diagnostics on frozen real-Gutenberg views.

Never starts timing. Labels remain outside the browser; only scroll positions
enter setup. Reads fixed output tiles in full-viewport PNGs, not source crops.
Results must never train kernels or select thresholds/models.
"""
import argparse
import io
import json
from pathlib import Path
import sys
import time
import traceback
from urllib.parse import quote


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--workspace', type=Path, required=True)
    p.add_argument('--labels', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--indices', default='')
    p.add_argument('--reference-results', type=Path, action='append', default=[])
    a = p.parse_args()
    root = a.root.resolve()
    sys.path.insert(0, str(root))
    from common import load, save, sha, serve, ready, gpu, capture_full
    from pipeline import browser, display_gate, victim, URL, paint
    from font_profiles import check
    from timing_support import settled
    from book_plan import GEOMETRY, truth_at
    from PIL import Image
    import numpy as np
    a.chrome = root / 'browser159/chrome-linux64/chrome'
    a.driver = root / 'browser159/chromedriver-linux64/chromedriver'
    a.expected_dpr = 1.25
    a.window_x, a.window_y, a.port = None, 0, 8895
    prepared = load(a.workspace / 'PREPARED.json')
    check(prepared['font_profile'])
    identities = [(a.workspace / 'fit/candidate_model/specs.json', 'specs_sha256'),
                  (a.workspace / 'fit/candidate_model/thresholds.json', 'thresholds_sha256'),
                  (a.workspace / 'web/cnn-times.html', 'cnn_sha256')]
    if any(sha(path) != prepared[key] for path, key in identities):
        raise RuntimeError('Frozen bank changed')
    wrapper_path = Path(__file__).with_name('SEVEN_STRIPE_COMPILED_READOUT.xml')
    wrapper = wrapper_path.read_text()
    proof = load(wrapper_path.with_name('SEVEN_STRIPE_IDENTITY_PROOF.json'))
    if proof['actual_cnn_sha256'] != prepared['cnn_sha256'] or proof['wrapper_sha256'] != sha(wrapper_path):
        raise RuntimeError('Readout wrapper belongs to another compiled bank')
    references = {}
    for prior in a.reference_results:
        if load(prior / 'FROZEN_PREPARED.json')['cnn_sha256'] != prepared['cnn_sha256']:
            raise RuntimeError('Sequential reference uses a different compiled bank')
        for row in load(prior / 'LEDGER.json'):
            references[row['index']] = row
    document = load(a.labels)
    cases = document['cases']
    if a.indices:
        wanted = {int(x) for x in a.indices.split(',')}
        cases = [c for c in cases if c['index'] in wanted]
    a.out.mkdir(parents=True, exist_ok=False)
    import shutil
    shutil.copy2(__file__, a.out / 'HARNESS.py')
    save(a.out / 'HARNESS_META.json', dict(script_sha256=sha(Path(__file__)),
         initial_settle_ms=500, complementary_settle_ms=1000,
         mode='Exact compiled seven-stripe filter readout; never calls startExperiment'))
    save(a.out / 'EXTERNAL_LABELS.json', document)
    save(a.out / 'FROZEN_PREPARED.json', prepared)
    save(a.out / 'READOUT_IDENTITY_PROOF.json', proof)
    codes = {w: int(c) for c, w in load(root / 'codebook.json').items()}
    records = []
    with serve(a.workspace / 'web', a.port):
        for case in cases:
            folder = a.out / ('case_%04d' % case['index'])
            folder.mkdir()
            driver = None
            start = time.monotonic()
            record = dict(index=case['index'], status='RUNNING', diagnostic_only=True,
                          timing_started=False, labels_passed_to_page=False,
                          source='Actual public Gutenberg; full 600x800 physical source')
            try:
                if not case['eligible']:
                    raise RuntimeError('Unresolved text-only view; retained')
                driver = browser(a, folder / 'downloads')
                bounds = driver.execute_cdp_cmd('Browser.getWindowForTarget', {})
                if bounds['bounds']['windowState'] == 'minimized':
                    driver.execute_cdp_cmd('Browser.setWindowBounds', {'windowId': bounds['windowId'], 'bounds': {'windowState': 'normal'}})
                    driver.maximize_window()
                driver.execute_cdp_cmd('Page.bringToFront', {})
                record['gpu_before'] = gpu(driver)
                if record['gpu_before']['featureStatus'].get('gpu_compositing') != 'enabled':
                    raise RuntimeError('Hardware compositing required')
                driver.get(f'http://127.0.0.1:{a.port}/index.html?model=times&frameNumber=0&oracle=1&victim=' + quote(URL, safe=''))
                ready(driver, timeout=180)
                bounds = driver.execute_cdp_cmd('Browser.getWindowForTarget', {})
                if bounds['bounds']['windowState'] == 'minimized':
                    driver.execute_cdp_cmd('Browser.setWindowBounds', {'windowId': bounds['windowId'], 'bounds': {'windowState': 'normal'}})
                    driver.maximize_window()
                driver.execute_cdp_cmd('Page.bringToFront', {})
                record['display'] = display_gate(driver, a.expected_dpr, timing=True)
                record['isolation'] = driver.execute_script("const f=document.getElementById('cnn-frame').contentDocument.querySelector('iframe.ti');let blocked=false;try{void f.contentWindow.location.href}catch(e){blocked=e.name==='SecurityError'}return {blocked,documentBlocked:f.contentDocument===null,url:f.src}")
                if not record['isolation']['blocked'] or not record['isolation']['documentBlocked']:
                    raise RuntimeError('Cross-origin isolation failed')
                settled(driver, 'await releaseSignalSnapshot();')
                driver.execute_script("document.getElementById('parent-amplifier').style.display='none'")
                driver.switch_to.frame(driver.find_element('id', 'cnn-frame'))
                driver.execute_script("document.getElementById('lyr').style.display='none'")
                victim(driver, detector=True)
                health = driver.execute_script('return {title:document.title,chapters:document.querySelectorAll(".chapter").length,body_start:document.body.innerText.slice(0,250),readyState:document.readyState}')
                record['source_health'] = health
                if not health['chapters']:
                    raise RuntimeError('NETWORK_OR_CONTENT_ERROR: Gutenberg chapters absent; ' + health['body_start'])
                source = driver.execute_script('scrollTo(0,arguments[0]);return {y:scrollY,url:location.href,dpr:devicePixelRatio,viewport:[innerWidth,innerHeight]}', case['scroll_y'])
                record['source_setup_observed'] = source
                record['source_computed_style'] = driver.execute_script('return {body:getComputedStyle(document.body).font,root:getComputedStyle(document.documentElement).font,bodyWidth:getComputedStyle(document.body).width,zoom:getComputedStyle(document.documentElement).zoom}')
                if (source['url'] != URL or source['viewport'] != [600, 800] or source['dpr'] != 1
                        or abs(source['y'] - case['scroll_y']) > 1):
                    raise RuntimeError('Actual source URL/geometry/position differs from external plan')
                geometry = driver.execute_script(GEOMETRY, list(codes))
                truth = truth_at(geometry, source['y'], codes)
                record['source_before_diagnostic'] = source
                record['live_text_layout_truth'] = truth
                if not truth['unique_word_decodable'] or truth['or_code'] != case['expected_code']:
                    raise RuntimeError('Live text/layout no longer agrees with preselected external view')
                driver.switch_to.default_content()
                driver.switch_to.frame(driver.find_element('id', 'cnn-frame'))
                driver.execute_script("const dpr=devicePixelRatio;const xml=arguments[0].replace(/\\$\\{([^}]+)\\}/g,(_,v)=>String(Function('dpr','return '+v)(dpr)));document.querySelector('#svg-defs-container svg defs').insertAdjacentHTML('beforeend',xml);document.getElementById('amp').style.display='none';layer.style.display='block';layer.style.backdropFilter='url(#diagnostic_seven_compiled_bits)';layer.style.webkitBackdropFilter='url(#diagnostic_seven_compiled_bits)'", wrapper)
                driver.switch_to.default_content()
                driver.execute_script("document.getElementById('parent-amplifier').style.display='none'")
                settled(driver, 'await new Promise(r=>setTimeout(r,500));')
                paint(driver)
                display_gate(driver, a.expected_dpr, timing=True)
                raw = capture_full(driver)
                path = folder / 'seven_compiled_bits_full_viewport.png'
                path.write_bytes(raw)
                canvas = np.asarray(Image.open(io.BytesIO(raw)).convert('RGB'))
                observed = []
                bands = proof['bands_physical']
                for bit in range(7):
                    y = (bands[bit] + bands[bit + 1]) // 2
                    sample = canvas[y-8:y+8, 292:308]
                    value = 0 if np.all(sample == 0) else 1 if np.all(sample == 255) else None
                    observed.append(dict(bit=bit,value=value,output_sample_physical=[292,y-8,308,y+8],min=int(sample.min()),max=int(sample.max()),png_sha256=sha(path)))
                record['observations'] = observed
                record['readout_mode'] = 'Seven exact compiled bit branches, unchanged full SourceGraphic, masks only completed outputs, single full screenshot'
                if case['index'] in references:
                    reference = references[case['index']]
                    agrees = [o['value'] for o in observed] == reference.get('bits_lsb_first')
                    record['sequential_reference_agreement'] = agrees
                    record['sequential_reference_bits'] = reference.get('bits_lsb_first')
                    if not agrees:
                        raise RuntimeError('STRIPE_READOUT_VALIDATION_MISMATCH: differs from same-bank sequential compiled filters')
                save(folder / 'partial.json', record)
                record['gpu_after'] = gpu(driver)
                before, after = record['gpu_before']['auxAttributes'], record['gpu_after']['auxAttributes']
                if before.get('processCrashCount') != after.get('processCrashCount') or before.get('skiaBackendType') != after.get('skiaBackendType'):
                    raise RuntimeError('GPU reset/backend changed; diagnostic retained as invalid')
                if any(sha(path) != prepared[key] for path, key in identities):
                    raise RuntimeError('Frozen bank changed during diagnostic')
                bits = [o['value'] for o in observed]
                expected = [(case['expected_code'] >> b) & 1 for b in range(7)]
                record.update(bits_lsb_first=bits, expected_bits=expected,
                              expected_code=case['expected_code'], expected_word=case['expected_word'],
                              observed_code=None if None in bits else sum(v << b for b, v in enumerate(bits)))
                record['status'] = 'UNKNOWN' if None in bits else 'CORRECT' if bits == expected else 'WRONG'
            except BaseException as error:
                record.update(status='ERROR', error=str(error), traceback=traceback.format_exc())
            finally:
                record['wall_seconds'] = time.monotonic() - start
                save(folder / 'report.json', record)
                if driver:
                    try:
                        driver.quit()
                    except Exception:
                        pass
            records.append(record)
            save(a.out / 'LEDGER.json', records)
            summary = dict(scope='User-requested rendered diagnostics only; not timing accuracy',
                           attempted=len(records), requested=len(cases),
                           counts={s: sum(r['status'] == s for r in records) for s in ['CORRECT', 'WRONG', 'UNKNOWN', 'ERROR']},
                           model_unchanged=True, thresholds_unchanged=True,
                           original100_unchanged=True, records_used_for_training=False,
                           complete=len(records) == len(cases))
            save(a.out / 'SUMMARY.json', summary)
            print('ACTUAL_PAGE', case['index'], case.get('validation_word'), record['status'], record.get('bits_lsb_first'), record.get('error'), flush=True)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
