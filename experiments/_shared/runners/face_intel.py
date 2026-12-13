"""Standalone frozen-face E2E runner; requires Selenium, Pillow and numpy only."""
import argparse
import functools
import hashlib
import http.server
import io
import json
import platform
import statistics
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit
from face_assets import asset, verify_common

BASE = Path(__file__).resolve().parents[3] / 'experiments/09_face_dvfs_intel/source'




def verify_bundle(base):
    verify_common()
    m = json.loads((base / 'manifest.json').read_text())
    s = m['scenarios']
    assert len(s) == 100 and sum(r['expected_match'] for r in s) == 50
    assert len({r['probe_export_name'] for r in s}) == 100
    for r in s:
        if not asset(base, 'victim/images/' + r['probe_export_name']).is_file():
            raise RuntimeError('missing probe image (extract the restricted-data archive): ' + r['probe_export_name'])
    return m


def start_servers(base, scenarios):
    class Victim(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            path = urlsplit(self.path).path
            try:
                if path.startswith('/frame/'):
                    index = int(path.removeprefix('/frame/'))
                    if not 0 <= index < len(scenarios):
                        self.send_error(404)
                        return
                    row = scenarios[index]
                    body = ('<!doctype html><style>html,body{margin:0;padding:0;background:#000}'
                        'img{display:block;width:178px;height:218px;image-rendering:pixelated}</style>'
                        f'<img src="/images/{row["probe_export_name"]}" width="178" height="218">').encode()
                    content_type = 'text/html'
                elif path.startswith('/images/') and Path(path).name in {r['probe_export_name'] for r in scenarios}:
                    body = asset(base, 'victim/images/' + Path(path).name).read_bytes()
                    content_type = 'image/png'
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header('Content-Type', content_type)
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (ValueError, IndexError, FileNotFoundError):
                self.send_error(404)

    class Attacker(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def translate_path(self, path):
            route=urlsplit(path).path
            parts=Path(route).parts
            if len(parts)==3 and parts[1]=='cnn' and Path(parts[2]).stem.isdecimal() and parts[2].endswith('.html'):
                return str(asset(base, 'attacker/cnn/' + parts[2]))
            return super().translate_path(path)
    a = http.server.ThreadingHTTPServer(('127.0.0.1', 8871),
        functools.partial(Attacker, directory=str(base / 'attacker')))
    try:
        v = http.server.ThreadingHTTPServer(('127.0.0.1', 8872), Victim)
    except Exception:
        a.server_close()
        raise
    for server in (a, v):
        threading.Thread(target=server.serve_forever, daemon=True).start()
    return a, v


def wait_value(driver, script, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = driver.execute_script(script)
        if result:
            return result
        time.sleep(0.5)
    raise TimeoutError('browser handshake/result timed out')


def isolation(driver):
    return driver.execute_script('''
      const f = document.querySelector('#cnn-frame').contentWindow;
      const victim = f.document.querySelector('iframe.ti');
      let docBlocked=false, locBlocked=false;
      try {docBlocked=victim.contentDocument===null;} catch(e) {docBlocked=e.name==='SecurityError';}
      try {void victim.contentWindow.location.href;} catch(e) {locBlocked=e.name==='SecurityError';}
      return {docBlocked,locBlocked,attacker:location.origin,victim:new URL(victim.src).origin};
    ''')


def tile(driver):
    # Privileged evaluator only. This function is never called by attack mode.
    import numpy as np
    from PIL import Image
    image = np.asarray(Image.open(io.BytesIO(driver.get_screenshot_as_png())).convert('RGB'))
    values = image[:200, :200].astype(float)
    mean = float(values.mean())
    std = float(values.reshape(-1, 3).std(axis=0).max())
    if std > 1 or not (mean <= 1 or mean >= 254):
        raise RuntimeError(f'non-binary/torn oracle tile mean={mean:.3f}, std={std:.3f}')
    return {'decision': int(mean >= 128), 'brightness': mean, 'std': std}


def wait_for_download(downloads, prefix, timeout):
    # CatsDogs waits on disk during timing, without executing browser scripts.
    deadline = time.monotonic() + timeout
    last_size = {}
    while time.monotonic() < deadline:
        matches = sorted(downloads.glob(prefix + '*.csv'))
        if matches and not list(downloads.glob(prefix + '*.crdownload')):
            path = matches[-1]
            size = path.stat().st_size
            if size > 0 and last_size.get(path.name) == size:
                return path
            last_size[path.name] = size
        time.sleep(3)
    raise TimeoutError('raw timing CSV was not downloaded')


def run_trial(args, row, results, mode):
    from selenium import webdriver
    from selenium.webdriver.chrome.options import Options
    downloads = (results / 'downloads' / str(row['index'])).resolve()
    downloads.mkdir(parents=True, exist_ok=True)
    options = Options()
    options.add_argument('--start-maximized')  # resolution-agnostic: fill the screen on any machine
    # Match the frozen CatsDogs launcher, including suppression of the banner.
    options.add_argument('--disable-session-crashed-bubble')
    options.add_argument('--disable-infobars')
    options.add_experimental_option('excludeSwitches', ['enable-automation'])
    options.add_argument(f'--window-position={args.window_x},{args.window_y}')
    if args.chrome:
        options.binary_location = str(args.chrome)
    options.add_experimental_option('prefs', {'download.default_directory': str(downloads),
        'download.prompt_for_download': False,
        'download.directory_upgrade': True,
        'safebrowsing.enabled': True,
        'profile.default_content_setting_values.automatic_downloads': 1})
    browser_zoom = getattr(args, 'browser_zoom', 100)
    if args.driver:
        from selenium.webdriver.chrome.service import Service
        driver = webdriver.Chrome(service=Service(str(args.driver)), options=options)
    else:
        driver = webdriver.Chrome(options=options)
    try:
        driver.maximize_window()  # resolution-agnostic fill after launch (keeps window foregrounded)
    except Exception:
        pass
    driver.execute_cdp_cmd('Browser.setDownloadBehavior', {'behavior':'allow','downloadPath':str(downloads)})
    started = time.perf_counter()
    record = {'index': row['index'], 'scenario_id': row['scenario_id'], 'mode': mode,
              'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'browser_launch_protocol': 'catsdogs-parity-v1',
              'browser_zoom_percent': browser_zoom,
              'expected_match': row['expected_match'], 'torch_dec': row['torch_dec']}
    try:
        driver.set_page_load_timeout(args.timeout)
        # GPU process metadata from the same running browser, not a different profile.
        import urllib.request
        address = driver.capabilities['goog:chromeOptions']['debuggerAddress']
        with urllib.request.urlopen(f'http://{address}/json/version', timeout=10) as response:
            browser_info = json.load(response)
        # Public Selenium devtools connection uses the browser target for SystemInfo.
        devtools, connection = driver.start_devtools()
        page_session = connection.session_id
        try:
            connection.session_id = None
            gpu = connection.execute(devtools.system_info.get_info())
        finally:
            connection.session_id = page_session
        gpu_info = gpu[0].to_json()
        feature = gpu_info.get('featureStatus', {}).get('gpu_compositing', '')
        record.update(chrome=driver.capabilities['browserVersion'], gpu=gpu_info,
                      browser_user_agent=browser_info.get('User-Agent'), os=platform.platform())
        if feature != 'enabled':
            raise RuntimeError(f'hardware GPU compositing not enabled: {feature}')
        if browser_zoom != 100:
            # Use Chrome's own settings API before opening the experiment.
            # A preference injected at startup is not sufficient on Chrome 151.
            driver.get('chrome://settings/appearance')
            before_dpr = driver.execute_script('return devicePixelRatio')
            driver.execute_async_script('''
              const done = arguments[arguments.length - 1];
              chrome.settingsPrivate.setDefaultZoom(arguments[0], () => done());
            ''', browser_zoom / 100)
            record['unzoomed_dpr'] = before_dpr
        suffix = '&oracle=1' if mode == 'oracle' else ''
        # Attack URL carries the DVFS page params that validated manually
        # (default stress=0; full 20s/10s window/settle baked into the page).
        query = '' if mode == 'oracle' or not args.page_query else ('&' + args.page_query)
        driver.get(f'http://127.0.0.1:8871/index.html?frameNumber={row["index"]}{suffix}{query}')
        status = driver.execute_script('return {dpr:devicePixelRatio,w:innerWidth,h:innerHeight,focused:document.hasFocus()};')
        record['display'] = status
        if browser_zoom != 100 and abs(status['dpr'] - before_dpr * browser_zoom / 100) > 0.01:
            raise RuntimeError('requested diagnostic browser zoom did not take effect')
        if not status['focused']:
            raise RuntimeError('Chrome must be foreground and focused')
        driver.execute_script("window.__focusLost=0; addEventListener('blur',()=>window.__focusLost++); document.addEventListener('visibilitychange',()=>{if(document.hidden)window.__focusLost++;});")
        wait_value(driver, 'return window.__ready === true;', args.timeout)
        proof = isolation(driver)
        record['isolation'] = proof
        if not (proof['docBlocked'] and proof['locBlocked'] and proof['attacker'] != proof['victim']):
            raise RuntimeError('cross-origin isolation proof failed')
        if mode == 'oracle':
            native = tile(driver)
            driver.execute_script("window.__flipped=false; addEventListener('message',e=>{if(e.source===document.querySelector('#cnn-frame').contentWindow && e.data?.type==='settled')window.__flipped=true;}); document.querySelector('#cnn-frame').contentWindow.postMessage({type:'setColor',state:'flipped'},location.origin);")
            wait_value(driver, 'return window.__flipped;', args.timeout)
            time.sleep(10)
            flipped = tile(driver)
            if flipped['decision'] != 1 - native['decision']:
                raise RuntimeError('flipped output is not complementary')
            record.update(native=native, flipped=flipped, svg_dec=native['decision'],
                          historical_svg_dec=row['historical_svg_dec'],
                          agrees_historical=native['decision'] == row['historical_svg_dec'])
        else:
            prefix = f'gpu_filter_backdrop_sparse_benchmark_frame{row["index"]}_rep0_'
            raw = wait_for_download(downloads, prefix, args.timeout)
            summary = wait_value(driver, 'return window.__e2eResult || null;', 10)
            record.update(summary=summary, raw_csv=str(raw.relative_to(results)),
                recovered_dec={'match': 1, 'nonmatch': 0}.get(summary['predicted']))
        record['focus_lost'] = driver.execute_script('return window.__focusLost;')
        # Focus matters only for the DVFS attack (background throttling corrupts it).
        # Oracle is a screenshot of the decision tile, unaffected by focus, so a
        # transient blur must not fail an otherwise-clean privileged read.
        if record['focus_lost'] and mode != 'oracle':
            raise RuntimeError('window lost focus during measurement')
        record['status'] = 'ok'
    except Exception as exc:
        record.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        try:
            record['browser_errors'] = driver.get_log('browser')
            record['attacker_after_failure'] = driver.execute_script("return {title:document.title,fatal:window.__fatal||null,result:window.__e2eResult||null,status:document.body.innerText.slice(-1500)}")
        except Exception as diagnostic_error:
            record['post_failure_diagnostic_error'] = str(diagnostic_error)

    finally:
        record['wall_seconds'] = time.perf_counter() - started
        driver.quit()
    return record









