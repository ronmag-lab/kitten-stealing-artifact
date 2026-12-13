"""Shared local experiment plumbing. No DPR emulation or rendering overrides."""
import functools
import base64
import hashlib
import http.server
import json
import threading
import time
from contextlib import contextmanager
from pathlib import Path

BASE=Path(__file__).resolve().parent
PROFILES=['times','liberation']


def load(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def save(path,value):Path(path).write_text(json.dumps(value,indent=2),encoding='utf-8',newline='\n')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def capture_full(driver):
    """Full visible viewport via Page CDP; no clip, emulation or geometry change."""
    result=driver.execute_cdp_cmd('Page.captureScreenshot',dict(format='png',fromSurface=True,captureBeyondViewport=False))
    return base64.b64decode(result['data'])


@contextmanager
def serve(directory,port,host='127.0.0.1'):
    class Handler(http.server.SimpleHTTPRequestHandler):
        def log_message(self,*args):pass
        def end_headers(self):
            self.send_header('Cache-Control','no-store')
            super().end_headers()
    server=http.server.ThreadingHTTPServer((host,port),functools.partial(Handler,directory=str(Path(directory).resolve())))
    threading.Thread(target=server.serve_forever,daemon=True).start()
    try:yield server
    finally:server.shutdown();server.server_close()


def ready(driver,script='return window.__ready === true',timeout=120):
    end=time.monotonic()+timeout
    while time.monotonic()<end:
        error=driver.execute_script('return window.__fatal || null')
        if error:raise RuntimeError(error)
        value=driver.execute_script(script)
        if value:return value
        time.sleep(.1)
    raise TimeoutError('Readiness timeout')


def gpu(driver):
    devtools,connection=driver.start_devtools();session=connection.session_id
    try:
        connection.session_id=None
        return connection.execute(devtools.system_info.get_info())[0].to_json()
    finally:connection.session_id=session


def browser(args,generation=False):
    from selenium import webdriver
    from selenium.webdriver.chrome.options import Options
    options=Options()
    if generation:
        options.add_argument(f'--window-position={args.window_x},{args.window_y}')
        options.add_argument('--start-maximized')
    else:
        options.add_argument('--start-maximized')
        # UI only: retain normal Chrome tabs/address bar, without the automation
        # infobar consuming part of the fixed device-pixel source surface.
        options.add_experimental_option('excludeSwitches',['enable-automation'])
    if args.chrome:options.binary_location=str(args.chrome)
    if getattr(args,'downloads',None):
        options.add_experimental_option('prefs',{'download.default_directory':str(args.downloads.resolve()),
            'download.prompt_for_download':False,'profile.default_content_setting_values.automatic_downloads':1})
    if args.driver:
        from selenium.webdriver.chrome.service import Service
        driver=webdriver.Chrome(service=Service(str(args.driver)),options=options)
    else:driver=webdriver.Chrome(options=options)
    if generation:
        driver.set_window_position(args.window_x,args.window_y)
        driver.maximize_window()
    return driver
