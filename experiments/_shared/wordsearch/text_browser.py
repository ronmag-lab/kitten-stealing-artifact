"""Native installed-Chrome launcher for the public-site text protocol."""
import json
import platform

def browser(args, downloads):
    from selenium import webdriver
    from selenium.webdriver.chrome.options import Options
    from selenium.webdriver.chrome.service import Service
    options=Options()
    if args.chrome:options.binary_location=str(args.chrome)
    options.add_argument('--start-maximized')
    if args.window_x is not None:
        options.add_argument(f'--window-position={args.window_x},{args.window_y}')
    options.add_experimental_option('excludeSwitches',['enable-automation'])
    downloads.mkdir(parents=True,exist_ok=True)
    options.add_experimental_option('prefs',{'download.default_directory':str(downloads.resolve()),
        'download.prompt_for_download':False,'profile.default_content_setting_values.automatic_downloads':1})
    driver=webdriver.Chrome(service=Service(str(args.driver)),options=options) if args.driver else webdriver.Chrome(options=options)
    driver.execute_cdp_cmd('Browser.setDownloadBehavior',{'behavior':'allow','downloadPath':str(downloads.resolve())})
    if args.window_x is not None:driver.set_window_position(args.window_x,args.window_y)
    driver.maximize_window();driver.set_script_timeout(180)
    record=dict(chrome=driver.capabilities['browserVersion'],os=platform.platform(),
        display=driver.execute_script('return {dpr:devicePixelRatio,w:innerWidth,h:innerHeight,focused:document.hasFocus()}'))
    (downloads.parent/'BROWSER_ENVIRONMENT.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    return driver

def display_gate(driver, expected=None, timing=False):
    d=driver.execute_script('return {dpr:devicePixelRatio,w:innerWidth,h:innerHeight,focused:document.hasFocus(),visibility:document.visibilityState}')
    width=1240 if timing else 600
    if d['w']*d['dpr']<width or d['h']*d['dpr']<800:
        raise RuntimeError('Physical source/probe coverage is clipped: '+str(d))
    if not d['focused'] or d['visibility']!='visible':
        raise RuntimeError('Timing requires a visible foreground page')
    return d
