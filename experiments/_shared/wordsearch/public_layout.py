"""Native browser, actual rendered-font diagnosis, and text-only layout planning."""
import json
import os
from pathlib import Path
import platform
import subprocess
import time
from urllib.request import urlopen
import websocket
from common import load, save, sha, serve, gpu
from native_fonts import discover, identity, postscript_names

ROOT=Path(__file__).resolve().parents[3]/'experiments/07_wordsearch_gpu_zip/source/code'
URL='https://www.gutenberg.org/files/730/730-h/730-h.htm#chap01'
VERSION=None


from text_browser import browser, display_gate



def paint(driver):
    driver.execute_async_script('const done=arguments[0];requestAnimationFrame(()=>requestAnimationFrame(()=>setTimeout(done,100)));')






def victim(driver, detector=False):
    driver.switch_to.default_content()
    if detector:
        driver.switch_to.frame(driver.find_element('id','cnn-frame'))
        driver.switch_to.frame(driver.find_element('css selector','iframe.ti'))
    else:driver.switch_to.frame(driver.find_element('id','victim'))


class CDP:
    """Read-only diagnostic calls on the browser/iframe CDP session."""
    def __init__(self,driver):
        address=driver.capabilities['goog:chromeOptions']['debuggerAddress']
        with urlopen('http://'+address+'/json/version',timeout=15) as response:info=json.load(response)
        self.socket=websocket.create_connection(info['webSocketDebuggerUrl'],suppress_origin=True,timeout=30)
        self.counter=0
    def call(self,method,params=None,session=None):
        self.counter+=1;request=dict(id=self.counter,method=method,params=params or {})
        if session:request['sessionId']=session
        self.socket.send(json.dumps(request))
        while True:
            response=json.loads(self.socket.recv())
            if response.get('id')==self.counter:
                if 'error' in response:raise RuntimeError(str(response['error']))
                return response.get('result',{})
    def close(self):self.socket.close()


def actual_platform_fonts(driver):
    cdp=CDP(driver)
    try:
        targets=cdp.call('Target.getTargets')['targetInfos']
        remote=[t for t in targets if t['url'].startswith(URL.split('#')[0])]
        if len(remote)!=1:raise RuntimeError('Cannot uniquely identify the Gutenberg iframe target; do not guess its font')
        session=cdp.call('Target.attachToTarget',dict(targetId=remote[0]['targetId'],flatten=True))['sessionId']
        cdp.call('DOM.enable',session=session);cdp.call('CSS.enable',session=session)
        node=cdp.call('DOM.getDocument',dict(depth=1,pierce=True),session)['root']['nodeId']
        nodes=cdp.call('DOM.querySelectorAll',dict(nodeId=node,selector='.chapter p'),session)['nodeIds']
        if not nodes:raise RuntimeError('No Gutenberg paragraphs for rendered-font diagnosis')
        chosen=sorted(set([nodes[0]]+[nodes[round(i*(len(nodes)-1)/7)] for i in range(8)]))
        samples=[]
        for node_id in chosen:
            computed=cdp.call('CSS.getComputedStyleForNode',dict(nodeId=node_id),session)['computedStyle']
            style={s['name']:s['value'] for s in computed}
            if style.get('font-size')!='16px' or style.get('font-style')!='normal' or style.get('font-weight') not in ['400','normal']:continue
            samples.append(cdp.call('CSS.getPlatformFontsForNode',dict(nodeId=node_id),session)['fonts'])
        if not any(samples):raise RuntimeError('Chrome returned no platform-font usage')
        return samples
    finally:cdp.close()


def probe_document(out):
    out.mkdir(parents=True,exist_ok=False)
    (out/'index.html').write_text('''<!doctype html><style>html,body{margin:0;background:white}iframe{position:absolute;left:0;top:0;border:0;width:600px;height:800px;background:white}</style>
<iframe id="victim"></iframe><script>victim.style.zoom=String(1/devicePixelRatio);window.ready=false;victim.onload=()=>window.ready=true;victim.src='''+json.dumps(URL)+''';</script>''',encoding='utf-8')


def open_probe(driver,port):
    driver.get(f'http://127.0.0.1:{port}/')
    deadline=time.monotonic()+90
    while not driver.execute_script('return window.ready===true'):
        if time.monotonic()>deadline:raise TimeoutError('Actual Gutenberg load timeout')
        time.sleep(.2)
    paint(driver)


def diagnose(args,out):
    out.mkdir(parents=True,exist_ok=False);probe_document(out/'probe');driver=None
    try:
        with serve(out/'probe',args.port):
            driver=browser(args,out/'downloads');open_probe(driver,args.port)
            parent=display_gate(driver,args.expected_dpr);hardware=gpu(driver)
            if hardware['featureStatus'].get('gpu_compositing')!='enabled':raise RuntimeError('Hardware compositing is required')
            samples=actual_platform_fonts(driver)
            totals={}
            for sample in samples:
                for font in sample:
                    if font.get('isCustomFont'):raise RuntimeError('Web font found; local-font collector must first resolve the identical font asset')
                    name=font['familyName'];totals[name]=totals.get(name,0)+font['glyphCount']
            family=max(totals,key=totals.get);font=discover(family)
            scan=postscript_names(font['file'])
            postscript_counts={}
            for sample in samples:
                for f in sample:
                    if f['familyName']==family:
                        ps=f.get('postScriptName');postscript_counts[ps]=postscript_counts.get(ps,0)+f['glyphCount']
            primary_postscript=max(postscript_counts,key=postscript_counts.get)
            if primary_postscript not in scan:raise RuntimeError('fontconfig regular face does not match Chrome primary postscript font identity')
            victim(driver);source=driver.execute_script('return {url:location.href,dpr:devicePixelRatio,viewport:[innerWidth,innerHeight],font:getComputedStyle(document.body).font,font_size:getComputedStyle(document.body).fontSize,body_background:getComputedStyle(document.body).backgroundColor,root_background:getComputedStyle(document.documentElement).backgroundColor}')
            if source['viewport']!=[600,800] or abs(source['dpr']-1)>1e-6 or source['font_size']!='16px':raise RuntimeError('Unsupported source geometry or font size')
            if source['body_background']!='rgba(0, 0, 0, 0)' or source['root_background']!='rgba(0, 0, 0, 0)':raise RuntimeError('Source background contract changed; adjust synthetic surface explicitly')
            result=dict(status='PASS',font=font,font_profile=identity(font),platform_font_samples=samples,
                font_usage_totals=totals,source=source,parent=parent,gpu=hardware,chrome=driver.capabilities['browserVersion'],
                primary_postscript=primary_postscript,other_font_faces_retained_in_samples=True,
                note='Actual platform font, not a CSS-family guess; no detector oracle or source pixels used for training')
            save(out/'DIAGNOSIS.json',result);return result
    finally:
        if driver:driver.quit()


def make_plan(args,diagnosis,out):
    from book_plan import GEOMETRY,map_bank,resolve_unambiguous_views,truth_at
    out.mkdir(parents=True,exist_ok=False);probe_document(out/'probe');driver=None
    try:
        with serve(out/'probe',args.port):
            driver=browser(args,out/'downloads');open_probe(driver,args.port);display_gate(driver,args.expected_dpr)
            victim(driver);codes={w:int(c) for c,w in load(ROOT/'codebook.json').items()}
            data=driver.execute_script(GEOMETRY,list(codes))
            if data['viewport']!=[600,800] or abs(data['dpr']-1)>1e-6:raise RuntimeError('Normalized source contract changed')
            plan=map_bank(data);resolve_unambiguous_views(plan,data,codes)
            cases=[]
            for item in plan:
                actual=truth_at(data,item['requested_scroll_y'],codes) if item['status']=='MAPPED' else None
                valid=bool(actual and actual['unique_word_decodable'] and actual['unique_word']==item['original_expected_word'])
                cases.append(dict(index=item['index'],original_page_id=item['original_page_id'],
                    scroll_y=item.get('requested_scroll_y'),expected_code=item['original_expected_code'],
                    expected_word=item['original_expected_word'],eligible=valid,mapping=item))
            result=dict(label_source='Original100 semantic labels plus Linux-local privileged text/layout-only positioning; no detector oracle',
                source_url=URL,font_profile=diagnosis['font_profile'],native_dpr=args.expected_dpr,
                viewport=[600,800],cases=cases,unresolved=[c['index'] for c in cases if not c['eligible']],
                expected_labels_passed_to_timing_page=False)
            save(out/'LABELS.json',result);save(out/'live_text_geometry.json',data);return result
    finally:
        if driver:driver.quit()
