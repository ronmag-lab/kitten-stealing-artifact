"""Full local font corpus on native Linux; no book/victim data."""
import argparse
from contextlib import ExitStack
import io
import math
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from font_training_common import RUNTIME,sha,save,load
from common import serve,capture_full,gpu
from pipeline import browser,paint
from font_dataset import make_cases,font_document
from font_profiles import discover,identity


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--font-family',required=True);p.add_argument('--font-sha256',required=True)
    p.add_argument('--chrome',type=Path,default=RUNTIME/'browser159/chrome-linux64/chrome');p.add_argument('--driver',type=Path,default=RUNTIME/'browser159/chromedriver-linux64/chromedriver')
    p.add_argument('--expected-dpr',type=float,default=1.25)
    p.add_argument('--window-x',type=int,default=None);p.add_argument('--window-y',type=int,default=10);p.add_argument('--vertical-tabs',action='store_true')
    p.add_argument('--port',type=int,default=8879)
    p.add_argument('--cross-origin',action='store_true',help='Match a cross-site isolated victim surface, using127.0.0.1parent and localhost child')
    p.add_argument('--limit-batches',type=int,help='Explicit incomplete compositor diagnostic; cannot export a complete calibration corpus')
    p.add_argument('--transparent-source',action='store_true',help='Match Gutenberg transparent document over owner-iframe white background; avoids opaque-document LCD text')
    p.add_argument('--page-backed-crops',action='store_true',help='Retain full grid PNGs and exact crop hashes; materialize only127initialization crops')
    a=p.parse_args()
    if sys.platform!='linux':raise RuntimeError('Collect the installed font on Linux locally')
    font=discover(a.font_family,a.font_sha256);PROFILE=identity(font);fontfile=Path(font['file'])
    from wordfreq import top_n_list
    targets=list(load(RUNTIME/'codebook.json').values());cases,plan=make_cases(targets,top_n_list('en',4000))
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    for name in ['crops','captures','font_host','downloads']:(out/name).mkdir()
    save(out/'FONT_PROFILE.json',PROFILE);save(out/'plan.json',dict(**plan,font_profile=PROFILE))
    host=out/'font_host';document=font_document(PROFILE['family'])
    if a.transparent_source:document=document.replace('html,body{margin:0;background:white;color:black}','html,body{margin:0;background:transparent;color:black}')
    (host/'font.html').write_text(document,encoding='utf-8')
    child=f'http://localhost:{a.port-1}/font.html' if a.cross_origin else 'font.html'
    (host/'index.html').write_text('''<!doctype html><style>html,body{margin:0;background:white}iframe{position:absolute;left:0;top:0;border:0;width:1820px;height:780px;background:white}</style>
    <iframe id="f" scrolling="no" src="'''+child+'''"></iframe><script>f.style.zoom=String(1/devicePixelRatio);</script>''',encoding='utf-8')
    driver=None;index=[];complete=False;start=time.monotonic()
    try:
        with ExitStack() as stack:
            stack.enter_context(serve(host,a.port))
            if a.cross_origin:stack.enter_context(serve(host,a.port-1,host='127.0.0.1'))
            driver=browser(a,out/'downloads');driver.get(f'http://127.0.0.1:{a.port}/');paint(driver)
            display=driver.execute_script('return {dpr:devicePixelRatio,w:innerWidth,h:innerHeight,focused:document.hasFocus()}')
            if abs(display['dpr']-a.expected_dpr)>1e-6:raise RuntimeError('Unexpected native DPR; never force it')
            if display['w']*display['dpr']<1820 or display['h']*display['dpr']<780 or not display['focused']:raise RuntimeError('Full font grid must fit natively and remain foreground')
            hardware=gpu(driver)
            if hardware['featureStatus'].get('gpu_compositing')!='enabled':raise RuntimeError('Hardware compositing required')
            isolation=driver.execute_script('return {docBlocked:f.contentDocument===null,src:f.src}')
            if a.cross_origin and not isolation['docBlocked']:raise RuntimeError('Font probe did not use the requested cross-origin surface')
            driver.switch_to.frame(driver.find_element('id','f'))
            state=driver.execute_script('return {dpr:devicePixelRatio,viewport:[innerWidth,innerHeight]}')
            if state!={'dpr':1,'viewport':[1820,780]}:raise RuntimeError('Normalized source contract changed')
            save(out/'environment.json',dict(browser=driver.capabilities['browserVersion'],display=display,frame=state,font_file=str(fontfile),font=PROFILE,gpu=hardware,book_data_used=False,isolation=isolation,cross_origin=a.cross_origin,transparent_source=a.transparent_source,crop_storage='full-page PNG plus exact crop SHA256' if a.page_backed_crops else 'individual PNGs and full-page PNGs'))
            save(out/'font_guards.json',driver.execute_script('return window.guards()'))
            driver.set_script_timeout(180)
            for start_index in range(0,len(cases),216):
                if a.limit_batches is not None and start_index//216>=a.limit_batches:break
                batch=cases[start_index:start_index+216]
                metrics=driver.execute_async_script('const done=arguments[arguments.length-1];draw(arguments[0]).then(done);',batch)
                raw=capture_full(driver);page=start_index//216;(out/'captures'/f'{page:04}.png').write_bytes(raw);image=Image.open(io.BytesIO(raw)).convert('L')
                for row,m in zip(batch,metrics):
                    box=(math.floor(m['left'])-8,math.floor(m['top'])-4,math.ceil(m['right'])+8,math.ceil(m['bottom'])+4)
                    if min(box)<0 or box[2]>image.width or box[3]>image.height:raise RuntimeError('Clipped font capture')
                    file=out/'crops'/row['file'];crop=image.crop(box);encoded=io.BytesIO();crop.save(encoded,format='PNG')
                    crop_hash=__import__('hashlib').sha256(encoded.getvalue()).hexdigest()
                    if not a.page_backed_crops or (row['kind']=='positive' and row['context']=='bare' and row['x']==0 and row['y']==0):file.write_bytes(encoded.getvalue())
                    index.append(dict(**row,metrics=m,box=box,page=page,sha256=crop_hash))
                save(out/'capture_index.json',index)
                print('Font-only capture',len(index),'/',len(cases),flush=True)
            complete=len(index)==len(cases)
    finally:
        save(out/'capture_index.json',index)
        save(out/'capture_complete.json',dict(status='PASS' if complete else 'INCOMPLETE',count=len(index),expected=len(cases),font_profile=PROFILE,index_sha256=sha(out/'capture_index.json'),seconds=time.monotonic()-start))
        if driver:driver.quit()


if __name__=='__main__':main()
