import io,hashlib,time

def wait_value(driver, script, timeout):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        fatal=driver.execute_script('return window.__fatal || null;')
        if fatal:
            raise RuntimeError(fatal)
        value=driver.execute_script(script)
        if value:
            return value
        time.sleep(0.5)
    raise TimeoutError('browser readiness/result timed out')

def isolation(driver):
    return driver.execute_script('''
    const f=document.querySelector('#cnn-frame').contentWindow;
    const v=f.document.querySelector('iframe.ti');
    let docBlocked=false,locBlocked=false;
    try {docBlocked=v.contentDocument===null;}catch(e){docBlocked=e.name==='SecurityError';}
    try {void v.contentWindow.location.href;}catch(e){locBlocked=e.name==='SecurityError';}
    return {docBlocked,locBlocked,attacker:location.origin,victim:new URL(v.src).origin};
    ''')

def tile(driver, path=None):
    # Privileged evaluation only; attack mode never calls this function.
    import numpy as np
    from PIL import Image
    from common import capture_full
    raw=capture_full(driver)
    if path is not None:
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(raw)
    image=np.asarray(Image.open(io.BytesIO(raw)).convert('RGB'))
    patch=image[:200,:200].astype(float)
    mean=float(patch.mean())
    std=float(patch.reshape(-1,3).std(axis=0).max())
    if patch.shape!=(200,200,3) or std>1 or not (patch.max()<=1 or patch.min()>=254):
        raise RuntimeError(f'non-binary/torn oracle tile mean={mean:.3f}, std={std:.3f}')
    return dict(decision=int(mean>=128),brightness=mean,std=std,
                screenshot_sha256=hashlib.sha256(raw).hexdigest())

def select_bit(driver, bit, timeout):
    driver.execute_script('''
    window.__selectedBit=null;
    const f=document.querySelector('#cnn-frame');
    const receive=e=>{if(e.source===f.contentWindow && e.data?.type==='bit-selected' && e.data.bit===arguments[0]) {
        window.__selectedBit=e.data.bit; removeEventListener('message',receive);
    }};
    addEventListener('message',receive);
    f.contentWindow.postMessage({type:'selectBit',bit:arguments[0]},location.origin);
    ''',bit)
    wait_value(driver,f'return window.__selectedBit === {bit};',timeout)
