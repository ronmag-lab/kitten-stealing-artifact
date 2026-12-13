import json,threading,time
from pathlib import Path
from common import sha
from pulse_audit import decode,read_csv,compare


class Sensors:
    """Read available Linux hwmon sensors; never pause, throttle or abort."""
    def __init__(self,path):self.path=path;self.stop_event=threading.Event();self.thread=threading.Thread(target=self.run,daemon=True)
    def start(self):self.thread.start();return self
    def run(self):
        while not self.stop_event.is_set():
            values={}
            for hw in Path('/sys/class/hwmon').glob('hwmon*'):
                try:name=(hw/'name').read_text().strip()
                except OSError:continue
                for f in hw.glob('temp*_input'):
                    try:values[name+'/'+hw.name+'/'+f.stem]=float(f.read_text())/1000
                    except (OSError,ValueError):pass
            with self.path.open('a',encoding='utf-8') as f:f.write(json.dumps(dict(time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),temperatures_c=values,policy='Log only, no cutoffs/cooldowns'))+'\n')
            self.stop_event.wait(1)
    def stop(self):self.stop_event.set();self.thread.join(timeout=3)

def settled(driver,script):
    driver.set_script_timeout(180)
    result=driver.execute_async_script('const done=arguments[0];(async()=>{'+script+'})().then(()=>done({ok:true})).catch(e=>done({error:String(e)}));')
    if not result.get('ok'):raise RuntimeError(result)

def replay(downloads,result):
    audited=[]
    for summary in result['summaries']:
        paths=list(downloads.glob(f"*_rep{summary['bit']}_*.csv"))
        if len(paths)!=1:raise RuntimeError('Expected exactly one raw CSV per bit')
        rows=read_csv(paths[0]);replayed=decode(rows);compare(replayed,summary)
        audited.append(dict(bit=summary['bit'],csv_sha256=sha(paths[0]),replayed=replayed))
    return audited
