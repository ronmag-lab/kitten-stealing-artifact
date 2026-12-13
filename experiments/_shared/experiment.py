"""Common execution mechanics for the independent experiment directories."""
from __future__ import annotations
import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]


def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);sys.modules[name]=value;spec.loader.exec_module(value)
    return value


def fresh(path):
    out=path.resolve()
    if not out.is_relative_to(ROOT/'evaluation_outputs') or out.exists():
        raise RuntimeError('Use a fresh output under evaluation_outputs/')
    out.mkdir(parents=True,exist_ok=False)
    return out


def replay(folder,spec,out):
    out=fresh(out)
    kind=spec['replay_kind']
    if kind=='tables':
        work=out/'working_copy'
        shutil.copytree(folder/'recorded',work)
        logs=[]
        for relative in spec['replay_scripts']:
            command=[sys.executable,str(work/relative)]
            result=subprocess.run(command,cwd=work,capture_output=True,text=True,encoding='utf-8',errors='replace')
            log=result.stdout+result.stderr;print(log,flush=True);logs.append(log)
            if result.returncode:raise RuntimeError('Table computation failed: '+relative)
        (out/'replay.log').write_text('\n'.join(logs),encoding='utf-8')
    elif kind in ('roc', 'stages'):
        script = {'roc': 'experiments/10_face_roc/compute.py',
                  'stages': 'experiments/11_stage_attribution/compute.py'}[kind]
        command=[sys.executable,str(ROOT/script),'--out',str(out/'analysis')]
        subprocess.run(command,cwd=ROOT,check=True)
    elif kind == 'recorded-trials':
        study_number = folder.name.split('_', 1)[0]
        command = [sys.executable, '-B', str(ROOT / 'review_results.py'),
                   '--experiment', study_number]
        result = subprocess.run(command, cwd=ROOT, capture_output=True,
                                text=True, encoding='utf-8', errors='replace')
        log = result.stdout + result.stderr
        print(log, end='', flush=True)
        (out / 'replay.log').write_text(log, encoding='utf-8')
        result.check_returncode()
    else:raise RuntimeError('Unknown replay kind: '+kind)
    (out/'run.json').write_text(json.dumps(dict(status='PASS',experiment=spec['id'],
       mode='captured-record replay; no new browser measurements',expected=spec['expected']),indent=2)+'\n')
    print('PASS:',spec['id'],'captured-record replay;',out)


def main(folder):
    folder=Path(folder).resolve();spec=json.loads((folder/'experiment.json').read_text(encoding='utf-8'))
    p=argparse.ArgumentParser(description=spec['title'])
    sub=p.add_subparsers(dest='action',required=True)
    sub.add_parser('plan',help='show environment, inputs, outputs and live commands')
    r=sub.add_parser('replay',help='recompute this experiment from captured records')
    r.add_argument('--out',type=Path,required=True)
    if spec['live']:
        live=sub.add_parser('live',help='execute one native step; study-specific flags follow --')
        live.add_argument('step',choices=list(spec['live']))
        live.add_argument('--dry-run',action='store_true')
        live.add_argument('arguments',nargs=argparse.REMAINDER)
    a=p.parse_args()
    if a.action=='plan':
        print(json.dumps(spec,indent=2));return
    if a.action=='replay':
        replay(folder,spec,a.out);return
    step=spec['live'][a.step]
    tail=a.arguments[1:] if a.arguments[:1]==['--'] else a.arguments
    dry=a.dry_run or '--dry-run' in tail
    tail=[s for s in tail if s!='--dry-run']
    if tail[:1]==['--']:
        tail=tail[1:]
    # Paths are interpreted relative to the repository root, including when an
    # original self-contained package needs its own working directory.
    for index,arg in enumerate(tail[:-1]):
        if arg in ('--out','--out-dir','--results','--workspace','--oracle','--grids','--bundle','--chrome','--driver'):
            tail[index+1]=str((ROOT/tail[index+1]).resolve())
    if step.get('writes') and not dry and '--help' not in tail:
        outputs=[tail[i+1] for i,x in enumerate(tail[:-1]) if x in ('--out','--out-dir','--results','--workspace')]
        if not outputs or any(not Path(x).is_relative_to(ROOT/'evaluation_outputs') for x in outputs):
            raise RuntimeError('Supply an explicit output/workspace under evaluation_outputs/')
        for output in outputs:
            Path(output).parent.mkdir(parents=True,exist_ok=True)
    command=[sys.executable if x=='{python}' else str(ROOT/x) if x.endswith('.py') else x for x in step['command']]+tail
    cwd=ROOT/step.get('cwd','.')
    print('Environment:',spec['environment'],flush=True)
    print('Working directory:',cwd,flush=True)
    print('Command:',subprocess.list2cmdline(command),flush=True)
    if not dry:subprocess.run(command,cwd=cwd,check=True)


if __name__=='__main__':raise SystemExit('Use the run.py in an experiment directory')
