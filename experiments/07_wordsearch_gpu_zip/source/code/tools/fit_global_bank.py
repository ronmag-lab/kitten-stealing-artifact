"""Full-font calibration against every captured independent negative/context.

Workers load the immutable font corpus once. Every class sees all non-target
samples. No book image, text label, source score or live bit enters fitting.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import shutil
import sys
import time
import cv2
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from font_training_common import RUNTIME,load,save,sha
sys.path.insert(0,str(RUNTIME/'tools'))
from font_corpus_io import samples
from font_dataset import skeleton
from font_profiles import identity
from vendor.svg_core import unsplit_block
from vendor.split_core import split_existing_spec
from robust_learner import Detector,learn_global
from font_initialization import alternatives

CONTEXT={}


def initialize(source):
    source=Path(source);torch.set_num_threads(2);cv2.setNumThreads(1)
    torch.manual_seed(2702);np.random.seed(2702)
    targets=list(load(RUNTIME/'codebook.json').values())
    rows=load(source/'capture_index.json')
    for row in rows:
        if row['kind']=='positive' and row['context']=='bare' and row['x']==0 and row['y']==0:
            if sha(source/'crops'/row['file'])!=row['sha256']:raise RuntimeError('Changed font initialization crop')
    CONTEXT.update(source=source,bases=skeleton(source,targets),pairs=list(samples(source,rows)))


def fit_word(word,folder):
    folder=Path(folder);folder.mkdir()
    # All48positive contexts; every other target's48contexts and every non-target.
    positive=[];negative=[]
    for row,image in CONTEXT['pairs']:
        (positive if row['kind']=='positive' and row['word']==word else negative).append((row,image))
    if len(positive)!=48:raise RuntimeError('Complete positive corpus required for '+word)
    print('START',word,'positives',len(positive),'negatives',len(negative),flush=True)
    base=CONTEXT['bases'][word]
    center=folder/'attempt_center';center.mkdir()
    result,summary=learn_global(base,positive,negative,center)
    attempts=[dict(initialization='center',status=summary['status'],margin=summary['margin'])];selected='center'
    if summary['status']!='PASS':
        for name,candidate in alternatives(CONTEXT['source'],word,base):
            attempt=folder/('attempt_'+name);attempt.mkdir()
            candidate_result,candidate_summary=learn_global(candidate,positive,negative,attempt)
            attempts.append(dict(initialization=name,status=candidate_summary['status'],margin=candidate_summary['margin']))
            if candidate_summary['margin']>summary['margin']:
                result,summary,base,selected=candidate_result,candidate_summary,candidate,name
            if summary['status']=='PASS':break
    save(folder/'INITIALIZATION_ATTEMPTS.json',dict(attempts=attempts,selected=selected,selection='Independent font-only margin; no book pixels/labels/outputs',architecture='Same28x9kernels, block minimum and max-location response'))
    spec={k:v for k,v in base.items() if k not in ['blocks','split_w','n_convolutions']};spec['blocks']=result['blocks']
    deployed=split_existing_spec(spec)
    emitted=dict(blocks=[dict(**unsplit_block(b),patch_w=28,kernel_h=9) for b in deployed['blocks']])
    detector=Detector(emitted);_,ps,_=detector.mine(positive);_,ns,_=detector.mine(negative,top=512)
    nmax=max(v for v in ns if v is not None);margin=min(ps)-nmax
    summary.update(status='PASS' if margin>=.02 and detector.last_certificate['global_max_certified'] else 'FAIL',
                   positive_min=min(ps),negative_max=nmax,margin=margin,threshold=(min(ps)+nmax)/2,
                   validated_serialized_kernels=True,certificate=detector.last_certificate)
    save(folder/'summary.json',summary);save(folder/'spec.json',deployed)
    print('COMPLETE',word,summary['status'],'margin',round(margin,6),flush=True)
    return word,deployed,summary


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('captures',type=Path);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--resume-from',type=Path,help='Reuse intact completed font calibrations with identical corpus/learner; never reuse live evaluation outcomes')
    a=p.parse_args()
    source=a.captures.resolve();out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    for name in ['fit_global_bank.py','robust_learner.py','font_corpus_io.py','font_initialization.py']:
        shutil.copy2(HERE/name,out/name)
    rows=load(source/'capture_index.json');plan=load(source/'plan.json');complete=load(source/'capture_complete.json');profile=identity(load(source/'FONT_PROFILE.json'))
    if complete['status']!='PASS' or len(rows)!=plan['expected_cases'] or complete['index_sha256']!=sha(source/'capture_index.json'):raise RuntimeError('Complete intact capture required')
    targets=list(load(RUNTIME/'codebook.json').values());save(out/'FONT_PROFILE.json',profile)
    save(out/'INPUTS.json',dict(source=str(source),index_sha256=sha(source/'capture_index.json'),plan_sha256=sha(source/'plan.json'),font=profile,
         book_data_used=False,live_bits_used=[],negative_pool='Every other target in all48contexts plus all font-only non-target phases',
         learner_source_sha256=sha(out/'robust_learner.py'),fit_driver_sha256=sha(out/'fit_global_bank.py'),initializer_sha256=sha(out/'font_initialization.py'),
         initialization_policy='Center row band first; only on failed font separation, distinct top then bottom9-row initializations; no architecture or gate change',
         maximum_rounds=13,steps_per_round=350,minimum_export_margin=.02,goal_margin=.06))
    (out/'per_word').mkdir();details={};specs={};thresholds={};start=time.monotonic();failed=[]
    if a.resume_from:
        previous=a.resume_from.resolve();inputs=load(previous/'INPUTS.json')
        if inputs['index_sha256']!=sha(source/'capture_index.json') or sha(previous/'robust_learner.py')!=sha(out/'robust_learner.py'):
            raise RuntimeError('Resume requires the identical font corpus and learner')
        reused=[]
        for word in targets:
            folder=previous/'per_word'/word
            if not (folder/'summary.json').exists() or not (folder/'spec.json').exists():continue
            summary=load(folder/'summary.json')
            if not summary.get('validated_serialized_kernels') or summary.get('negative_cases')!=len(rows)-48:continue
            if not summary.get('certificate',{}).get('global_max_certified'):continue
            shutil.copytree(folder,out/'per_word'/word)
            details[word]=summary;specs[word]=load(folder/'spec.json');thresholds[word]=summary['threshold'];reused.append(word)
            if summary['status']!='PASS':failed.append(word)
        save(out/'RESUME_PROVENANCE.json',dict(previous=str(previous),learner_sha256=sha(out/'robust_learner.py'),input_index_sha256=sha(source/'capture_index.json'),reused_complete_words=reused,
             rule='Completed font-only calibrations retained unchanged; incomplete classes restart; no live outputs or outcome-based selection'))
        save(out/'progress.json',details)
        print('REUSED',len(reused),'complete independent font calibrations',flush=True)
    with ProcessPoolExecutor(max_workers=a.workers,initializer=initialize,initargs=(str(source),)) as pool:
        futures={pool.submit(fit_word,w,str(out/'per_word'/w)):w for w in targets if w not in details}
        for future in as_completed(futures):
            word=futures[future]
            try:
                word,spec,summary=future.result();specs[word]=spec;details[word]=summary;thresholds[word]=summary['threshold']
            except BaseException as e:details[word]=dict(status='ERROR',error=str(e))
            save(out/'progress.json',details);save(out/'partial_specs.json',specs);save(out/'partial_thresholds.json',thresholds)
            if details[word]['status']!='PASS':failed.append(word)
            print('BANK_PROGRESS',len(details),'/',len(targets),'failed',failed,flush=True)
    final=dict(status='PASS' if not failed and len(details)==127 else 'FAIL',font_profile=profile,
               calibrated_targets=[w for w in targets if details.get(w,{}).get('status')=='PASS'],required_targets=targets,
               failures=failed,details=details,book_data_used=False,live_bits_used=[],seconds=time.monotonic()-start)
    save(out/'FONT_CALIBRATION_SUMMARY.json',final)
    if final['status']!='PASS':raise RuntimeError('No runtime exported: unresolved global font-only classes '+str(failed))
    model=out/'candidate_model';model.mkdir();save(model/'specs.json',{w:specs[w] for w in targets});save(model/'thresholds.json',dict(thresholds={w:thresholds[w] for w in targets}));save(model/'FONT_PROFILE.json',profile)
    save(model/'PROVENANCE.json',dict(status='GLOBAL FONT-CALIBRATED; LIVE SITE UNVALIDATED',font_profile=profile,all127classes_regenerated=True,
         inputs_sha256=sha(out/'INPUTS.json'),calibration_sha256=sha(out/'FONT_CALIBRATION_SUMMARY.json')))
    print('COMPLETE_FONT_BANK',model,flush=True)


if __name__=='__main__':main()
