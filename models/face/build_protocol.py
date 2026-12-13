"""Build checkpoint-matched enrollment/threshold heads using the original notebook.

Uses the notebook's extraction, calibration, scoring and serialization cells,
with explicit dataset/checkpoint/output paths. The original notebook is unchanged.
"""
from pathlib import Path
import argparse
import hashlib
import json
import random
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,required=True)
    parser.add_argument('--fp32',type=Path,required=True)
    parser.add_argument('--qat',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--target-fpr',type=float,default=0.1)
    args=parser.parse_args()
    if not 0<args.target_fpr<1:parser.error('--target-fpr must be between 0 and 1')
    out=args.out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'evaluation_outputs'):
        raise RuntimeError('Use a fresh --out under evaluation_outputs/')
    for path in [args.fp32,args.qat]:
        if not path.is_file():raise FileNotFoundError(path)
    import numpy as np
    import torch
    from PIL import Image
    from torchvision import transforms
    sys.path.insert(0,str(HERE))
    import face_fixed_fpr_protocol as P
    import face_model_kit as K
    import svg_cnn_generator_generic as SVG
    from train_full import locate_dataset,read_population
    image_dir,identity_file,partition=locate_dataset(args.data_dir.resolve())
    population=read_population(identity_file,image_dir)
    filenames=sorted(path for paths in population.values() for path in paths)
    indices={path:i for i,path in enumerate(filenames)}
    images_by_identity={identity:[indices[p] for p in paths] for identity,paths in population.items()}
    class Images:
        def __getitem__(self,index):
            with Image.open(filenames[index]) as image:return image.convert('RGB'),0
        def __len__(self):return len(filenames)
    seed=777
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    split=P.reproduce_identity_split(images_by_identity,seed=seed)
    cohorts=P.select_identity_cohorts(images_by_identity,split['test'],seed=seed)
    expected=json.loads((HERE/'eval_100_identities.json').read_text())['identities']
    if [int(r['identity_id']) for r in expected]!=list(cohorts['evaluation']):
        raise RuntimeError('Dataset index/cohort order differs from the recorded protocol')
    cal=P.build_roles(cohorts['calibration'],images_by_identity)
    evaluation=P.build_roles(cohorts['evaluation'],images_by_identity)
    book_path=HERE/'face_verification_fixed_fpr.ipynb'
    book=json.loads(book_path.read_text(encoding='utf-8'))
    out.mkdir(parents=True,exist_ok=False)
    scope=dict(args=args,np=np,torch=torch,transforms=transforms,P=P,K=K,SVG=SVG,
        Path=Path,hashlib=hashlib,json=json,SEED=seed,TARGET_FPR=args.target_fpr,
        N_ENROLLMENT=20,N_PROBES=10,BATCH_SIZE=64,SAFETY_QUANTILE=1.0,
        identity_split=split,cohorts=cohorts,calibration_roles=cal,evaluation_roles=evaluation,
        full_dataset=Images(),OUTPUT_JSON=out/'face_fixed_fpr_protocol.json',
        ATTACK_MANIFEST_JSON=out/'face_attack_manifest_100.json')
    adaptations=[]
    for cell_number in (6,7,9,11,13):
        source=''.join(book['cells'][cell_number-1]['source'])
        source=source.replace('K.load_fp32(verbose=True)','K.load_fp32(verbose=True, checkpoint=args.fp32)')
        source=source.replace('K.load_int8(verbose=True)','K.load_int8(verbose=True, checkpoint=args.qat)')
        source=source.replace('sha256(K.FP32_CKPT)','sha256(args.fp32)').replace('sha256(K.QAT_CKPT)','sha256(args.qat)')
        adaptations.append(dict(cell=cell_number,executed_source=source))
        print('Running protocol notebook cell',cell_number,flush=True)
        exec(compile(source,str(book_path)+f':cell-{cell_number}','exec'),scope)
    report=dict(source_notebook=book_path.relative_to(ROOT).as_posix(),
        source_sha256=hashlib.sha256(book_path.read_bytes()).hexdigest(),
        adaptations='Explicit paths/checkpoints; indexed full aligned dataset; original numerical cells retained.',
        cells=adaptations,checkpoint_fp32=str(args.fp32.resolve()),checkpoint_qat=str(args.qat.resolve()))
    (out/'adapter_provenance.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
