"""Compile the supplied/candidate model in a fresh output, never overwrite the delivery."""
import argparse
from pathlib import Path
import shutil
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'generation_project'))
from common import load,save,sha
from vendor.svg_core import combined_stripes_filter
from vendor.dpr_core import dpr_filter
from font_profiles import TIMES,identity,validate_bank

p=argparse.ArgumentParser(description=__doc__);p.add_argument('--candidate',type=Path,default=ROOT/'models/public_times');p.add_argument('--out',type=Path,required=True);a=p.parse_args()
out=a.out.resolve()
if out.exists() or out.is_relative_to(ROOT/'web') or out.is_relative_to(ROOT/'models'):raise RuntimeError('Use a fresh generated workspace; never overwrite supplied web/model outputs')
model=a.candidate.resolve();specs=load(model/'specs.json');thresholds=load(model/'thresholds.json')['thresholds'];codes=load(ROOT/'codebook.json')
profile=identity(load(model/'FONT_PROFILE.json')) if (model/'FONT_PROFILE.json').exists() else TIMES
calibration=load(model.parent/'FONT_CALIBRATION_SUMMARY.json') if (model.parent/'FONT_CALIBRATION_SUMMARY.json').exists() else load(ROOT/'training/provenance/FONT_CALIBRATION_SUMMARY.json')
validate_bank(profile,calibration,list(codes.values()))
if not (set(specs)==set(thresholds)==set(codes.values())):raise RuntimeError('Class sets differ')
groups=[[w for c,w in codes.items() if int(c)&(1<<bit)] for bit in range(7)]
defs='\n'.join(dpr_filter(combined_stripes_filter([group],specs,thresholds,filter_id='bit_'+str(bit),flood_mode='axis_max')) for bit,group in enumerate(groups))
shutil.copytree(ROOT/'web/gutenberg',out)
page=(out/'cnn-times.html').read_text(encoding='utf-8');start=page.index('<defs><filter id="bit_0"')+len('<defs>');end=page.index('<filter id="amplify-pipeline"',start)
(out/'cnn-times.html').write_text(page[:start]+defs+page[end:],encoding='utf-8',newline='\n')
save(out/'REBUILD_PROVENANCE.json',dict(model=str(model),font_profile=profile,specs_sha256=sha(model/'specs.json'),thresholds_sha256=sha(model/'thresholds.json'),compiled_sha256=sha(out/'cnn-times.html'),status='Compilation only; no new Linux validation or model reseal'))
print(out)
