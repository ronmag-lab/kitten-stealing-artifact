"""Deterministic font-only row-band initializations, same28x9architecture."""
import numpy as np
from PIL import Image
from font_training_common import load
from vendor.kernel_core import _ink_bbox,_row_band_for_kernel_h,prep_kernel
from vendor.split_core import split_existing_spec


def alternatives(source,word,base):
    rows=load(source/'capture_index.json')
    row=next(r for r in rows if r['kind']=='positive' and r['word']==word and r['context']=='bare' and r['x']==0 and r['y']==0)
    image=np.asarray(Image.open(source/'crops'/row['file']).convert('L'))
    x0,y0,x1,y1=_ink_bbox(image);center=int(_row_band_for_kernel_h(image,y0,y1,x0,x1,9));seen={center}
    for name,band in [('top',int(y0)),('bottom',max(int(y0),int(y1)-9))]:
        if band in seen:continue
        seen.add(band);spec={k:v for k,v in base.items() if k not in ['blocks','split_w','n_convolutions']};blocks=[]
        for dx in base['offsets']:
            left=base['raster_left']+dx;patch=image[band:band+9,left:left+28]
            if patch.shape!=(9,28):raise RuntimeError('Clipped alternative font initialization')
            k,maximum=prep_kernel(patch);blocks.append(dict(k=k,max=maximum,dx=dx,patch_w=28,kernel_h=9))
        spec.update(blocks=blocks,initialization=dict(row_band=name,band_y=band,center_band_y=center,selection='Independent font calibration only'))
        yield name,split_existing_spec(spec)
