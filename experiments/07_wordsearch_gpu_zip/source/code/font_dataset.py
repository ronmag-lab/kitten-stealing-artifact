"""Font-only corpus and geometry, independent of Gutenberg or any live bit."""
import math
from pathlib import Path
import string
import sys
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'generation_project'))
from common import load
from vendor.calibration_core import mutations
from vendor.kernel_core import _ink_bbox,_row_band_for_kernel_h,prep_kernel
from vendor.split_core import split_existing_spec

PHASES=[(x/4,y/4) for x in range(4) for y in range(4)]


def make_cases(targets,lexicon,seed=2702):
    targets=list(targets);target_set=set(targets)
    lexicon=[w for w in lexicon if w.isalpha() and 3<=len(w)<=14 and w not in target_set]
    if len(lexicon)<128:raise RuntimeError('Independent negative lexicon is too small')
    rng=np.random.default_rng(seed);negative_by_word={w:sorted(set(mutations(w))|set(rng.choice(lexicon,128,replace=False))) for w in targets}
    cases=[]
    for word in targets:
        for context,prefix,suffix in [('bare','',''),('neighbors','a ',' a'),('punctuation','“',',”')]:
            for x,y in PHASES:cases.append(dict(word=word,text=prefix+word+suffix,start=len(prefix),x=x,y=y,kind='positive',context=context))
    for word in sorted(set(n for names in negative_by_word.values() for n in names)-target_set):
        for x,y in [(0,0),(.25,.25),(.5,.5),(.75,.75)]:cases.append(dict(word=word,text=word,x=x,y=y,kind='negative'))
    for index,row in enumerate(cases):row['file']=f'{index:06}.png'
    return cases,dict(targets=targets,negative_by_word=negative_by_word,seed=seed,phases=PHASES,
        expected_cases=len(cases),book_data_used=False,live_bits_used=[],positive_contexts_per_target=48)


def font_document(family):
    import json
    # Family is assigned through a JS string, never interpolated as executable CSS/JS.
    return '''<!doctype html><style>html,body{margin:0;background:white;color:black}p{position:absolute;margin:0;white-space:pre}</style><script>
    const FAMILY='''+json.dumps(family).replace('<','\\u003c')+''';
    const FONT='16px '+JSON.stringify(FAMILY);
    window.guards=()=>{const c=document.createElement('canvas').getContext('2d');c.font=FONT;
    const chars='abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ',space=c.measureText(' ').width,pairs=[];
    for(const a of chars)for(const b of chars){const A=c.measureText(a),B=c.measureText(b);pairs.push({a,b,gap:A.width+space-B.actualBoundingBoxLeft-A.actualBoundingBoxRight});}
    const left={},right={};for(const a of chars){left[a]=Math.ceil(Math.max(...pairs.filter(p=>p.b===a).map(p=>p.gap)));right[a]=Math.ceil(Math.max(...pairs.filter(p=>p.a===a).map(p=>p.gap)));}
    return {left,right,space_advance_px:space,rule:'ceil maximum ASCII inter-word gap from font-only metrics'};};
    window.draw=async cases=>{document.body.replaceChildren();const metrics=[];
    cases.forEach((c,i)=>{const p=document.createElement('p');p.style.font=FONT;p.style.left=(i%8*224+12+c.x)+'px';p.style.top=(Math.floor(i/8)*28+8+c.y)+'px';p.textContent=c.text;document.body.appendChild(p);
    const range=(a,b)=>{const q=document.createRange();q.setStart(p.firstChild,a);q.setEnd(p.firstChild,b);const r=q.getBoundingClientRect();return {left:r.left,top:r.top,right:r.right,bottom:r.bottom};};
    const start=c.start||0,r=range(start,start+c.word.length);r.first=range(start,start+1);r.last=range(start+c.word.length-1,start+c.word.length);metrics.push(r);});
    await document.fonts.ready;await new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)));return metrics;};</script><body></body>'''


def skeleton(captures,targets):
    """Derive every target's own guard/span/band/blocks from this font, not Times."""
    rows=load(captures/'capture_index.json');guards=load(captures/'font_guards.json');specs={}
    for word in targets:
        refs=[r for r in rows if r['word']==word and r.get('context')=='bare' and r['x']==0 and r['y']==0]
        if len(refs)!=1:raise RuntimeError('Missing unique bare zero-phase sample for '+word)
        r=refs[0];m=r['metrics'];box=r['box'];image=np.asarray(Image.open(captures/'crops'/r['file']).convert('L'))
        left=math.floor(m['first']['left']-box[0])-guards['left'][word[0]]
        right=math.ceil(m['last']['right']-box[0])+guards['right'][word[-1]];span=right-left
        if span<28 or left<0 or right>image.shape[1]:raise RuntimeError('Font geometry needs more guard padding or a wider capture: '+word)
        x0,y0,x1,y1=_ink_bbox(image);band=int(_row_band_for_kernel_h(image,y0,y1,x0,x1,9))
        offsets=list(range(0,span-28+1,28))
        if span-28 not in offsets:offsets.append(span-28)
        blocks=[]
        for dx in offsets:
            patch=image[band:band+9,left+dx:left+dx+28]
            if patch.shape!=(9,28):raise RuntimeError('Clipped initial font patch: '+word)
            k,maximum=prep_kernel(patch);blocks.append(dict(k=k,max=maximum,dx=dx,patch_w=28,kernel_h=9))
        specs[word]=split_existing_spec(dict(word=word,raster_left=left,raster_right=right,span=span,offsets=offsets,n_blocks=len(blocks),blocks=blocks))
    return specs
