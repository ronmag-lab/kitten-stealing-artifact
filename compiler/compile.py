"""Compile an official saved model into an independent HTML/SVG output bundle.

No browser, training or experiment acquisition is started by this command.
"""
from __future__ import annotations
import argparse
import base64
import hashlib
import json
import mimetypes
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(Path(__file__).resolve().parent))

def uri(p):
    return 'data:'+(mimetypes.guess_type(p.name)[0] or 'application/octet-stream')+';base64,'+base64.b64encode(p.read_bytes()).decode()

def compile_model(model,out,identity='10000'):
    import eval_page
    if model=='wordsearch':
        import wordsearch_graph as graph
        import xo_page
        base=ROOT/'models/wordsearch/artifacts/fixed_codebook127'
        data=ROOT/'models/wordsearch/artifacts/canonical_600x800'
        manifest=json.loads((base/'manifest.json').read_text())
        specs=json.loads((base/'split7x9_kernels.json').read_text())
        thresholds=json.loads((base/'per_word_thresholds.json').read_text())['thresholds']
        defs=graph.combined_stripes_filter(manifest['bit_groups'],specs,thresholds)
        probe=data/manifest['pages'][0]['image']
        payload=xo_page.payload_element(img_src=uri(probe),w=600,h=800)
        page=xo_page.build_backdrop_page(defs=defs,chain_ids=['combined'],payload=payload,stage_w=600,stage_h=800,src_w=600,src_h=800,title='Word Search compiled seven-bit graph')
        info=dict(source_image=probe.relative_to(ROOT).as_posix(),bits=7,expected_code=manifest['pages'][0]['expected_code'],graph='shared full28 combined stripes',rendering='same-origin backdrop; seven horizontal output stripes')
    elif model=='face':
        import face
        protocol=ROOT/'models/face/face_fixed_fpr_results_1e-1_86% TPR.zip'
        ctx=face.build_face_context(protocol_path=protocol)
        gen,head,kp,kn,bias,resize,kit=face.build_scored_gen(ctx,identity)
        probe=next(iter(sorted(Path(kit.DEMO_FACES_DIR).glob(identity+'_genuine_*.png'))))
        defs=eval_page.build_defs(gen,extra_prefix_xml=resize,dpr=None)
        page=eval_page.build_eval_page(gen,[uri(probe)],mode='logits',defs=defs,chain_ids=['resize-and-gray']+list(gen.filter_chain_ids),canvas_w=178,canvas_h=218,source_w=178,source_h=218,tiles=[(0,0),(head.cols,0)],out_scale=1/255,out_zp=0,title='Face compiled verification head',show_results=True)
        info=dict(source_image=probe.relative_to(ROOT).as_posix(),identity=identity,bias_shift=bias,scaled_svg_threshold=ctx.protocol_heads[identity]['scaled_svg_threshold'],score_formula='positive_tile - negative_tile + bias_shift',rendering='same-origin canvas logits')
    else:
        import chains
        chain=chains.load('catsdogs_nearest' if model=='catsdogs' else model)
        probe=chain.images(limit=1)[0]
        w,h=chain.source_size_for(probe.name)
        defs=eval_page.build_defs(chain.gen,extra_prefix_xml=chain.prefix_defs_for(probe.name),dpr=None)
        page=eval_page.build_eval_page(chain.gen,[uri(probe)],mode=chain.mode,defs=defs,chain_ids=chain.chain_ids,canvas_w=w,canvas_h=h,source_w=w,source_h=h,tiles=chain.logit_tiles,out_scale=chain.out_scale,out_zp=chain.out_zp,title=model+' compiled classifier',show_results=True)
        info=dict(source_image=probe.relative_to(ROOT).as_posix(),class_names=chain.class_names,reference=chain.reference(probe),rendering='same-origin canvas logits')
    out.mkdir(parents=True,exist_ok=False)
    (out/'index.html').write_text(page,encoding='utf-8')
    (out/'filters.svg').write_text('<svg xmlns="http://www.w3.org/2000/svg"><defs>'+defs+'</defs></svg>',encoding='utf-8')
    info.update(model=model,scope='Compilation-only functionality artifact; no timing or leakage claim',source_sha256=hashlib.sha256(probe.read_bytes()).hexdigest(),compiler_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),html_sha256=hashlib.sha256((out/'index.html').read_bytes()).hexdigest(),svg_sha256=hashlib.sha256((out/'filters.svg').read_bytes()).hexdigest())
    (out/'compile.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8')
    return info

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',choices=['cup','catsdogs','face','wordsearch','all'],required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--identity',default='10000',help='enrolled Face identity')
    if len(sys.argv) == 1:
        p.print_help()
        return
    a=p.parse_args()
    out=a.out.resolve()
    if out.exists():raise RuntimeError('Choose a fresh output directory')
    protected=[ROOT/'models',ROOT/'compiler',ROOT/'experiments',ROOT/'results',ROOT/'paper']
    if any(out.is_relative_to(b) for b in protected):raise RuntimeError('Write compiled outputs outside source and frozen evidence directories')
    face_protocol = ROOT / 'models/face/face_fixed_fpr_results_1e-1_86% TPR.zip'
    if a.model == 'face' and not face_protocol.is_file():
        p.error('The Face preset requires the original enrollment archive. '
                'See models/README.md#face-verification for local model preparation.')
    bundled_models = ['cup', 'catsdogs', 'wordsearch']
    if face_protocol.is_file():
        bundled_models.insert(2, 'face')
    models = bundled_models if a.model == 'all' else [a.model]
    results=[]
    for model in models:
        info=compile_model(model,out/model if a.model=='all' else out,a.identity)
        results.append(dict(model=model,html_sha256=info['html_sha256']))
        print('COMPILED',model,flush=True)
    print(json.dumps(dict(status='PASS',outputs=str(out),models=results),indent=2))

if __name__=='__main__':main()
