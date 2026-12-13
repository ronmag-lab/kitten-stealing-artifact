"""Explicit checkpoint-to-SVG interface for the artifact's supported models.

All model inputs are explicit. An incompatible/missing checkpoint or mismatched
Face protocol fails; no fallback to an official checkpoint is performed.
"""
from __future__ import annotations
import argparse
import base64
import hashlib
import json
import mimetypes
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def data_uri(path):
    return 'data:'+(mimetypes.guess_type(path.name)[0] or 'application/octet-stream')+';base64,'+base64.b64encode(path.read_bytes()).decode()


def load_classifier(model, fp32, int8):
    import torch
    from torch.ao.quantization.quantize_fx import prepare_fx, convert_fx
    from torch.ao.quantization.qconfig_mapping import get_default_qconfig_mapping
    import chains
    svg, score, probe, cup = chains._generic_generator()
    if model == 'cup':
        net = cup.SVG_DeepMicroStudent_Expanded(num_classes=2)
        shape = (1,1,96,96)
        class_names = ['NOT_CUP', 'CUP']
    else:
        sys.path.insert(0, str(ROOT/'models/catsdogs'))
        from catsdogs_model_kit import CLASS_NAMES, SVG_DeepMicroStudent_Expanded
        net = SVG_DeepMicroStudent_Expanded()
        shape = (1,1,64,64)
        class_names = list(CLASS_NAMES)
    net.load_state_dict(torch.load(fp32, map_location='cpu', weights_only=True))
    net.eval()
    example = torch.zeros(*shape)
    prepared = prepare_fx(net, get_default_qconfig_mapping('fbgemm'), (example,))
    # This initializes a converted architecture only; the supplied frozen INT8
    # state replaces every learned/observer parameter. No new PTQ is claimed.
    with torch.no_grad():
        prepared(example)
    quantized = convert_fx(prepared)
    quantized.load_state_dict(torch.load(int8, map_location='cpu', weights_only=False))
    quantized.eval()
    gen, head = chains._compile(svg, score, probe, quantized, example)
    return gen, head, quantized, svg, class_names


def export(args):
    import eval_page
    from PIL import Image
    out = args.out.resolve()
    if out.exists():
        raise RuntimeError('Choose a fresh --out directory')
    if not out.is_relative_to(ROOT/'evaluation_outputs'):
        raise RuntimeError('Place new SVG exports under evaluation_outputs/')
    sources = {}
    if args.input:
        args.input=args.input.resolve()
    for key in ('fp32','int8','qat','protocol'):
        path = getattr(args,key,None)
        if path:
            path = path.resolve()
            setattr(args,key,path)
            if not path.is_file():raise FileNotFoundError(path)
            sources[key] = dict(path=str(path),sha256=digest(path))
    if args.model in ('catsdogs','cup'):
        if not args.fp32 or not args.int8:
            raise RuntimeError('This model requires both --fp32 and --int8 checkpoint files')
        gen, head, quantized, svg, class_names = load_classifier(args.model,args.fp32,args.int8)
        default = ROOT/('models/cup/val_svg_batch' if args.model=='cup' else 'models/catsdogs/val_svg_batch_nearest')
        image = args.input or next(iter(sorted(default.glob('*.png'))))
        w,h = Image.open(image).size
        if args.model=='cup' and (w,h)!=(96,96):
            raise RuntimeError('Cup takes native 96x96 inputs')
        prefix = ''
        ids = list(gen.filter_chain_ids)
        if args.model=='catsdogs' and (w,h)!=(64,64):
            prefix = svg.build_resize_filter_xml(w,h,64,64)
            ids = ['resize-and-gray']+ids
        defs = eval_page.build_defs(gen,extra_prefix_xml=prefix,dpr=None)
        page = eval_page.build_eval_page(gen,[data_uri(image)],mode='logits',defs=defs,
            chain_ids=ids,canvas_w=w,canvas_h=h,source_w=w,source_h=h,
            tiles=[(0,0),(head.cols,0)],out_scale=float(quantized.classifier.scale),
            out_zp=int(quantized.classifier.zero_point),title=args.model+' supplied checkpoint',
            show_results=True)
        info = dict(model=args.model,input_image=str(image.resolve()),input_sha256=digest(image),
                    input_size=[w,h],class_names=class_names,output='two class logits')
    elif args.model=='face':
        if not args.fp32 or not args.qat or not args.protocol:
            raise RuntimeError('Face requires --fp32, --qat and a matching --protocol')
        import face
        ctx = face.build_face_context(protocol_path=args.protocol,fp32_checkpoint=args.fp32,qat_checkpoint=args.qat)
        gen,head,kp,kn,bias,resize,kit = face.build_scored_gen(ctx,args.identity)
        image = args.input or next(iter(sorted(Path(kit.DEMO_FACES_DIR).glob(args.identity+'_genuine_*.png'))))
        if Image.open(image).size != (178,218):
            raise RuntimeError('Face source must be 178x218 before native NEAREST resize')
        defs = eval_page.build_defs(gen,extra_prefix_xml=resize,dpr=None)
        page = eval_page.build_eval_page(gen,[data_uri(image)],mode='logits',defs=defs,
            chain_ids=['resize-and-gray']+list(gen.filter_chain_ids),canvas_w=178,canvas_h=218,
            source_w=178,source_h=218,tiles=[(0,0),(head.cols,0)],out_scale=1/255,out_zp=0,
            title='Face supplied checkpoint and enrolled head',show_results=True)
        info = dict(model='face',identity=args.identity,bias_shift=bias,
                    scaled_svg_threshold=ctx.protocol_heads[args.identity]['scaled_svg_threshold'],
                    input_image=str(image.resolve()),input_sha256=digest(image),output='positive and negative score tiles')
    else:
        if not args.model_dir:
            raise RuntimeError('Word Search requires --model-dir with its fitted manifest/kernels/thresholds')
        import wordsearch_graph as graph
        import xo_page
        base=args.model_dir.resolve()
        paths={key:base/name for key,name in [('manifest','manifest.json'),('kernels','split7x9_kernels.json'),('thresholds','per_word_thresholds.json')]}
        sources.update({key:dict(path=str(p),sha256=digest(p)) for key,p in paths.items()})
        manifest=json.loads(paths['manifest'].read_text())
        specs=json.loads(paths['kernels'].read_text())
        thresholds=json.loads(paths['thresholds'].read_text())['thresholds']
        defs=graph.combined_stripes_filter(manifest['bit_groups'],specs,thresholds)
        image=args.input or ROOT/'models/wordsearch/artifacts/canonical_600x800'/manifest['pages'][0]['image']
        if Image.open(image).size!=(600,800):raise RuntimeError('Word Search consumes frozen 600x800 rasters')
        payload=xo_page.payload_element(img_src=data_uri(image),w=600,h=800)
        page=xo_page.build_backdrop_page(defs=defs,chain_ids=['combined'],payload=payload,stage_w=600,
             stage_h=800,src_w=600,src_h=800,title='Word Search supplied fitted model')
        info=dict(model='wordsearch',bits=7,input_image=str(image.resolve()),input_sha256=digest(image),output='seven output stripes')
    out.mkdir(parents=True,exist_ok=False)
    (out/'index.html').write_text(page,encoding='utf-8')
    (out/'filters.svg').write_text('<svg xmlns="http://www.w3.org/2000/svg"><defs>'+defs+'</defs></svg>',encoding='utf-8')
    info.update(sources=sources,html_sha256=digest(out/'index.html'),svg_sha256=digest(out/'filters.svg'),
                measurement='compilation only; no new accuracy/timing/leakage result')
    (out/'compile.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',model=args.model,out=str(out),sources=sources),indent=2))


def main(model=None):
    p=argparse.ArgumentParser(description=__doc__)
    if model is None:p.add_argument('--model',choices=['catsdogs','cup','face','wordsearch'],required=True)
    else:p.set_defaults(model=model)
    p.add_argument('--fp32',type=Path)
    p.add_argument('--int8',type=Path)
    p.add_argument('--qat',type=Path)
    p.add_argument('--protocol',type=Path)
    p.add_argument('--model-dir',type=Path)
    p.add_argument('--identity',default='10000')
    p.add_argument('--input',type=Path)
    p.add_argument('--out',type=Path,required=True)
    if len(sys.argv) == 1:
        p.print_help()
        return
    export(p.parse_args())


if __name__=='__main__':main()
