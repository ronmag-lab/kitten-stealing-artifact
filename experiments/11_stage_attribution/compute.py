"""Recalculate matched stage results from archived measurements."""
import argparse
import collections
import csv
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--plot', action='store_true', help='also export stage-transition plots')
    args=ap.parse_args()
    if args.out.exists(): raise RuntimeError('Choose a fresh output directory')
    recorded = ROOT / 'experiments/11_stage_attribution/analysis'
    with (recorded / 'matched_cases.csv').open(encoding='utf-8', newline='') as archive:
        rows = list(csv.DictReader(archive))
    original = json.loads((recorded / 'summary.json').read_text(encoding='utf-8'))
    stages=['fp32_dec','int8_dec','filter_dec','recovered_dec']
    labels=['FP32','INT8','Captured filter','Recovered']
    def outcome(r,k):
        v=r[k]
        if r['study']=='gpu_text_linux' and k in ('fp32_dec','int8_dec'): return 'not applicable'
        return ('unknown' if k=='recovered_dec' else 'unobserved') if v in ('','None','null') else 'unknown' if int(v)<0 else 'correct' if int(v)==int(r['truth']) else 'wrong'
    states=['correct','wrong','unknown','unobserved','not applicable']
    flows=[]
    for study in sorted({r['study'] for r in rows}):
        group=[r for r in rows if r['study']==study]
        if len(group)!=100 or len({r['index'] for r in group})!=100: raise RuntimeError('Expected 100 unique matched cases')
        for a,b in zip(stages,stages[1:]):
            counts=collections.Counter((outcome(r,a),outcome(r,b)) for r in group)
            for (x,y),n in sorted(counts.items()): flows.append(dict(study=study,source=a,source_outcome=x,target=b,target_outcome=y,count=n))
    groups = {study: [r for r in rows if r['study'] == study] for study in
              ('gpu_face_linux', 'gpu_text_linux', '2h2b_amd', '2h2b_intel')}

    face_reference = 'gpu_face_linux'
    face_studies = {face_reference, '2h2b_amd', '2h2b_intel'}
    for study in ('2h2b_amd', '2h2b_intel'):
        if any(r['filter_dec'] for r in groups[study]):
            raise RuntimeError(f'Unexpected destination SVG measurement in {study}')
    if any(not r['filter_dec'] for r in groups[face_reference]):
        raise RuntimeError('Incomplete shared Face SVG reference')

    stage_counts = {}
    for study, group in groups.items():
        svg_source = face_reference if study in face_studies else study
        stage_counts[study] = {
            'inputs': len(group),
            'fp32_correct': sum(outcome(r, 'fp32_dec') == 'correct' for r in group) if study in face_studies else None,
            'int8_correct': sum(outcome(r, 'int8_dec') == 'correct' for r in group) if study in face_studies else None,
            'svg_correct': sum(outcome(r, 'filter_dec') == 'correct' for r in groups[svg_source]),
            'readout_correct': sum(outcome(r, 'recovered_dec') == 'correct' for r in group),
            'svg_source': svg_source,
            'svg_measured_in_this_run': svg_source == study,
        }

    if stage_counts != original['table5b_stage_counts']:
        raise RuntimeError('Recomputed stage counts differ from the reference summary')

    args.out.mkdir(parents=True)
    for name,data in [('matched_cases.csv',rows),('flows.csv',flows)]:
        with (args.out/name).open('w',newline='') as f:
            w=csv.DictWriter(f,data[0]);w.writeheader();w.writerows(data)
    if args.plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.path import Path as MPath
        from matplotlib.patches import PathPatch,Rectangle
        fig,axes=plt.subplots(4,1,figsize=(11,16))
        colors={'correct':'#24845e','wrong':'#c45449','unknown':'#b58a28','unobserved':'#a1a7ad','not applicable':'#b4bac6'}
        for ax,study in zip(axes,sorted({r['study'] for r in rows})):
            group=[r for r in rows if r['study']==study]
            pos={}; counts={}
            for i,k in enumerate(stages):
                c=collections.Counter(outcome(r,k) for r in group); y=0
                for state in states:
                    pos[i,state]=y;counts[i,state]=c[state]
                    if c[state]:
                        ax.add_patch(Rectangle((i-.025,y),.05,c[state],color=colors[state]))
                        ax.text(i+.04,y+c[state]/2,f'{state} {c[state]}',fontsize=8,va='center')
                    y+=c[state]+5
            for i,(a,b) in enumerate(zip(stages,stages[1:])):
                source=collections.Counter();target=collections.Counter()
                for f in [f for f in flows if f['study']==study and f['source']==a]:
                    x,y,n=f['source_outcome'],f['target_outcome'],f['count']
                    lo=pos[i,x]+source[x];hi=pos[i+1,y]+target[y];source[x]+=n;target[y]+=n
                    verts=[(i+.025,lo),(i+.48,lo),(i+.52,hi),(i+.975,hi),(i+.975,hi+n),(i+.52,hi+n),(i+.48,lo+n),(i+.025,lo+n),(i+.025,lo)]
                    codes=[MPath.MOVETO]+[MPath.CURVE4]*3+[MPath.LINETO]+[MPath.CURVE4]*3+[MPath.CLOSEPOLY]
                    ax.add_patch(PathPatch(MPath(verts,codes),facecolor=colors[x],alpha=.35,edgecolor='none'))
            ax.set(xlim=(-.15,3.6),ylim=(-12,125),xticks=range(4),xticklabels=labels,yticks=[])
            ax.invert_yaxis();ax.set_title(study+' — 100 matched cases',loc='left',fontsize=11)
            for spine in ax.spines.values():spine.set_visible(False)
        fig.suptitle('Captured stage outcomes: missing observations remain explicit',fontsize=14)
        fig.tight_layout(rect=(0,0,1,.97))
        for ext in ('png','svg'):fig.savefig(args.out/('stage_sankey.'+ext),dpi=180)
    report = {**original, 'cases': len(rows), 'studies': len(groups)}
    report['table5b_stage_counts'] = stage_counts
    (args.out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
