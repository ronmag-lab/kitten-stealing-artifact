"""Collect inference timing using the original same-origin and RAF drivers."""
import argparse
import subprocess
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
PYTHON=sys.executable
PROTOCOL=ROOT/'models/face/face_fixed_fpr_results_1e-1_86% TPR.zip'
FACE_MANIFEST=ROOT/'experiments/_shared/samples/face_attack_manifest_200.json'
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['same-origin','cross-origin'])
    parser.add_argument('--model',required=True,choices=['cup','catsdogs','face','wordsearch'])
    parser.add_argument('--n',type=int,default=100)
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--window-x',type=int,default=0)
    parser.add_argument('--window-y',type=int,default=0)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    args.out=args.out.resolve()
    if args.n<1 or args.repeats<1:parser.error('Use positive population/repeat counts')
    if not args.out.is_relative_to(ROOT/'evaluation_outputs') or args.out.exists():
        parser.error('Use a fresh output under evaluation_outputs/')
    if args.command == "same-origin":
        if args.model == "wordsearch":
            command = [PYTHON, str(ROOT / "experiments/_shared/wordsearch/bench_xo_text.py"),
                       "--origin", "same", "--timing-only", "--n", str(args.n),
                       "--window-x", str(args.window_x), "--window-y", str(args.window_y),
                       "--out", str(args.out)]
        else:
            model = "catsdogs_nearest" if args.model == "catsdogs" else args.model
            command = [PYTHON, str(ROOT / 'experiments/_shared/analysis/timing_sameorigin.py'),
                       "--model", model, "--n", str(args.n), "--repeats", str(args.repeats),
                       "--arm", "blob-svg",
                       "--window-x", str(args.window_x), "--window-y", str(args.window_y),
                       "--out", str(args.out)]
            if args.model == "face":
                command += ["--protocol", str(PROTOCOL), "--manifest", str(FACE_MANIFEST)]
    elif args.command == "cross-origin":
        if args.model == "wordsearch":
            command = [PYTHON, str(ROOT / "experiments/_shared/wordsearch/bench_xo_text.py"),
                       "--origin", "cross", "--timing-only", "--n", str(args.n),
                       "--window-x", str(args.window_x), "--window-y", str(args.window_y),
                       "--out", str(args.out)]
        elif args.model == "face":
            command = [PYTHON, str(ROOT / 'experiments/_shared/xo/run_xo_face.py'),
                       "--protocol", str(PROTOCOL), "--manifest", str(FACE_MANIFEST),
                       "--arm", "cross-origin", "--limit", str(args.n),
                       "--window-x", str(args.window_x), "--window-y", str(args.window_y),
                       "--out", str(args.out)]
        else:
            model = "catsdogs_nearest" if args.model == "catsdogs" else args.model
            command = [PYTHON, str(ROOT / 'experiments/_shared/analysis/bench_xo.py'),
                       "--model", model, "--n", str(args.n),
                       "--window-x", str(args.window_x), "--window-y", str(args.window_y),
                       "--out", str(args.out)]
    print(subprocess.list2cmdline(command),flush=True)
    if not args.dry_run:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        subprocess.run(command,cwd=ROOT,check=True)
if __name__=='__main__':main()
