"""Run only this experiment. See experiments/README.md for the experiment index."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"_shared"))
from experiment import main
if __name__=="__main__":main(Path(__file__).resolve().parent)
