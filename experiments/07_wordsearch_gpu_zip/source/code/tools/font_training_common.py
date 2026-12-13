from pathlib import Path
import sys
RUNTIME=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(RUNTIME));sys.path.insert(0,str(RUNTIME/'generation_project'))
from common import load,save,sha
