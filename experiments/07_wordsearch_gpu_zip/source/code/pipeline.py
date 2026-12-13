"""Browser helpers for font-bank collection; shared with the live text protocol."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'_shared/wordsearch'))
from text_browser import browser
from public_layout import paint
