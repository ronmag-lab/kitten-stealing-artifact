"""Explicit per-font model identity. Never accept a different font by fallback."""
import hashlib
import json
from pathlib import Path
import re
import subprocess

TIMES=dict(family='Times New Roman',sha256='931c5de5c70401d9324d5014c123802b4fb753000360ceb2f56c589403cd58c5',font_size_px=16)


def identity(profile):
    if not profile.get('family') or not re.fullmatch('[0-9a-f]{64}',profile.get('sha256','')):raise RuntimeError('Explicit font family and font-file SHA256 are required')
    if profile.get('font_size_px')!=16:raise RuntimeError('This architecture uses16pxfont inputs')
    return {k:profile[k] for k in ['family','sha256','font_size_px']}


def discover(family,expected_sha=None):
    import sys
    helper=Path(__file__).resolve().parents[4]/'experiments/_shared/wordsearch'
    sys.path.insert(0,str(helper))
    from native_fonts import discover as native_discover
    return native_discover(family,expected_sha)


def postscript_names(path):
    import sys
    helper=Path(__file__).resolve().parents[4]/'experiments/_shared/wordsearch'
    sys.path.insert(0,str(helper))
    from native_fonts import postscript_names as native_names
    return native_names(path)



def check(profile):return dict(status='PASS',**discover(profile['family'],identity(profile)['sha256']))


def validate_bank(profile,summary,targets):
    """A new font cannot silently retain the other126Times templates."""
    identity(profile)
    if summary.get('status')!='PASS':raise RuntimeError('Font-only calibration has unresolved failures')
    if summary.get('font_profile') is not None and identity(summary['font_profile'])!=identity(profile):raise RuntimeError('Model and calibration refer to different font files/families')
    if profile['sha256']!=TIMES['sha256'] or profile['family']!=TIMES['family']:
        if summary.get('font_profile') is None:raise RuntimeError('New-font calibration must identify its captured font')
        if set(summary.get('calibrated_targets',[]))!=set(targets):raise RuntimeError('A new font requires all127targets regenerated/calibrated; a mentioning-only Times refit is insufficient')
