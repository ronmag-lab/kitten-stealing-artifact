"""Resolve actual installed font files without requiring Linux tools on Windows."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
from fontTools.ttLib import TTFont
from font_profiles import identity

def normal(value):return ''.join(c for c in value.casefold() if c.isalnum())

def font_names(path):
    with TTFont(path,fontNumber=0,lazy=True) as font:
        table=font['name']
        families={table.getDebugName(i) for i in [1,16] if table.getDebugName(i)}
        style=table.getDebugName(17) or table.getDebugName(2) or ''
        postscript={n.toUnicode() for n in table.names if n.nameID==6}
    return families,style,postscript

def postscript_names(path):return sorted(font_names(Path(path))[2])

def candidates(family):
    if os.name=='nt':
        import winreg
        system=Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'
        local=Path(os.environ.get('LOCALAPPDATA',str(Path.home()/'AppData/Local')))/'Microsoft/Windows/Fonts'
        for hive in [winreg.HKEY_CURRENT_USER,winreg.HKEY_LOCAL_MACHINE]:
            try:
                with winreg.OpenKey(hive,r'SOFTWARE\Microsoft\Windows NT\CurrentVersion\Fonts') as key:
                    for i in range(winreg.QueryInfoKey(key)[1]):
                        name,value,_=winreg.EnumValue(key,i)
                        label=name.split(' (')[0]
                        if normal(label) not in {normal(family),normal(family)+'regular'}:continue
                        if not isinstance(value,str):continue
                        path=Path(os.path.expandvars(value))
                        if path.is_absolute():yield path
                        else:
                            yield local/path
                            yield system/path
            except FileNotFoundError:
                continue
    elif shutil.which('fc-match'):
        try:
            text=subprocess.check_output(['fc-match','-f','%{file}',family],text=True).strip()
            if text:yield Path(text)
        except subprocess.SubprocessError:
            pass
    roots=[Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts',
           Path('/usr/share/fonts'),Path('/usr/local/share/fonts'),Path.home()/'.local/share/fonts',
           Path('/System/Library/Fonts'),Path('/Library/Fonts'),Path.home()/'Library/Fonts']
    for root in roots:
        if root.is_dir():
            for path in root.rglob('*'):
                if path.suffix.lower() in {'.ttf','.otf','.ttc'}:yield path

def discover(family,expected_sha=None):
    seen=set()
    for path in candidates(family):
        if path in seen or not path.is_file():continue
        seen.add(path)
        try:families,style,_=font_names(path)
        except Exception:continue
        if normal(family) not in {normal(name) for name in families}:continue
        if normal(style) not in {'regular','roman','normal','book'}:continue
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        if expected_sha is not None and digest!=expected_sha:
            continue
        return dict(family=family,resolved_family=next(n for n in families if normal(n)==normal(family)),
            file=str(path),sha256=digest,font_size_px=16)
    raise RuntimeError('No matching installed regular font file: '+family)

def check(profile):return dict(status='PASS',**discover(profile['family'],identity(profile)['sha256']))
