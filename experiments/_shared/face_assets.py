"""One canonical copy of the original Face graphs and victim inputs."""
from pathlib import Path
COMMON=Path(__file__).resolve().parent/'face_bundle'

def asset(base, relative):
    relative=Path(relative)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Asset path must stay inside the bundle')
    local=base/relative
    return local if local.is_file() else COMMON/relative

def verify_common():
    if not (COMMON/'manifest.json').is_file() or not (COMMON/'victim'/'images').is_dir():
        raise RuntimeError('Shared Face inputs missing; extract the restricted-data archive at the artifact root')
