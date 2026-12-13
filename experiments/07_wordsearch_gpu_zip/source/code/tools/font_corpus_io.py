"""Reconstruct exact font crops from full saved grid pages with SHA checks."""
import hashlib
import io
import numpy as np
from PIL import Image


def samples(source,rows):
    page=None;canvas=None
    for row in rows:
        if row['page']!=page:
            page=row['page'];canvas=Image.open(source/'captures'/f'{page:04}.png').convert('L')
        crop=canvas.crop(row['box']);encoded=io.BytesIO();crop.save(encoded,format='PNG')
        if hashlib.sha256(encoded.getvalue()).hexdigest()!=row['sha256']:
            raise RuntimeError('Saved full-page font pixels differ from recorded crop: '+row['file'])
        yield row,np.asarray(crop)
