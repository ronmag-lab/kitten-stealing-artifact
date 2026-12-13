"""Original kernel serialization helper only; no legacy one-word learner."""
import numpy as np
from vendor.svg_core import unsplit_block

def export(weights,base):
    blocks=[]
    for w,block in zip(weights,base['blocks']):
        old=unsplit_block(block);scale=old['max']
        # Same function represented in the original numeric units: multiply
        # numerator and divisor by the SAME original divisor, no response gain.
        text=' '.join(f'{v:.3f}' for v in np.flip(w.reshape(9,28)*scale).flatten())
        blocks.append(dict(k=text,max=scale,dx=block['dx'],patch_w=28,kernel_h=9))
    return dict(blocks=blocks)
