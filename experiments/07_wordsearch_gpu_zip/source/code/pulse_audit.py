"""Independent Python replay of the unchanged seeded JS RAF decoder."""
import csv
import math
from collections import defaultdict


def trimmed_mean(values):
    if not values:return None
    values=sorted(values);trim=len(values)//10;kept=values[trim:len(values)-trim]
    return sum(kept)/len(kept)


def decode(rows,seed=2702):
    groups={'native':{},'flipped':{}}
    for row in rows:
        side=row.get('action')
        try:value=float(row['duration'])
        except (KeyError,ValueError,TypeError):continue
        if side not in groups or not math.isfinite(value):continue
        key=str(row.get('pulseId'))
        groups[side][key]=max(groups[side].get(key,0),value)
    values={k:list(v.values()) for k,v in groups.items()}
    means={k:trimmed_mean(v) for k,v in values.items()}
    contrast=None if None in means.values() else means['native']-means['flipped']
    state=int(seed)&0xffffffff or 1
    def random():
        nonlocal state
        state^=(state<<13)&0xffffffff;state^=state>>17;state^=(state<<5)&0xffffffff;state&=0xffffffff
        return state/4294967296
    ci=None;predicted='unknown'
    if min(len(v) for v in values.values())>=10:
        contrasts=[]
        for _ in range(500):
            n=[values['native'][int(random()*len(values['native']))] for _ in values['native']]
            f=[values['flipped'][int(random()*len(values['flipped']))] for _ in values['flipped']]
            contrasts.append(trimmed_mean(n)-trimmed_mean(f))
        contrasts.sort();ci=[contrasts[math.floor(.025*499)],contrasts[math.floor(.975*499)]]
        if ci[0]>1:predicted='one'
        elif ci[1]<-1:predicted='zero'
    return dict(predicted=predicted,nativeTrimmedMeanMs=means['native'],flippedTrimmedMeanMs=means['flipped'],contrastMs=contrast,
                confidenceContrast95Ms=ci,nativePulses=len(values['native']),flippedPulses=len(values['flipped']))


def read_csv(path):
    with path.open(encoding='utf-8',newline='') as f:raw=list(csv.DictReader(f))
    if not raw or not all(r['Color']=='hidden' for r in raw):raise RuntimeError('Raw timing CSV must contain hidden labels only')
    pulses=defaultdict(list)
    for row in raw:
        if row['Action'] not in ['native','flipped'] or row['Seed']!='1' or row['ZipVariant'] not in ['1','2']:
            raise RuntimeError('Unexpected pulse action, seed or filter variant')
        if not math.isfinite(float(row['Duration_ms'])) or float(row['Duration_ms'])<0:raise RuntimeError('Invalid RAF duration')
        pulses[(row['Action'],row['PulseId'])].append(int(row['FramesSinceInvalidation']))
    if any(sorted(frames)!=list(range(1,8)) for frames in pulses.values()):raise RuntimeError('Incomplete or duplicate seven-RAF pulse')
    return [dict(action=r['Action'],pulseId=r['PulseId'],duration=float(r['Duration_ms'])) for r in raw]


def compare(replayed,summary,tolerance=.0002):
    for key in ['predicted','nativePulses','flippedPulses']:
        if replayed[key]!=summary[key]:raise RuntimeError('CSV replay disagrees: '+key)
    for key in ['nativeTrimmedMeanMs','flippedTrimmedMeanMs','contrastMs']:
        a,b=replayed[key],summary[key]
        if (a is None)!=(b is None) or a is not None and abs(a-b)>tolerance:raise RuntimeError('CSV arithmetic differs: '+key)
    a,b=replayed['confidenceContrast95Ms'],summary['confidenceContrast95Ms']
    if (a is None)!=(b is None) or a is not None and any(abs(x-y)>tolerance for x,y in zip(a,b)):
        raise RuntimeError('CSV bootstrap interval differs')
