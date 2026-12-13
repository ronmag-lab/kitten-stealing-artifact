/* Timing-only decoder. No victim text, screenshots, labels, or expected bits. */
window.decodePulseTiming = function(rows, seed=2702) {
    const groups={native:new Map(),flipped:new Map()};
    for(const row of rows) {
        if(!groups[row.action] || !Number.isFinite(Number(row.duration)))continue;
        const duration=Number(row.duration), key=String(row.pulseId);
        groups[row.action].set(key,Math.max(groups[row.action].get(key)||0,duration));
    }
    const values=Object.fromEntries(Object.entries(groups).map(([k,v])=>[k,[...v.values()]]));
    const median=xs=>{if(!xs.length)return null;const a=[...xs].sort((a,b)=>a-b),i=Math.floor(a.length/2);return a.length%2?a[i]:(a[i-1]+a[i])/2};
    // Vsync quantizes pulse peaks. Medians can tie even when one state has
    // consistently more delayed frames. Trim isolated stalls, then retain the
    // delay distribution instead of collapsing it to one refresh interval.
    const trimmedMean=xs=>{if(!xs.length)return null;const a=[...xs].sort((a,b)=>a-b),n=Math.floor(a.length*.1),kept=a.slice(n,a.length-n);return kept.reduce((s,v)=>s+v,0)/kept.length};
    const nativeMedianMs=median(values.native),flippedMedianMs=median(values.flipped);
    const nativeTrimmedMeanMs=trimmedMean(values.native),flippedTrimmedMeanMs=trimmedMean(values.flipped);
    const contrastMs=nativeTrimmedMeanMs===null||flippedTrimmedMeanMs===null?null:nativeTrimmedMeanMs-flippedTrimmedMeanMs;
    let state=seed>>>0||1;
    const random=()=>{state^=state<<13;state^=state>>>17;state^=state<<5;return (state>>>0)/4294967296};
    const minimumPulsesPerSide=10,resamples=500,minimumContrastMs=1;
    let confidenceContrast95Ms=null,predicted='unknown';
    if(values.native.length>=minimumPulsesPerSide&&values.flipped.length>=minimumPulsesPerSide) {
        const contrasts=[];
        for(let b=0;b<resamples;b++) {
            const n=Array.from({length:values.native.length},()=>values.native[Math.floor(random()*values.native.length)]);
            const f=Array.from({length:values.flipped.length},()=>values.flipped[Math.floor(random()*values.flipped.length)]);
            contrasts.push(trimmedMean(n)-trimmedMean(f));
        }
        contrasts.sort((a,b)=>a-b);
        confidenceContrast95Ms=[contrasts[Math.floor(.025*(resamples-1))],contrasts[Math.floor(.975*(resamples-1))]];
        if(confidenceContrast95Ms[0]>minimumContrastMs)predicted='one';
        else if(confidenceContrast95Ms[1]<-minimumContrastMs)predicted='zero';
    }
    return {decoder:'pulse-peak-trimmed-mean-bootstrap-v2',nativeMedianMs,flippedMedianMs,nativeTrimmedMeanMs,flippedTrimmedMeanMs,contrastMs,predicted,
        nativePulses:values.native.length,flippedPulses:values.flipped.length,
        confidenceContrast95Ms,minimumPulsesPerSide,minimumContrastMs,resamples};
};
