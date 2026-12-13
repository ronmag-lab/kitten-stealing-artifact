"""Same28x9/min-block architecture with streamed global hard-negative mining."""
import heapq
import time
import cv2
import numpy as np
import torch
from font_training_common import save
from vendor.svg_core import unsplit_block
from refit_word import export


class Detector:
    def __init__(self,spec):
        self.blocks=spec['blocks']
        self.kernels=[(np.flip(np.array(b['k'].split(),np.float32).reshape(9,28))/b['max'],b['dx']) for b in self.blocks]

    def peak(self,image):
        ink=(255-image.astype(np.float32))/255;minimum=None
        for kernel,dx in self.kernels:
            response=cv2.filter2D(ink,-1,kernel,borderType=cv2.BORDER_CONSTANT)
            np.clip(response,0,1,out=response)
            if dx:
                if dx>=image.shape[1]:response.fill(0)
                else:
                    response[:,:image.shape[1]-dx]=response[:,dx:];response[:,image.shape[1]-dx:]=0
            minimum=response if minimum is None else np.minimum(minimum,response)
        flat=int(minimum.argmax());y,x=divmod(flat,image.shape[1])
        return float(minimum[y,x]),y,x

    def features(self,image,y,x):
        ink=(255-image.astype(np.float32))/255
        padded=np.pad(ink,((4,4),(14,14+max(b['dx'] for b in self.blocks))))
        return np.stack([padded[y:y+9,x+b['dx']:x+b['dx']+28].flatten() for b in self.blocks])

    def mine(self,pairs,top=None):
        scores=[None]*len(pairs);heap=[];features=[]
        if top is None:
            for i,(_,image) in enumerate(pairs):
                score,y,x=self.peak(image);scores[i]=score;features.append(self.features(image,y,x))
        else:
            # max(min(block responses)) <= max(first block response). This
            # label-independent upper bound certifies the complete pool maximum.
            kernel,dx=self.kernels[0];bounds=[]
            for i,(_,image) in enumerate(pairs):
                ink=(255-image.astype(np.float32))/255
                response=cv2.filter2D(ink,-1,kernel,borderType=cv2.BORDER_CONSTANT)
                upper=float(np.clip(response[:,dx:],0,1).max()) if dx<image.shape[1] else 0.
                bounds.append((upper,i))
            bounds.sort(reverse=True);best=-float('inf');evaluated=0;remaining=0.
            for upper,i in bounds:
                if evaluated>=top and upper+2e-6<=best:
                    remaining=upper;break
                score,y,x=self.peak(pairs[i][1]);scores[i]=score;best=max(best,score);evaluated+=1
                if len(heap)<top:heapq.heappush(heap,(score,i,y,x))
                elif score>heap[0][0]:heapq.heapreplace(heap,(score,i,y,x))
            heap.sort(reverse=True)
            features=[self.features(pairs[i][1],y,x) for score,i,y,x in heap]
            self.last_certificate=dict(pool_size=len(pairs),exact_evaluated=evaluated,largest_unscored_upper_bound=remaining,
                                       exact_max_score=best,global_max_certified=remaining<=best+2e-6)
        return np.stack(features),scores,heap


def learn_global(base,positives,negatives,out):
    initial=[]
    for b in base['blocks']:
        old=unsplit_block(b);initial.append(np.flip(np.array(old['k'].split(),np.float32).reshape(9,28)).flatten()/old['max'])
    w=torch.nn.Parameter(torch.tensor(np.stack(initial)));t=torch.nn.Parameter(torch.tensor(.8));original=w.detach().clone()
    optimizer=torch.optim.Adam([w,t],lr=.001);history=[];xp_all=[];xn_all=[];best=None;best_gap=-float('inf');start=time.monotonic()
    spec=export(w.detach().numpy(),base)
    for round_index in range(13):
        detector=Detector(spec);xp,ps,_=detector.mine(positives);xn,ns,hard=detector.mine(negatives,top=512)
        nmax=max(v for v in ns if v is not None);gap=min(ps)-nmax
        row=dict(round=round_index,positive_min=min(ps),negative_max=nmax,margin=gap,seconds=time.monotonic()-start,
                 hardest_negative=negatives[hard[0][1]][0],negative_pool=len(negatives),certificate=detector.last_certificate)
        history.append(row);save(out/'progress.json',dict(history=history))
        print(out.name,'round',round_index,'margin',round(gap,6),'negative',row['hardest_negative']['word'],flush=True)
        if gap>best_gap:best_gap=gap;best=dict(spec=spec,ps=ps,ns=ns,certificate=detector.last_certificate)
        if gap>=.06 or round_index==12:break
        xp_all.append(xp);xn_all.append(xn);pos=torch.tensor(np.concatenate(xp_all));neg=torch.tensor(np.concatenate(xn_all))
        for _ in range(350):
            optimizer.zero_grad();p=torch.einsum('nbd,bd->nb',pos,w).amin(dim=1);n=torch.einsum('nbd,bd->nb',neg,w).amin(dim=1)
            violations=torch.relu(n-t+.045)
            loss=4*torch.relu(t+.045-p).square().mean()+torch.topk(violations,k=min(128,len(violations))).values.square().mean()+.02*(w-original).square().mean()
            loss.backward();optimizer.step()
            with torch.no_grad():t.clamp_(.15,.85);w.sub_(w.mean(dim=1,keepdim=True));w.clamp_(-.25,.25)
        spec=export(w.detach().numpy(),base)
    ps=best['ps'];ns=best['ns']
    nmax=max(v for v in ns if v is not None)
    summary=dict(status='PASS' if best_gap>=.02 else 'FAIL',positive_min=min(ps),negative_max=nmax,margin=best_gap,
                 threshold=(min(ps)+nmax)/2,positive_cases=len(positives),negative_cases=len(negatives),certificate=best['certificate'],
                 scope='Global independent font-only negative pool; streamed top512hard mining; original architecture/loss/numeric gate',seconds=time.monotonic()-start)
    save(out/'summary.json',summary)
    save(out/'diagnostics.json',dict(positive_worst=[dict(score=ps[j],case=positives[j][0]) for j in np.argsort(ps)[:20]],
                                   negative_worst=[dict(score=ns[j],case=negatives[j][0]) for j in sorted((i for i,v in enumerate(ns) if v is not None),key=lambda i:ns[i],reverse=True)[:20]]))
    return best['spec'],summary
