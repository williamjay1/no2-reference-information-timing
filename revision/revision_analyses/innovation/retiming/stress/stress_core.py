"""Random-availability extension of the reserved-window selector; no unreleased lags enter its score."""
import numpy as np
from numba import njit
from revision6_contract_controller import _cov_advance, _cov_observe
from selector_core import score_offsets


@njit(cache=True)
def decide(phi,valid,ready,P0,Fs,Qs,rs,weights,finite,setup,nominal,starts,widths,legal,
           order,pointers,horizon,assumed,maximum):
    n=phi.shape[1]
    q=np.zeros(n,np.bool_)
    seen=np.zeros(n,np.bool_);usable=np.zeros(n,np.bool_)
    shifts=np.zeros(len(starts),np.int64)
    scores=np.full((len(starts),5),np.nan)
    all_offsets=np.array([0,6,12,18,24])
    allowable_ready=ready+(maximum-assumed)
    i=0
    h=np.ones(phi.shape[2]+1)
    for t in range(n):
        if i<len(starts) and t==starts[i]:
            a=t-assumed
            # State at event a before its own update. Each refilter receives only
            # notifications already processed at the end of clocks less than t.
            P=P0.copy()
            for d in range(len(ready)):
                if t<ready[d]+maximum or not valid[d,t]:
                    continue
                for u in range(ready[d],a+1):
                    _cov_advance(P[d],Fs[d],Qs[d])
                    if u<a and usable[u] and valid[d,u]:
                        h[:-1]=phi[d,u]
                        _cov_observe(P[d],h,rs[d])
            pastq=q.copy();commons=setup.copy()
            for u in range(max(0,a),t):
                if seen[u] and not usable[u]:
                    pastq[u]=False;commons[u]=False
            offsets=all_offsets[legal[i]]
            vals=score_offsets(phi,valid,allowable_ready,P,Fs,Qs,rs,weights,commons,pastq,
                               nominal,t,widths[i],offsets,horizon,assumed)
            biggest=np.max(vals);choice=0
            for j in range(len(offsets)):
                scores[i,offsets[j]//6]=vals[j]
            for j in range(len(offsets)):
                if vals[j]>=biggest-1e-10:
                    choice=offsets[j];break
            shifts[i]=choice
            q[t+choice:t+choice+widths[i]]=True
            i+=1
        for k in range(pointers[t],pointers[t+1]):
            u=order[k]
            if q[u] or setup[u]:
                seen[u]=True
                usable[u]=finite[u]
    return q,shifts,scores
