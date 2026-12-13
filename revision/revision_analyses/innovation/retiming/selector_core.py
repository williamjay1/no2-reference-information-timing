"""Covariance comparison for future placements, with legal delivery and no future readings."""
import numpy as np
from numba import njit
from revision6_contract_controller import _cov_advance, _cov_observe, _quadratic


@njit(cache=True)
def score_offsets(phi, valid, ready, anchors, Fs, Qs, rs, weights, setup, query, nominal,
                  t, width, offsets, horizon, delay):
    """All variations are scored at t on exactly the same future output times."""
    nd, n, features = phi.shape
    out = np.zeros(len(offsets))
    total_weight = 0.
    for d in range(nd):
        if t-delay < ready[d] or not valid[d,t]:
            continue
        total_weight += weights[d]
        F, Q = Fs[d], Qs[d]
        scales = F ** delay
        lags = (horizon + 24, horizon + 48, horizon + 120)
        valid_origins = [t-lag for lag in lags if t-lag-delay >= 0]
        if not valid_origins:
            valid_origins.append(-1)
        for origin in valid_origins:
            P = anchors[d].copy()
            paths = np.empty((len(offsets),len(F),len(F)))
            for a in range(len(offsets)):
                paths[a] = P
            hf, h = np.ones(features+1), np.ones(features+1)
            for j in range(horizon+1):
                if j:
                    _cov_advance(P,F,Q)
                    for a in range(len(offsets)):
                        _cov_advance(paths[a],F,Q)
                ref = origin+j if j > 0 and origin >= 0 else -1
                for f in range(features):
                    hf[f] = phi[d,ref,f] if ref>=0 and valid[d,ref] else phi[d,t,f]
                if j:
                    g = hf*scales
                    baseline_var = _quadratic(P,g)
                    for a in range(len(offsets)):
                        variance_gain = max(baseline_var-_quadratic(paths[a],g),0.)
                        out[a] += weights[d]*variance_gain / (horizon*len(valid_origins))
                u = t-delay+j
                if u < ready[d] or u >= n:
                    continue
                if u < t:
                    if not valid[d,u]:
                        continue
                    h[:-1] = phi[d,u]
                else:
                    ref = origin-delay+j if u > t and origin >= 0 else -1
                    for f in range(features):
                        h[f] = phi[d,ref,f] if ref>=0 and valid[d,ref] else phi[d,t,f]
                # Only other windows' nominal slots are common. Later reservations
                # are known here, but their later retiming decisions are not.
                common = setup[u] or (u < t and query[u]) or (u >= t+width and nominal[u])
                if common:
                    _cov_observe(P,h,rs[d])
                for a in range(len(offsets)):
                    if common or t+offsets[a] <= u < t+offsets[a]+width:
                        _cov_observe(paths[a],h,rs[d])
    if total_weight:
        out /= total_weight
    return out


@njit(cache=True)
def choose_calendar(phi, valid, ready, P0, Fs, Qs, rs, weights, label_exists,
                    setup, nominal, starts, widths, legal, horizon, delay):
    n=phi.shape[1]
    query=np.zeros(n,np.bool_)
    offsets=np.array([0,6,12,18,24])
    choices=np.zeros(len(starts),np.int64)
    scores=np.full((len(starts),len(offsets)),np.nan)
    P=P0.copy()
    h=np.ones(phi.shape[2]+1)
    index=0
    for t in range(n):
        u=t-delay
        for d in range(len(ready)):
            if u>=ready[d]:
                _cov_advance(P[d],Fs[d],Qs[d])
        if index<len(starts) and starts[index]==t:
            opts=offsets[legal[index]]
            vals=score_offsets(phi,valid,ready,P,Fs,Qs,rs,weights,setup,query,nominal,
                               t,widths[index],opts,horizon,delay)
            best=0
            maximum=np.max(vals)
            for k in range(len(vals)):
                if vals[k]>=maximum-1e-10:
                    best=k
                    break
            chosen=opts[best]
            choices[index]=chosen
            for k in range(len(opts)):
                scores[index,opts[k]//6]=vals[k]
            query[t+chosen:t+chosen+widths[index]]=True
            index+=1
        # label_exists[u] is first inspected AFTER the action at release hour t.
        if u>=0 and (setup[u] or query[u]) and label_exists[u]:
            for d in range(len(ready)):
                if u>=ready[d] and valid[d,u]:
                    h[:-1]=phi[d,u]
                    _cov_observe(P[d],h,rs[d])
    return query,choices,scores
