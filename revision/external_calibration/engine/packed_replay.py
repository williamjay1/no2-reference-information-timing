"""Run the sealed engine with one outcome-independent calendar packing correction."""
import warnings
import numpy as np
import replay
from fixed_schedules import fixed_site_mask as archived_phase_zero

def certified_phase_zero(n,origin,initmask,budget=48,block=672,max_starts=4,phase=0,seed=None):
    try:
        return archived_phase_zero(n,origin,initmask,budget,block,max_starts,phase,seed)
    except RuntimeError:
        if phase!=0 or seed is not None:raise
    query=np.zeros(n,bool);audit=[]
    for left in range(origin,n,block):
        right=min(n,left+block);span=right-left
        setup=initmask[left:right]
        try:
            q,ledger=archived_phase_zero(span,0,setup,budget,block,max_starts,phase,seed)
            query[left:right]=q
            audit.extend([{**row,"left":left+row["left"],"right":left+row["right"]} for row in ledger])
        except RuntimeError:
            available=~setup
            cap=min(budget*span//block,int(available.sum()))
            starts=int((available&~np.r_[False,available[:-1]]).sum())
            if cap!=int(available.sum()) or starts>max_starts:raise
            query[left:right]=available
            audit.append(dict(left=left,right=right,target=cap,actual=cap,starts=starts,
                              resolution="unique_feasible_mask"))
    return query,audit

if __name__=="__main__":
    replay.fixed_site_mask=certified_phase_zero
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message="All-NaN slice encountered")
        warnings.filterwarnings("ignore",message="Degrees of freedom <= 0")
        replay.main()

