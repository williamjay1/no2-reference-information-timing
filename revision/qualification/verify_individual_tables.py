"""Verify the supplementary per-device sheet and effect sizes from issued choices and matched losses."""
from pathlib import Path
import pandas as pd,numpy as np
def verify(base):
    from importlib.util import spec_from_file_location,module_from_spec
    path=base/'score_external.py';sp=spec_from_file_location('external_score_helper',path);mod=module_from_spec(sp);sp.loader.exec_module(mod)
    folder=base/'evaluation';g=pd.read_csv(folder/'device_decisions_and_outcomes.csv')
    table=pd.read_csv(folder/'full_vs_mechanisms.csv')
    for row in table.itertuples():
        group=g[(g.kind==row.kind)&g.evaluable].copy()
        if row.study!='combined':group=group[group.study==row.study]
        if not len(group):continue
        cols=['P','F','clock','shared_offset']
        for key in cols:group[key]=np.log(group.RMSE_D/group['RMSE_'+key])
        vals=mod.grouped_bounds(group,cols)
        for k,v in vals.items():assert np.isclose(v,getattr(row,k)),(row.kind,row.study,k,v,getattr(row,k))
        assert len(group)==row.n and ((group.clock<0)&(group.shared_offset<0)).sum()==row.n_both
    cards=pd.read_csv(folder/'first_transfer_device_cards.csv')
    u=cards.merge(g[g.kind=='first_move'],on=['study','physical_id'],validate='one_to_one',suffixes=('_card',''))
    assert len(u)==39
    for key in ['RMSE_P','RMSE_D','RMSE_clock','RMSE_shared_offset']:
        assert np.allclose(u[key+'_card'],u[key],atol=1e-6,equal_nan=True),key
    s=u[u.evaluable].copy()
    assert np.array_equal(s.lower_error_schedule=='H240',s.RMSE_D<s.RMSE_P)
    assert np.array_equal(s.lower_error_update=='full device update',s.RMSE_D<s.RMSE_shared_offset)
    assert np.array_equal(s.update_correct=='yes',s.update_prediction==s.lower_error_update)
    assert np.array_equal(s.schedule_correct=='yes',s.schedule_prediction==s.lower_error_schedule)
    print('All 39 device entries and source-specific and pooled dimensionless contrasts checked',flush=True)
if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('folder',type=Path)
    verify(ap.parse_args().folder.resolve())
