"""Check the reported replay summaries directly against saved rows and calendars."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd

def verify(root):
    table = pd.read_csv(root / 'instrument_metrics.csv').set_index(['instrument', 'method'])
    summary = pd.read_csv(root / 'aggregate_metrics.csv').set_index('method')
    access = pd.read_csv(root / 'access.csv').set_index(['site', 'policy'])
    eligible = pd.read_csv(root / 'inventory.csv').query('eligible')
    for site in ('London','York'):
        previous = None
        for method in ('periodic','original','retained'):
            with np.load(root / f'{site}_{method}.npz', allow_pickle=False) as p:
                y, pred, mask, clocks, units = (p[k] for k in ('y','pred','common_mask','times','instruments'))
                query, init = p['query'], p['initmask']
                assert not np.any(init & query)
                assert clocks.max() < np.datetime64('2021-01-01')
                if previous is not None:
                    for old, new in zip(previous, (y, mask, clocks, units)):
                        np.testing.assert_array_equal(old, new)
                previous = (y, mask, clocks, units)
                assert set(units) == set(eligible.loc[eligible.site == site, 'instrument'])
                assert len(set(units)) == len(units)
                assert np.isfinite(pred[mask]).all()
                for i, ins in enumerate(units):
                    err = (pred[i] - y)[mask[i]]
                    row = table.loc[(ins,method)]
                    np.testing.assert_allclose([np.sqrt(np.mean(err**2)),np.mean(abs(err)),np.mean(err)],
                                               [row.rmse,row.mae,row.bias],rtol=1e-12)
                    assert len(err) == row.instrument_hours
                assert query.sum() == access.loc[(site,method),'charged_attempts']
                # Blocks are anchored at the first readiness, 336 calendar hours after first site input.
                for t in range(336, len(query), 672):
                    q = query[t:t+672]
                    expected = min(48*len(q)//672, (~init[t:t+672]).sum())
                    assert q.sum() == expected
                    assert np.sum(q & ~np.r_[False,q[:-1]]) <= 4
    for method in summary.index:
        frame = table.xs(method,level='method')
        np.testing.assert_allclose(summary.loc[method,'macro_instrument_rmse'], frame.rmse.mean())
        assert summary.loc[method,'instrument_hours'] == frame.instrument_hours.sum()
    delta = summary.loc['retained','macro_instrument_rmse'] - summary.loc['periodic','macro_instrument_rmse']
    c = json.loads((root / 'primary_contrast.json').read_text())
    np.testing.assert_allclose(c['retained_minus_periodic'],delta)
    assert c['lower'] <= delta <= c['upper']
    print('Verified all unit/time masks, model outputs, table values and block quotas.')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', required=True, type=Path)
    verify(parser.parse_args().results)
