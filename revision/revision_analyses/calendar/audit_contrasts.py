"""Audit the published contrasts and new per-device summaries directly from archived numerical results."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    args = parser.parse_args()
    out = args.work.resolve()
    out.mkdir(parents=True, exist_ok=True)
    r = args.project / "results/revision6"
    s = r / "statistics"
    rows, devices = [], []
    for days in (7,14):
        frame = pd.read_csv(s / ("principal_contrasts_7d.csv" if days == 7 else "principal_contrasts_14d_sensitivity.csv"))
        with np.load(s / f"principal_joint_bootstrap_{days}d.npz", allow_pickle=False) as src:
            names = src["methods"].tolist()
            by_device = src["observed_instrument_rmse"]
            draw = src["instrument_rmse"].mean(axis=2)
            identity = src["instruments"]
        assert by_device.shape[1] == 18 and len(frame) == 7
        tests = []
        for k, c in frame.iterrows():
            i = names.index(f"d{c.delay}_{c.policy}")
            j = names.index(f"d{c.delay}_{c.comparator}")
            d = by_device[i] - by_device[j]
            observed = d.mean()
            v = draw[:,i] - draw[:,j]
            ci = np.quantile(v, [.025, .975])
            p = (1+np.sum(np.abs(v-observed) >= abs(observed)))/(1+len(v))
            np.testing.assert_allclose([c.policy_rmse,c.comparator_rmse,c.estimate,c.ci_low,c.ci_high,c.p_centered_bootstrap],
                                       [by_device[i].mean(),by_device[j].mean(),observed,*ci,p], atol=1e-12)
            tests.append(p)
            rows.append(dict(days=days,delay=c.delay,method=c.policy,comparator=c.comparator,
                             method_rmse=by_device[i].mean(),comparator_rmse=by_device[j].mean(),difference=observed,
                             ci_low=ci[0],ci_high=ci[1],p=p,holm=c.p_holm_7,improved=int((d<0).sum()),worsened=int((d>0).sum())))
            if days == 7:
                devices.extend(dict(delay=c.delay,method=c.policy,comparator=c.comparator,instrument=idn,
                                    method_rmse=mr,comparator_rmse=cr,difference=delta)
                               for idn,mr,cr,delta in zip(identity,by_device[i],by_device[j],d))
        ix = np.argsort(tests)
        adj = np.maximum.accumulate(np.asarray(tests)[ix] * (len(tests)-np.arange(len(tests))))
        np.testing.assert_allclose(np.minimum(1.,adj),frame.p_holm_7.to_numpy()[ix],atol=1e-12)
    pd.DataFrame(rows).to_csv(out/"verified_contrasts.csv", index=False)
    pd.DataFrame(devices).to_csv(out/"verified_devices.csv", index=False)
    local = pd.read_csv(s/"local_window_context_diagnostics.csv")
    local_rows = []
    for method in ("predicted_difference","oracle_context_variance_difference_horizon","oracle_context_variance_difference_scored"):
        assert len(local) == 208 and local.instrument.nunique() == 4
        v, real = local[method], local.realized_mse_difference
        local_rows.append(dict(method=method,n=len(local),spearman=spearmanr(v,real).statistic,
                               sign_agreement=(np.sign(real)==np.sign(v)).mean()))
    pd.DataFrame(local_rows).to_csv(out/"verified_window_scores.csv", index=False)
    full = pd.read_csv(s/"device_contrasts_full_support_7d.csv")
    assert full.instrument.nunique() == 18 and full.instrument_hours.sum() == 62652
    print("Full support",full.policy_rmse.mean(),full.comparator_rmse.mean(),sum(full.difference<0),sum(full.difference>0))
    print(pd.DataFrame(rows).query("days == 7").to_string(index=False))
    print(pd.DataFrame(local_rows).to_string(index=False))
    online = pd.read_csv(r/"online_delivery_corrected/aggregate_metrics.csv")
    wide = online.pivot(index="seed", columns="policy", values="macro_instrument_rmse")
    wide["aware_minus_original"] = wide.aware_online - wide.original_online
    wide["aware_minus_periodic"] = wide.aware_online - wide.periodic
    wide.to_csv(out/"verified_random_seeds.csv")
    print(wide)
    counts = online[["seed","policy","n_instruments","instrument_hours"]]
    assert counts.n_instruments.eq(18).all() and counts.instrument_hours.eq(59674).all()
    drift = pd.read_csv(r/"model_sensitivity/aggregate_metrics.csv").query("delay == 72").copy()
    drift["policy"] = drift.apply(lambda row: row.method[len(row.variant)+1:-4],axis=1)
    by_q = drift.pivot(index="variant",columns="policy",values="macro_instrument_rmse")
    by_q["aware_minus_periodic"] = by_q.aware_retained - by_q.periodic
    by_q.to_csv(out/"verified_drift.csv")
    print(by_q)
    variance = pd.read_csv(s/"variance_error_common_support_devices.csv").query("delay == 72 and shared == True and policy == 'aware_retained'")
    print("72h aware observed/estimated variance:",variance.observed_to_predicted_variance.mean() if 'observed_to_predicted_variance' in variance else variance.observed_mse_to_mean_variance.mean(),"rank:",variance.variance_squared_error_spearman.mean())

if __name__ == "__main__":
    main()
