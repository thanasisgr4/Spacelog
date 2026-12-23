"""Audit raw trial and schedule exports independently of their summaries."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
root=Path(sys.argv[1])
legacy=root/'legacy'
def require(ok):
    if not ok: raise RuntimeError('Evidence mismatch')
manifest=pd.read_csv(legacy/'synthetic_manifest_v03.csv')
require(manifest.mass_kg.sum()==1105)
for plan in legacy.glob('schedule_*only.csv'):
    df=pd.read_csv(plan)
    require(df.query("status=='READY'").mass_kg.sum()==620)
tr=pd.read_csv(legacy/'operational_stress_trials_v06.csv').pivot(index='scenario',columns='policy',values='ready_mass_kg')
diff=tr.rms_buffered_route_only-tr.nominal_route_only
require(len(diff)==500 and diff.mean()==-.24)
print('Legacy paired kg/count',diff.value_counts().to_dict())
a=pd.read_csv(legacy/'terrain_error_stress_trials_v06.csv')
a=a.query("rms_scale_assumption==1 and correlation_length_m_assumption==100 and error_distribution_assumption=='gaussian'").copy()
require(((a.max_sampled_slope_deg>15)==a.route_has_any_exceedance).all())
rates=a.groupby(['policy','scenario']).route_has_any_exceedance.mean().unstack(0)
require(len(rates)==500 and rates.nominal_route_only.mean()==.624 and rates.rms_buffered_route_only.mean()==.064)
print('Mean over paths then fields',rates.mean().to_dict())
print('Paired field bootstrap',np.quantile(np.random.default_rng(705).choice((rates.rms_buffered_route_only-rates.nominal_route_only).to_numpy(),(4000,500)).mean(1),[.025,.975]))
summary=pd.read_csv(root/'study/summary.csv')
require(len(summary)==40)
for r in summary.itertuples():
    prefix=root/'study'/r.case/r.policy
    plan=pd.read_csv(str(prefix)+'_plan.csv')
    trials=pd.read_csv(str(prefix)+'_trials.csv')
    require(len(trials)==500 and trials.scenario.nunique()==500 and trials.ready_mass_kg.mean()==r.mean_kg)
    require(plan.query("status=='READY'").mass_kg.sum()==r.ready_kg)
    require((trials.ready_mass_kg<=r.ready_kg).all())
    if r.policy!='greedy': require(r.optimal and r.gaps=='[0.0, 0.0, 0.0]')
print('40 plans and 20000 trial rows consistent')
for d in ['evaluation','selection']:
    df=pd.read_csv(root/'ensemble/all.csv').query('split==@d').pivot(index='clone',columns='policy',values='screen_kg')
    print(d,df.mean().to_dict())
    require(len(df)==50 and df.nominal.equals(df.ensemble))
