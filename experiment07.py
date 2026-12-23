"""Reproducible, exploratory experiments. Output directories must be new."""
import argparse,json,platform,hashlib
import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import replace,asdict
from scipy.optimize._highspy import _core
from lcr_o.study import surface,compare,default_manifest_v03,RouteScenario

def environment():
    import scipy
    return dict(python=platform.python_version(),scipy=scipy.__version__,numpy=np.__version__,pandas=pd.__version__,highs='.'.join(str(getattr(_core,'HIGHS_VERSION_'+k)) for k in ('MAJOR','MINOR','PATCH')))

def scout():
    """Exact enumeration of a binary passability state and a noisy indication."""
    for p in (.2,.5,.8,.95):
        for accuracy in (.5,.7,.9,1):
            for delay in (0,1,3):
                for deadline in (6,8,10):
                    def value(good,bad,t):
                        # Unnormalised posterior weights avoid division by zero.
                        options={'skip':0.,'short':100*good if t+4<=deadline else 0.,
                                 'detour':80*(good+bad) if t+7<=deadline else 0.}
                        action=max(options,key=options.get)
                        return action,options[action]
                    existing,b=value(p,1-p,0)
                    pos,v=value(p*accuracy,(1-p)*(1-accuracy),delay)
                    neg,w=value(p*(1-accuracy),(1-p)*accuracy,delay)
                    yield dict(pass_prior=p,accuracy=accuracy,delay_h=delay,deadline_h=deadline,direct_kg=100*p,prior_action=existing,prior_kg=b,green=pos,red=neg,scout_kg=v+w,net_kg=v+w-b,information_only_kg=v+w-value(p,1-p,delay)[1])

def run(out):
    out.mkdir(parents=True,exist_ok=False)
    m=default_manifest_v03()
    base=RouteScenario(objective='mass')
    rows=[]
    pd.DataFrame(scout()).to_csv(out/'scout.csv',index=False)
    (out/'environment.json').write_text(json.dumps(environment(),indent=2))
    for label,changes in [('base',{}),('site',{}),('priority',dict(objective='priority')),('fleet2',dict(rover_count=2)),('no_reduction',dict(power_reduction_duration_h=0)),('storage100',dict(staging_capacity_kg=100,destination_capacity_kg_per_node=100)),('cap2',dict(energy_budget_kwh=2)),('cap4',dict(energy_budget_kwh=4)),('cap4.55',dict(energy_budget_kwh=4.55)),('no_faults',{})]:
        s=replace(base,**changes)
        folder=out/label
        folder.mkdir()
        print(label,flush=True)
        fault=0 if label=='no_faults' else .04
        routes,res=compare(m,s,surface(label=='site'),fault=fault)
        (folder/'config.json').write_text(json.dumps(dict(scenario=asdict(s),fault=fault,seed=701,n=500,outage=.15,terrain=label=='site'),indent=2))
        if label in ('site','base'): (folder/'routes.json').write_text(json.dumps(routes,default=float))
        ref=res['nominal'][2].set_index('scenario').ready_mass_kg
        for name,(stats,plan,trials,cargo,meta) in res.items():
            diff=(trials.set_index('scenario').ready_mass_kg-ref).to_numpy()
            boot=np.random.default_rng(702).choice(diff,(4000,len(diff))).mean(axis=1)
            rows.append(dict(case=label,**stats,delta_kg=diff.mean(),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975),changed=(diff!=0).sum()))
            for suffix,data in [('plan',plan),('trials',trials),('cargo',cargo)]: data.to_csv(folder/(name+'_'+suffix+'.csv'),index=False)
            (folder/(name+'.json')).write_text(json.dumps(meta,indent=2,default=float))
        pd.DataFrame(rows).to_csv(out/'summary.csv',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    run(p.parse_args().out)
