"""Exploratory split by clone ID. Evaluation never influences selection."""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from lcr_o.study import surface,paths,RouteScenario,default_manifest_v03,replace,audit,solve_route_integrated
from lcr_o.site_check import slope,touched,SAMPLE,replay

def score(routes,fields,limit=15):
    flags={}
    for cid,options in routes.items():
        for a in options:
            r,c=np.array(touched(a['path_rc'])).T
            if min(r.min(),c.min())<1 or max(r.max(),c.max())>=127: raise ValueError('Need halo')
            flags[cid,a['route_id']]=(fields[:,r,c]<=limit).all(axis=1)
    return flags

def run(out):
    out.mkdir(exist_ok=False)
    replay()
    m=default_manifest_v03()
    s=RouteScenario(objective='mass')
    routes=paths(m,s,surface(True))
    with np.load(SAMPLE/'site01.npz') as data:
        fields=np.stack([slope(data[f'{i:04d}_err']) for i in range(1,101)])
    train=score(routes,fields[:50])
    for cid,options in routes.items():
        for a in options: a['screen_fraction']=float(train[cid,a['route_id']].mean())
    plans={}
    for name in ('nominal','buffered','joint','ensemble'):
        cfg=replace(s,objective='ensemble' if name=='ensemble' else 'mass',require_confidence_feasibility=name=='buffered')
        options={cid:[r for r in v if name in ('joint','ensemble') or (r['route_id']=='distance_nominal')==(name=='nominal')] for cid,v in routes.items()}
        plan,meta=solve_route_integrated(m,options,cfg)
        energy=audit(plan,m,cfg,options)
        plans[name]=(plan,energy)
        plan.to_csv(out/(name+'.csv'),index=False)
        (out/(name+'.json')).write_text(json.dumps(meta,indent=2,default=float))
    test=score(routes,fields[50:])
    pd.DataFrame([dict(cargo=k[0],route=k[1],train_pass=v.sum(),test_pass=test[k].sum()) for k,v in train.items()]).to_csv(out/'paths.csv',index=False)
    rows=[]
    for name,(plan,energy) in plans.items():
        for split,flags in [('selection',train),('evaluation',test)]:
            kg=sum((r.mass_kg*flags[r.cargo_id,r.route_id] for r in plan.itertuples() if r.status=='READY'),start=np.zeros(50))
            for i,x in enumerate(kg): rows.append(dict(policy=name,split=split,clone=i+(1 if split=='selection' else 51),screen_kg=x,energy_kwh=energy))
    df=pd.DataFrame(rows)
    df.to_csv(out/'all.csv',index=False)
    print(df.groupby(['policy','split']).screen_kg.agg(['mean','min','max']))
if __name__=='__main__': run(Path(sys.argv[1]))
