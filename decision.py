"""Resource experiments. Counterfactuals are model assumptions."""
from itertools import product
from dataclasses import replace
import numpy as np
import pandas as pd
from .study import (RouteScenario,default_manifest_v03,greedy,solve_route_integrated,
                    audit,generate_scenario_bank,validate)
from .route_scheduler import enrich_routes

def manifest(index):
    m=default_manifest_v03()
    if index:
        rng=np.random.default_rng(8000+index)
        m.mass_kg=(5*np.round(m.mass_kg*rng.uniform(.70,1.30,6)/5)).astype(int)
        m.use_h+=rng.choice([-6,-4,-2,0,2,4,6],6)
        m.max_unpowered_h+=rng.choice([-4,-2,0,2,4],6)
    return m

def configuration(bits):
    a,b,c=map(int,bits)
    return RouteScenario(objective='mass',rover_count=1+a,
                         power_reduction_duration_h=0 if b else 48,
                         staging_capacity_kg=500+250*c,
                         destination_capacity_kg_per_node=450+225*c)

def portfolio(m,routes,s):
    records=[]
    for rule,rank in [('priority',m.priority),('mass',m.mass_kg),('deadline',-m.use_h),
                      ('slack',m.use_h-m.release_h-m.max_unpowered_h)]:
        other=m.copy()
        other.priority=rank
        p,_=greedy(other,routes,s)
        p.priority=p.cargo_id.map(m.set_index('cargo_id').priority)
        energy=audit(p,m,s,routes)
        records.append((float(p.loc[p.status=='READY','mass_kg'].sum()),energy,rule,p))
    return sorted(records,key=lambda a:(-a[0],round(a[1],8)))

def peak(intervals,n):
    """Exact max load for half-open intervals. Start/finish ties are simultaneous."""
    out=np.zeros(n)
    for begin,end,_ in intervals:
        occ=sum(w*((start<=begin)&(begin<stop)) for start,stop,w in intervals)
        out=np.maximum(out,occ)
    return out

def replay(plan,m,routes,s,bank,rounded=False):
    """Fixed reservations, continuous event times, inventory audited after disruption."""
    n=len(bank)
    available=np.zeros((s.rover_count,n))
    ix=np.arange(n)
    totals=np.zeros(n)
    stores={}
    items=m.set_index('cargo_id')
    def supply(raw,lo,hi,node):
        credit=np.zeros(n)
        if str(raw) in ('','nan'): return credit
        losses=np.array([b['outages'][node] or (-1.,-1.) for b in bank])
        for v in map(float,str(raw).split(';')):
            a=np.maximum(lo,v)
            b=np.minimum(hi,v+2)
            credit+=np.maximum(0,b-a)-np.maximum(0,np.minimum(b,losses[:,1])-np.maximum(a,losses[:,0]))
        return credit
    for p in plan.query("status=='READY'").sort_values(['departure_h','cargo_id']).itertuples():
        i=items.loc[p.cargo_id]
        rover=np.argmin(available,axis=0)
        dep=np.maximum(available[rover,ix],p.departure_h)
        raw=next(x['travel_time_h'] for x in routes[p.cargo_id] if x['route_id']==p.route_id)
        draws=[b['cargo_draws'][p.cargo_id] for b in bank]
        def field(k): return np.array([d[k] for d in draws])
        travel=field('travel_multiplier')*(p.travel_h if rounded else raw)
        arr=dep+travel
        fault=field('rover_uniform')<.04
        event=field('route_uniform')<1-np.exp(-.005*p.distance_km)
        available[rover,ix]=dep+2*travel+s.turnaround_h+fault*field('repair_delay_h')
        credit=supply(p.stage_power_slots_h,i.release_h,dep,'__STAGING__')+supply(p.destination_power_slots_h,arr,i.use_h,i.destination)
        ok=(arr<=i.use_h+1e-9)&(~fault)&(~event)&(i.use_h-i.release_h-credit<=i.max_unpowered_h+1e-9)
        totals+=ok*i.mass_kg
        stores.setdefault('__STAGING__',[]).append((np.full(n,i.release_h),dep,i.mass_kg))
        stores.setdefault(i.destination,[]).append((arr,np.full(n,i.use_h),i.mass_kg))
    over=np.zeros(n)
    for name,intervals in stores.items():
        limit=s.staging_capacity_kg if name=='__STAGING__' else s.destination_capacity_kg_per_node
        over=np.maximum(over,peak(intervals,n)-limit)
    return pd.DataFrame({'draw':ix,'ready':totals,'overflow':over,'strict':np.where(over>0,0.,totals)})

def interaction(series,x,y,base='000'):
    return series[format(x|y,'03b')]-series[format(x,'03b')]-series[format(y,'03b')]+series[base]

def study_case(args):
    from pathlib import Path
    import json
    from time import perf_counter
    idx,raw,folder=args
    m=manifest(idx)
    out=Path(folder)/f'case{idx:02}'
    out.mkdir()
    m.to_csv(out/'manifest.csv',index=False)
    bank=generate_scenario_bank(m,200,88000+idx)
    routes=enrich_routes(raw,m,configuration('000'))
    rows=[]
    for bits in map(''.join,product('01',repeat=3)):
        s=configuration(bits)
        start=perf_counter()
        heuristic=portfolio(m,routes,s)
        ht=perf_counter()-start
        plan,meta=solve_route_integrated(m,routes,s)
        energy=audit(plan,m,s,routes)
        if not meta['optimal'] or meta['ready_mass_kg']<heuristic[0][0]-1e-6:
            raise RuntimeError((idx,bits,meta))
        record=dict(case=idx,bits=bits,kg=meta['ready_mass_kg'],energy=energy,
                    seconds=meta['runtime_s'],rule_seconds=ht,rule=heuristic[0][2],best=heuristic[0][0],
                    **{name:kg for kg,e,name,p in heuristic})
        (out/(bits+'.json')).write_text(json.dumps(meta,indent=2,default=float))
        for label,p in [('milp',plan),('simple',heuristic[0][3])]:
            p.to_csv(out/(bits+label+'.csv'),index=False)
            draws=replay(p,m,routes,s,bank)
            draws['rounded']=replay(p,m,routes,s,bank,True).ready
            draws.to_csv(out/(bits+label+'_events.csv'),index=False)
            for k in ['ready','strict','rounded']:
                record[label+'_'+k]=draws[k].mean()
            record[label+'_overflow']=int((draws.overflow>0).sum())
        rows.append(record)
    pd.DataFrame(rows).to_csv(out/'summary.csv',index=False)
    return rows
