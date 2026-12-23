"""Release workflow. All requirements are experimental, including on observed maps."""
from dataclasses import asdict,replace
from pathlib import Path
import math
import numpy as np
import pandas as pd
from .route_scheduler import RouteScenario,default_manifest_v03,enrich_routes,solve_route_integrated
from .terrain import TerrainGrid,make_synthetic_terrain,find_route
from .validation import validate_schedule
from .robustness import generate_scenario_bank,monte_carlo_schedule

def surface(site=False):
    if not site:
        return make_synthetic_terrain()
    with np.load(Path(__file__).resolve().parents[1]/'data/site_sample/site01.npz') as f:
        return TerrainGrid(*(f[k].astype(float) for k in ('surf','slp','slperr','toterr','ldec')),
                           5.,5.,-11320.,-11680.,'Site01 local window',False,'PGDA Site01 crop')

def validate(m,s,g):
    cols=list(default_manifest_v03())
    if not 0<s.max_slope_deg<=90: raise ValueError("Invalid slope limit")
    if not 1<=len(m)<=24 or set(cols)!=set(m) or m.isna().any().any():
        raise ValueError('Use 1–24 complete rows with exactly the sample columns')
    if m.cargo_id.astype(str).duplicated().any(): raise ValueError('Duplicate ID')
    for k in cols[:2]:
        if not m[k].astype(str).str.fullmatch(r'[\w][\w .-]{0,60}').all() or '__STAGING__' in set(m[k]):
            raise ValueError('Invalid identifier or destination')
        m[k]=m[k].astype(str)
    for k in cols[2:]:
        a=pd.to_numeric(m[k],errors='raise')
        if not np.isfinite(a).all() or (a<0).any(): raise ValueError(k)
        if k in cols[-4:]+['priority','release_h','use_h'] and (a%1!=0).any(): raise ValueError(k)
        m[k]=a
    if len(m[['start_row','start_col']].drop_duplicates())!=1: raise ValueError('One depot required')
    if m.groupby('destination')[['goal_row','goal_col']].nunique().gt(1).any().any():
        raise ValueError('Conflicting destination coordinates')
    if (m.mass_kg<=0).any() or not m.priority.between(1,5).all(): raise ValueError('Mass or priority')
    if any(v is not None and not isinstance(v,str) and (not math.isfinite(v) or v<0) for v in asdict(s).values()):
        raise ValueError('Scenario must be finite and nonnegative')
    if s.time_step_h!=2 or s.horizon_h!=120 or s.rover_count<1 or int(s.rover_count)!=s.rover_count or s.rover_speed_kmh<=0 or s.route_risk_weight_kwh_equiv!=0:
        raise ValueError('Study needs 2 h grid, 120 h horizon, positive speed and integer fleet, no risk weight')
    if ((m.use_h<=m.release_h)|(m.use_h>s.horizon_h)|(m.use_h%2!=0)|(m.release_h%2!=0)).any():
        raise ValueError('Check release and use grid')
    for k in cols[-4:]:
        if (m[k]>=g.shape[int(k.endswith('col'))]).any(): raise ValueError(k)
    if ((m.start_row==m.goal_row)&(m.start_col==m.goal_col)).any(): raise ValueError('Zero length trip')

def paths(m,s,g):
    validate(m,s,g)
    routes={}
    for i in m.itertuples():
        routes[i.cargo_id]=[]
        for mode in ('distance_nominal','confidence_priority'):
            try:
                r=find_route(g,(int(i.start_row),int(i.start_col)),(int(i.goal_row),int(i.goal_col)),
                             mode=mode,max_slope_deg=s.max_slope_deg,rms_buffer_factor=1.)
            except RuntimeError as err:
                if not str(err).startswith(('No feasible route','Start cell')): raise
                continue
            routes[i.cargo_id].append(r)
    return enrich_routes(routes,m,s)

def audit(plan,m,s,routes):
    """Check assignments against inputs, reconstruct exposure instead of trusting reported totals."""
    failures=validate_schedule(plan,m,s)
    if len(failures): raise ValueError(failures.to_string())
    total=0.
    for r in plan.itertuples():
        i=m.set_index('cargo_id').loc[r.cargo_id]
        if (r.mass_kg,r.priority,r.destination,r.use_h)!=(i.mass_kg,i.priority,i.destination,i.use_h):
            raise ValueError('Manifest mismatch')
        if r.route_id=='NONE':
            if any(str(x) not in ('','nan') for x in (r.stage_power_slots_h,r.destination_power_slots_h,r.departure_h,r.arrival_h)) or r.transport_energy_kwh!=0:
                raise ValueError('Ghost allocation')
            continue
        a=next((x for x in routes[r.cargo_id] if x['route_id']==r.route_id),None)
        if a is None or any(not math.isclose(getattr(r,k),a[k],abs_tol=1e-8) for k in ('distance_km','transport_energy_kwh','max_slope_deg','max_slope_ucb_deg')):
            raise ValueError('Unknown or altered route')
        if r.departure_h%2 or r.arrival_h%2 or r.travel_h!=2*math.ceil(a['travel_time_h']/2-1e-12):
            raise ValueError('Trip grid')
        exp=i.use_h-i.release_h
        total+=a['transport_energy_kwh']
        for field,start,end,kw in [('stage',i.release_h,r.departure_h,i.conditioning_stage_kw),('destination',r.arrival_h,i.use_h,i.conditioning_destination_kw)]:
            v=str(getattr(r,field+'_power_slots_h'))
            slots=[] if v in ('','nan') else list(map(float,v.split(';')))
            if len(set(slots))!=len(slots) or any(t%2 or not start<=t<end or kw<=0 for t in slots) or 2*len(slots)!=getattr(r,field+'_powered_h'):
                raise ValueError('Invalid powered interval')
            exp-=2*len(slots)
            total+=2*len(slots)*kw
        if exp!=r.unpowered_exposure_h or exp>i.max_unpowered_h: raise ValueError('Exposure mismatch')
    if s.energy_budget_kwh is not None and total>s.energy_budget_kwh+1e-6: raise ValueError('Energy cap')
    return total

def greedy(m,routes,s):
    """Priority then earliest use. Fix each feasible first departure irrevocably."""
    from time import perf_counter
    clock=perf_counter()
    T=np.arange(0,120,2)
    reduction=(s.power_reduction_duration_h>0)&(T<s.power_reduction_start_h+s.power_reduction_duration_h)&(T+2>s.power_reduction_start_h)
    capacity=[np.where(reduction,getattr(s,k+'_power_reduced_kw'),getattr(s,k+'_power_normal_kw')).astype(float) for k in ('staging','destination')]
    fleet=np.full(60,float(s.rover_count))
    stage=np.full(60,float(s.staging_capacity_kg))
    dest={k:np.full(60,float(s.destination_capacity_kg_per_node)) for k in m.destination}
    budget=float('inf') if s.energy_budget_kwh is None else s.energy_budget_kwh
    records=[]
    for i in m.sort_values(['priority','use_h','cargo_id'],ascending=[False,True,True]).itertuples():
        row=dict(cargo_id=i.cargo_id,mass_kg=i.mass_kg,destination=i.destination,priority=i.priority,use_h=i.use_h,route_id='NONE',status='NOT SCHEDULED',departure_h=np.nan,arrival_h=np.nan,travel_h=np.nan,distance_km=np.nan,transport_energy_kwh=0.,stage_power_slots_h='',destination_power_slots_h='',stage_powered_h=0,destination_powered_h=0,unpowered_exposure_h=np.nan,max_slope_deg=np.nan,max_slope_ucb_deg=np.nan)
        records.append(row)
        if i.mass_kg>s.rover_capacity_kg or not routes[i.cargo_id]: continue
        a=routes[i.cargo_id][0]
        travel=2*math.ceil(a['travel_time_h']/2-1e-12)
        need=max(0,math.ceil((i.use_h-i.release_h-i.max_unpowered_h)/2))
        for d in range(int(i.release_h),int(i.use_h-travel)+1,2):
            busy=(T>=d)&(T<d+2*travel+s.turnaround_h)
            masks=[(T>=i.release_h)&(T<d),(T>=d+travel)&(T<i.use_h)]
            if (fleet[busy]<1).any() or (stage[masks[0]]<i.mass_kg).any() or (dest[i.destination][masks[1]]<i.mass_kg).any(): continue
            choices=sorted((kw,t,j) for j,kw in enumerate([i.conditioning_stage_kw,i.conditioning_destination_kw]) if kw>0 for t in np.where(masks[j]&(capacity[j]+1e-9>=kw))[0])[:need]
            cost=a['transport_energy_kwh']+sum(2*k for k,t,j in choices)
            if len(choices)<need or cost>budget+1e-9: continue
            fleet[busy]-=1
            stage[masks[0]]-=i.mass_kg
            dest[i.destination][masks[1]]-=i.mass_kg
            budget-=cost
            for k,t,j in choices: capacity[j][t]-=k
            for j,name in enumerate(('stage','destination')):
                slots=[str(2*t) for k,t,b in choices if b==j]
                row[name+'_power_slots_h']=';'.join(slots)
                row[name+'_powered_h']=2*len(slots)
            row.update({k:a[k] for k in ('route_id','distance_km','max_slope_deg','max_slope_ucb_deg','transport_energy_kwh')})
            row.update(status='READY',departure_h=d,arrival_h=d+travel,travel_h=travel,unpowered_exposure_h=i.use_h-i.release_h-2*need)
            break
    return pd.DataFrame(records),dict(runtime_s=perf_counter()-clock,gaps=[],optimal=None)

def compare(m,s,g,n=500,seed=701,outage=.15,fault=.04,policies=('greedy','nominal','buffered','joint')):
    candidates=paths(m,s,g)
    bank=generate_scenario_bank(m,n,seed,outage,.1,fault)
    results={}
    for name in policies:
        allowed={'greedy':['distance_nominal'],'nominal':['distance_nominal'],'buffered':['confidence_priority'],'joint':['distance_nominal','confidence_priority']}[name]
        routes={k:[a for a in v if a['route_id'] in allowed] for k,v in candidates.items()}
        cfg=replace(s,require_confidence_feasibility=name=='buffered')
        plan,meta=(greedy if name=='greedy' else solve_route_integrated)(m,routes,cfg)
        energy=audit(plan,m,cfg,routes)
        served=plan.query("status=='READY'")
        if len(served):
            trials,cargo,_=monte_carlo_schedule(plan,m,n_scenarios=n,seed=seed,scenario_bank=bank,rover_count=s.rover_count,turnaround_h=s.turnaround_h,time_step_h=2,rover_failure_probability=fault,power_outage_probability=outage,route_hazard_rate_per_km=.005)
        else:
            trials=pd.DataFrame(dict(scenario=range(n),ready_mass_kg=np.zeros(n)))
            cargo=pd.DataFrame({'cargo_id':m.cargo_id,'status':'NOT SCHEDULED'})
        summary=dict(policy=name,ready_kg=float(served.mass_kg.sum()),weighted_kg=float((served.mass_kg*served.priority).sum()),energy_kwh=energy,mean_kg=trials.ready_mass_kg.mean(),seconds=meta['runtime_s'],optimal=meta['optimal'],gaps=str(meta['gaps']))
        results[name]=(summary,plan,trials,cargo,meta)
    return candidates,results
