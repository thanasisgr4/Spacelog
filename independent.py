"""Reconstruct the event records using a scalar sweep and interval subtraction."""
from pathlib import Path
import json,sys,math
from lcr_o.decision import manifest,configuration,generate_scenario_bank,enrich_routes
from holdout import loadplan
import pandas as pd

def powered(slots,start,end,outage):
    if pd.isna(slots):return 0.
    total=0.
    for t in map(float,slots.split(';')):
        a,b=max(start,t),min(end,t+2)
        if b<=a:continue
        if not outage: total+=b-a
        else: total+=max(0,min(b,outage[0])-a)+max(0,b-max(a,outage[1]))
    return total

def reconstruct(p,items,routes,s,trial):
    events=[]
    mass=0
    free=[0.]*s.rover_count
    for r in p:
        i=items[r.cargo_id]
        x=trial['cargo_draws'][r.cargo_id]
        j=free.index(min(free))
        depart=max(r.departure_h,free[j])
        transit=routes[r.cargo_id][0]['travel_time_h']*x['travel_multiplier']
        arrival=depart+transit
        faulty=x['rover_uniform']<.04
        free[j]=depart+2*transit+s.turnaround_h+(x['repair_delay_h'] if faulty else 0)
        for node,a,b in [('__STAGING__',i.release_h,depart),(i.destination,arrival,i.use_h)]:
            if a<b:events.extend([(a,i.mass_kg,node),(b,-i.mass_kg,node)])
        if arrival>i.use_h+1e-9 or faulty or x['route_uniform']<1-math.exp(-.005*r.distance_km):continue
        y=powered(r.stage_power_slots_h,i.release_h,depart,trial['outages']['__STAGING__'])
        y+=powered(r.destination_power_slots_h,arrival,i.use_h,trial['outages'][i.destination])
        if i.use_h-i.release_h-y<=i.max_unpowered_h+1e-9:mass+=i.mass_kg
    store={}
    over=0
    for t,delta,node in sorted(events):
        store[node]=store.get(node,0)+delta
        cap=s.staging_capacity_kg if node=='__STAGING__' else s.destination_capacity_kg_per_node
        over=max(over,store[node]-cap)
    return mass,over
def run(base):
    raw=json.loads((base/'results/routes.json').read_text())
    count=0
    for j in range(33):
        m=manifest(j)
        items={i.cargo_id:i for i in m.itertuples()}
        routes=enrich_routes(raw,m,configuration('000'))
        bank=generate_scenario_bank(m,200,98000+j)
        for n in range(8):
            b=f'{n:03b}'
            cfg=configuration(b)
            ref=pd.read_csv(base/f'testbank/{j:02}_{b}.csv')
            for name in ['milp','simple']:
                plan=loadplan(base/f'results/case{j:02}/{b}{name}.csv')
                p=list(plan.query("status=='READY'").sort_values(['departure_h','cargo_id']).itertuples())
                obs=[reconstruct(p,items,routes,cfg,t) for t in bank]
                assert obs==list(zip(ref[name+'_ready'],ref[name+'_overflow'])),(j,b,name)
                count+=len(obs)
    print(count,'paired (ready kg, overflow kg) outputs matched. Common RNG and input routes.')
if __name__=='__main__':run(Path(sys.argv[1]))
