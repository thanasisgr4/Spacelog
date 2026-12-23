"""Diagnostic for sensitivity to the priority tie and to planned power allocation."""
from lcr_o.study import *
from dataclasses import replace
import sys
def run():
    m=default_manifest_v03()
    g=surface(True)
    s=RouteScenario(objective='mass')
    routes=paths(m,s,g)
    bank=generate_scenario_bank(m,500,701)
    plans={}
    for order in ['id','mass']:
        other=m.copy()
        if order=='mass':
            other.loc[other.cargo_id=='COMMS-ELECTRONICS','priority']=4
        plan,_=greedy(other,routes,s)
        plan.priority=plan.cargo_id.map(m.set_index('cargo_id').priority)
        plans[order]=plan
    plans['milp']=solve_route_integrated(m,{k:v[:1] for k,v in routes.items()},s)[0]
    for name,p in plans.items():
        energy=audit(p,m,s,routes)
        for cv in (.1,0):
            trials,cargo,_=monte_carlo_schedule(p,m,n_scenarios=500,seed=701,scenario_bank=bank if cv else generate_scenario_bank(m,500,701,travel_cv=0),rover_count=1,turnaround_h=3,time_step_h=2,rover_failure_probability=.04,power_outage_probability=.15,route_hazard_rate_per_km=.005)
            print(name,cv,energy,trials.ready_mass_kg.mean(),cargo.iloc[:3,1].tolist())
        print(p.loc[p.status=='READY',['cargo_id','departure_h','stage_power_slots_h','destination_power_slots_h']].to_string(index=False))
if __name__=='__main__': run()
