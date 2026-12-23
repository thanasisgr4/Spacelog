"""Diagnostic greedy ordering ablation on the synthetic mass objective."""
from lcr_o.study import *
def run():
    m=default_manifest_v03()
    routes=paths(m,RouteScenario(),surface())
    bank=generate_scenario_bank(m,500,701)
    for cap in [2,4,4.55,None]:
        s=RouteScenario(objective='mass',energy_budget_kwh=cap)
        for label,order in [('mass',m.mass_kg),('deadline',-m.use_h),('priority',m.priority)]:
            other=m.copy()
            other['priority']=order
            p,_=greedy(other,routes,s)
            p.priority=p.cargo_id.map(m.set_index('cargo_id').priority)
            energy=audit(p,m,s,routes)
            trials,_,_=monte_carlo_schedule(p,m,scenario_bank=bank)
            print(cap,label,p.loc[p.status=='READY','mass_kg'].sum(),energy,trials.ready_mass_kg.mean())
if __name__=='__main__': run()
