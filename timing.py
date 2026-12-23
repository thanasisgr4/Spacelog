"""Re-evaluate saved base and site plans with continuous trip durations."""
from pathlib import Path
import sys,json
import pandas as pd
from lcr_o.study import default_manifest_v03,generate_scenario_bank,monte_carlo_schedule

def run(root):
    m=default_manifest_v03()
    bank=generate_scenario_bank(m,500,701)
    for case in ('base','site'):
        folder=root/case
        routes=json.loads((folder/'routes.json').read_text())
        for policy in ('greedy','nominal','buffered','joint'):
            p=pd.read_csv(folder/(policy+'_plan.csv'),dtype={'stage_power_slots_h':str,'destination_power_slots_h':str})
            def evaluate():
                return monte_carlo_schedule(p,m,scenario_bank=bank)[0].ready_mass_kg
            reference=evaluate()
            assert reference.equals(pd.read_csv(folder/(policy+'_trials.csv')).ready_mass_kg)
            for i,r in p.iterrows():
                if r.status=='READY':
                    p.loc[i,'travel_h']=next(a['travel_time_h'] for a in routes[r.cargo_id] if a['route_id']==r.route_id)
            continuous=evaluate()
            print(case,policy,reference.mean(),continuous.mean(),(continuous-reference).mean())
if __name__=='__main__': run(Path(sys.argv[1]))
