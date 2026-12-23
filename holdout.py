"""Choose between feasible schedules using a separate simulation bank.
All schedules are fixed before the evaluation bank is used."""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from lcr_o.decision import (configuration,manifest,audit,enrich_routes,replay,
                            generate_scenario_bank,study_case)
from lcr_o.study import surface,find_route
def loadplan(path):
    return pd.read_csv(path,dtype={'stage_power_slots_h':str,'destination_power_slots_h':str},keep_default_na=False,na_values=[''])

def run(root,out):
    out.mkdir(exist_ok=False)
    raw=json.loads((root/'routes.json').read_text())
    allrows=[]
    for j in range(33):
        folder=root/f'case{j:02}'
        m=manifest(j)
        routes=enrich_routes(raw,m,configuration('000'))
        bank=generate_scenario_bank(m,200,98000+j)
        for t in pd.read_csv(folder/'summary.csv',dtype={'bits':str}).itertuples():
            cfg=configuration(t.bits)
            selected='milp' if t.milp_strict>=t.simple_strict else 'simple'
            detail={}
            for name in ['milp','simple']:
                p=loadplan(folder/(t.bits+name+'.csv'))
                audit(p,m,cfg,routes)
                x=replay(p,m,routes,cfg,bank)
                for k in ('strict','overflow','ready'): detail[name+'_'+k]=x[k]
            df=pd.DataFrame(detail)
            df.to_csv(out/f'{j:02}_{t.bits}.csv',index=False)
            allrows.append(dict(case=j,bits=t.bits,pick=selected,planned=t.kg if selected=='milp' else t.best,
                                chosen=df[selected+'_strict'].mean(),chosen_ready=df[selected+'_ready'].mean(),
                                milp=df.milp_strict.mean(),simple=df.simple_strict.mean(),
                                milp_raw=df.milp_ready.mean(),milp_over=int((df.milp_overflow>0).sum()),
                                simple_over=int((df.simple_overflow>0).sum()),chosen_over=int((df[selected+'_overflow']>0).sum())))
        pd.DataFrame(allrows).to_csv(out/'scores.csv',index=False)

def site(out):
    g=surface(True)
    out.mkdir(exist_ok=False)
    raw={i.cargo_id:[find_route(g,(i.start_row,i.start_col),(i.goal_row,i.goal_col),mode='distance_nominal',max_slope_deg=15)] for i in manifest(0).itertuples()}
    (out/'routes.json').write_text(json.dumps(raw,default=float))
    study_case((0,raw,out))
if __name__=='__main__':
    if sys.argv[1]=='site':site(Path(sys.argv[2]))
    else:run(Path(sys.argv[1]),Path(sys.argv[2]))
