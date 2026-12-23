"""Use frozen reserves with new disturbance intensities. No tuning."""
from pathlib import Path
from holdout import loadplan
from lcr_o.decision import *
import sys,json
def run(root,out):
    if out.exists():raise FileExistsError(out)
    raw=json.loads((root/'results/routes.json').read_text())
    scores=pd.read_csv(root/'analysis/all.csv',dtype={'bits':str})
    rows=[]
    for j in range(1,33):
        m=manifest(j)
        routes=enrich_routes(raw,m,configuration('000'))
        banks={v:generate_scenario_bank(m,200,108000+j,travel_cv=v) for v in (.05,.10,.25,.5)}
        for t in scores.query('case==@j').itertuples():
            plan=loadplan(root/f'results/case{j:02}/{t.bits}milp.csv')
            for v,bank in banks.items():
                a=replay(plan,m,routes,configuration(t.bits),bank)
                rows.append(dict(case=j,bits=t.bits,cv=v,over=int((a.overflow>0).sum()),after=int((a.overflow>t.reserve).sum()),unpenalized=a.ready.mean(),strict=a.strict.mean(),adjusted=np.where(a.overflow>t.reserve,0,a.ready).mean()))
    pd.DataFrame(rows).to_csv(out,index=False)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
