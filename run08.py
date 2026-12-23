from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse,json
from lcr_o.decision import *
from lcr_o.study import surface,find_route
def run(folder,workers=3,cases=32):
    folder.mkdir(exist_ok=False,parents=True)
    g=surface()
    raw={}
    for i in manifest(0).itertuples():
        raw[i.cargo_id]=[find_route(g,(i.start_row,i.start_col),(i.goal_row,i.goal_col),mode='distance_nominal',max_slope_deg=15)]
    (folder/'routes.json').write_text(json.dumps(raw,default=float))
    for j in range(cases+1): validate(manifest(j),configuration('000'),g)
    runs=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,rows in enumerate(pool.map(study_case,[(j,raw,folder) for j in range(cases+1)])):
            runs+=rows
            print(i,flush=True)
            pd.DataFrame(runs).to_csv(folder/'summary.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--cases',type=int,default=32)
    a=p.parse_args()
    run(a.folder,a.workers,a.cases)
