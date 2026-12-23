"""Descriptive fixed-capacity alternatives. One headroom value per node."""
import sys
import pandas as pd
import numpy as np
from pathlib import Path
base=Path(sys.argv[1])
df=pd.read_csv(base/'analysis/all.csv',dtype={'bits':str}).query('case>0')
rows=[]
for r in df.itertuples():
    x=pd.read_csv(base/f'testbank/{r.case:02}_{r.bits}.csv')
    for label,h in [('targeted',r.reserve)]+[(str(k),k) for k in (0,20,50,100,150,200,255)]:
        rows.append(dict(case=r.case,bits=r.bits,method=label,h=h,violations=int((x.milp_overflow>h).sum()),service=np.where(x.milp_overflow>h,0,x.milp_ready).mean()))
z=pd.DataFrame(rows)
print(z.groupby('method').agg({'violations':'sum','h':'mean','service':'mean'}))
z.to_csv(sys.argv[2],index=False,mode='x')
