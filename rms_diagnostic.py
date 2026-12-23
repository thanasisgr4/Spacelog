"""Exploratory estimator comparison. Same data for all estimators."""
from lcr_o.site_check import SAMPLE,slope
import numpy as np
with np.load(SAMPLE/'site01.npz') as data:
    r=data['slperr'][1:-1,1:-1].astype(float)
    ref=data['slp'][1:-1,1:-1].astype(float)
    x=np.stack([slope(data[f'{i:04d}_err'])[1:-1,1:-1] for i in range(1,101)])
    for name,y in [('rms_nominal',np.mean((x-ref)**2,axis=0)**.5),('population_sd',x.std(0)),('sample_sd',x.std(0,ddof=1))]:
        print(name,'MAE',abs(r-y).mean(),'p95',np.quantile(abs(r-y),.95),'bias',(y-r).mean())
