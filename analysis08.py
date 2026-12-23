"""Audit and draw paired intervals by manifest, not by policy row."""
from pathlib import Path
import pandas as pd
import numpy as np
import sys,json
def analyze(base,out):
    out.mkdir(exist_ok=False)
    read=lambda p:pd.read_csv(base/p,dtype={'bits':str})
    d=read('results/summary.csv').merge(read('testbank/scores.csv'),on=['case','bits'],validate='one_to_one')
    assert len(d)==264 and (d['best']<=d.kg).all()
    rows=[]
    for t in d.itertuples():
        folder=base/'results'/f'case{t.case:02}'
        meta=json.loads((folder/(t.bits+'.json')).read_text())
        assert meta['optimal'] and max(meta['gaps'])<1e-8
        train=pd.read_csv(folder/(t.bits+'milp_events.csv'))
        test=read(f'testbank/{t.case:02}_{t.bits}.csv')
        assert len(train)==len(test)==200
        assert np.isclose(test[t.pick+'_strict'].mean(),t.chosen)
        assert np.isclose(np.where(test.milp_overflow>0,0,test.milp_ready).mean(),t.milp)
        h=np.sort(train.overflow)[189]
        rate=(test.milp_overflow>h).mean()
        improved=np.where(test.milp_overflow>h,0,test.milp_ready).mean()
        rows.append((h,rate,improved))
    d[['reserve','residual','with_reserve']]=rows
    d['gain']=d.kg-d.best
    d['effect']=d.chosen-d.milp
    d['storage_loss']=d.milp_raw-d.milp
    d['rounded_gap']=d.milp_ready-d.milp_rounded
    d.to_csv(out/'all.csv',index=False)
    d=d.query('case>0')
    d.groupby('bits').mean(numeric_only=True).to_csv(out/'config.csv')
    b=np.random.default_rng(814).integers(0,32,(10000,32))
    result=[]
    def estimate(k,v):
        v=np.asarray(v)
        assert len(v)==32
        lo,hi=np.quantile(v[b].mean(axis=1),[.025,.975])
        result.append(dict(metric=k,mean=v.mean(),low=lo,high=hi,positive=sum(v>1e-8),negative=sum(v< -1e-8)))
    avg=d.groupby('case').mean(numeric_only=True)
    for k in ['gain','effect','storage_loss','rounded_gap','residual','reserve']: estimate(k,avg[k])
    estimate('vs_rules',avg.chosen-avg.simple)
    estimate('vs_rules_no_penalty',avg.chosen_ready-avg.milp_raw)
    estimate('reserve_benefit',avg.with_reserve-avg.milp)
    estimate('overflow_rate',avg.milp_over/200)
    for k in ['kg','milp','milp_raw']:
        w=d.pivot(index='case',columns='bits',values=k)
        for option in ['100','010','001','110','011','111']:
            estimate(k+'_'+option,w[option]-w['000'])
        estimate(k+'_PS',w['011']-w['010']-w['001']+w['000'])
        estimate(k+'_PR',w['110']-w['010']-w['100']+w['000'])
    pd.DataFrame(result).to_csv(out/'intervals.csv',index=False)
if __name__=='__main__':analyze(Path(sys.argv[1]),Path(sys.argv[2]))
