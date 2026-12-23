import pytest
from lcr_o.study import *
from experiment07 import scout
from ensemble import score

@pytest.fixture(scope='module')
def case():
    m=default_manifest_v03().iloc[:2].copy()
    s=RouteScenario(objective='mass')
    routes=paths(m,s,surface())
    return m,s,routes,solve_route_integrated(m,routes,s)[0]

@pytest.mark.parametrize('key,value',[('mass_kg',np.inf),('use_h',121),('start_row',-1),('priority',6),('conditioning_stage_kw',-1),('release_h',27)])
def test_bad_input(key,value):
    m=default_manifest_v03()
    m[key]=value
    with pytest.raises(ValueError): validate(m,RouteScenario(),surface())

@pytest.mark.parametrize('field,value',[('unpowered_exposure_h',-1),('stage_power_slots_h','0;0'),('route_id','fake'),('mass_kg',42),('transport_energy_kwh',0),('destination_power_slots_h','100')])
def test_corrupt(case,field,value):
    m,s,r,p=case
    q=p.copy()
    q.loc[0,field]=value
    with pytest.raises(ValueError): audit(q,m,s,r)

def test_cap(case):
    m,s,r,p=case
    cfg=replace(s,energy_budget_kwh=0)
    with pytest.raises(ValueError): audit(p,m,cfg,r)
    q,info=solve_route_integrated(m,r,cfg)
    assert audit(q,m,cfg,r)==0 and info['ready_mass_kg']==0

def test_greedy(case):
    m,s,r,p=case
    assert audit(greedy(m,r,s)[0],m,s,r)>0

def test_scout():
    rows=list(scout())
    assert all(r['information_only_kg']>=-1e-8 for r in rows)
    assert any(r['net_kg']<0 for r in rows) and any(r['net_kg']>0 for r in rows)
    assert all(abs(r['net_kg'])<1e-8 for r in rows if r['accuracy']==.5 and not r['delay_h'])

def test_clone_choice(case):
    from copy import deepcopy
    m,s,r,p=case
    r=deepcopy(r)
    for a,b in r.values(): a['screen_fraction'],b['screen_fraction']=0,1
    plan,meta=solve_route_integrated(m,r,replace(s,objective='ensemble'))
    assert set(plan.route_id)=={'confidence_priority'} and meta['optimal']

def test_analytic_objectives():
    m=default_manifest_v03().iloc[:2].copy()
    m['use_h']=6
    m['max_unpowered_h']=6
    m.loc[0,'priority']=1
    s=RouteScenario()
    routes=paths(m,s,surface())
    for obj,expected in [('mass',120),('priority',80)]:
        plan,meta=solve_route_integrated(m,routes,replace(s,objective=obj))
        assert meta['ready_mass_kg']==expected

def test_diagonal_screen():
    x=np.zeros((2,128,128))
    x[1,2,3]=16
    assert score({'a':[dict(path_rc=[(2,2),(3,3)],route_id='x')]},x)['a','x'].tolist()==[True,False]

def test_no_served():
    m=default_manifest_v03().iloc[:1].copy()
    _,runs=compare(m,RouteScenario(rover_capacity_kg=10),surface(),5)
    assert all(v[0]['mean_kg']==0 and len(v[2])==5 for v in runs.values())

@pytest.mark.parametrize('which',['depot','goal','id'])
def test_consistency(which):
    m=default_manifest_v03()
    if which=='depot': m.loc[1,'start_row']=0
    if which=='goal': m.loc[5,'goal_row']=0
    if which=='id': m.loc[0,'cargo_id']=1; m.loc[1,'cargo_id']='1'
    with pytest.raises(ValueError): validate(m,RouteScenario(),surface())
