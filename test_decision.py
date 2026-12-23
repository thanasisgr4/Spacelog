from lcr_o.decision import *
from lcr_o.study import surface,paths,monte_carlo_schedule
import pytest

def test_bounds():
    for j in range(1,33):
        m=manifest(j)
        assert (m.use_h>m.release_h).all()
        assert (m.use_h%2==0).all()
        assert len(m)==6

def test_peak():
    a,b,c=np.array([0,0]),np.array([2,3]),np.array([2,2])
    np.testing.assert_equal(peak([(a,b,120),(c,c+1,60)],2),[120,180])

def test_cross_effect():
    assert interaction({'000':100,'100':130,'010':110,'110':180},4,2)==40

def test_dominance():
    m=manifest(1).iloc[:2].copy()
    s=configuration('000')
    r=paths(m,s,surface())
    r={k:v[:1] for k,v in r.items()}
    plan,meta=solve_route_integrated(m,r,s)
    assert meta['ready_mass_kg']>=portfolio(m,r,s)[0][0]
    b=generate_scenario_bank(m,200,88001)
    x=replay(plan,m,r,s,b,True)
    y=monte_carlo_schedule(plan,m,scenario_bank=b)[0]
    np.testing.assert_allclose(x.ready,y.ready_mass_kg)

def test_overflow_suppression():
    m=manifest(0).iloc[:2].copy()
    s=configuration('000')
    r=paths(m,s,surface())
    plan,_=solve_route_integrated(m,r,s)
    b=generate_scenario_bank(m,10,113)
    df=replay(plan,m,r,replace(s,staging_capacity_kg=1),b)
    assert (df.overflow>0).all() and (df.strict==0).all()

@pytest.mark.parametrize('bits',['000','010','101','111'])
def test_resource_bits(bits):
    s=configuration(bits)
    assert (s.rover_count==2)==(bits[0]=='1')
    assert (s.power_reduction_duration_h==0)==(bits[1]=='1')
    assert (s.staging_capacity_kg==750)==(bits[2]=='1')
