import numpy as np
import pytest
from lcr_o.site_check import check_clone, replay, slope, touched, native


def test_reject_central_residual():
    z=np.full((4,4),1940.)
    check_clone(z,z+.5)
    with pytest.raises(ValueError):
        check_clone(z,z*0)


def test_diagonal_side_cells():
    assert touched([(0,1),(1,0)])==[(0,0),(0,1),(1,0),(1,1)]


def test_metric_plane():
    z=np.arange(4)[None,:]*5+np.zeros((4,4))
    np.testing.assert_allclose(slope(z),45)


def test_wrong_grid():
    class Fake:
        crs=None
        shape=(3200,3200)
        count=1
    with pytest.raises(ValueError):
        native(Fake())


def test_site_replay():
    result=replay()
    assert result['p95_deg'] < .01
    assert len(result['routes'])==16
    assert result['z_rms_mae_m'] < .05
    # Regression test of the known scientific discrepancy.
    assert result['rms_screen_pass'] is False
    assert result['slope_rms_mae_deg'] == pytest.approx(.290164, abs=.00001)
