import numpy as np
import stim
import pytest
from qec_bp.dem import from_dem, verify_dem, make_workload

def test_flatten_and_duplicate_targets():
    dem=stim.DetectorErrorModel("error(0.1) D0 D0 D1 L0\nerror(0.1) D1 L0\nrepeat 2 {\nerror(0.2) D0 L0\nshift_detectors 2\n}")
    m=from_dem(dem)
    assert m.H.shape[1]==4 and m.O.shape[1]==4
    np.testing.assert_array_equal(m.H[:,0],m.H[:,1])
    assert verify_dem(dem,m,100)

def test_separator_rejected():
    with pytest.raises(ValueError):
        from_dem(stim.DetectorErrorModel("error(0.1) D0 ^ D1"))

def test_actual_dem():
    import json
    from pathlib import Path
    cfg=json.loads(Path("configs/pilot.json").read_text())
    _,dem,m=make_workload(cfg)
    assert verify_dem(dem,m)

