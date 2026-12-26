import numpy as np
from qec_bp.dem import Model
from qec_bp.decoder import MinSum, reference_decode
def test_reference_nonconvergence_convention():
    # Scaling can prevent convergence even on a tree. Retain this diagnostic:
    # exact MAP optimality is not guaranteed by normalized min-sum with early stopping.
    H=np.array([[1,1,0],[0,1,1]],np.uint8);p=np.array([.03,.12,.04])
    s=np.array([[0,0],[1,0],[0,1],[1,1]],np.uint8)
    a=MinSum(H,p).decode(s,"fp32_unclipped")
    b=reference_decode(Model(H,np.array([[1,0,0]],np.uint8),p),s)
    np.testing.assert_array_equal(a.correction,b.correction)
    np.testing.assert_array_equal(a.converged,b.converged)
    np.testing.assert_array_equal(a.iterations,b.iterations)
    assert not a.converged[1] and a.iterations[1]==32
    assert a.iterations[0]==0
def test_reference_tie_zero_initial():
    H=np.array([[1,1]],np.uint8);p=np.array([.5,.1]);s=np.array([[0],[1]],np.uint8)
    a=MinSum(H,p).decode(s,"fp32_unclipped")
    b=reference_decode(Model(H,np.array([[1,0]],np.uint8),p),s)
    np.testing.assert_array_equal(a.correction,b.correction)
    np.testing.assert_array_equal(a.iterations,b.iterations)

def test_reference_zero_after_nonzero():
    H=np.array([[1,1]],np.uint8);p=np.array([.01,.2]);s=np.array([[1],[0],[1],[0]],np.uint8)
    a=MinSum(H,p).decode(s,"fp32_unclipped")
    b=reference_decode(Model(H,np.array([[1,0]],np.uint8),p),s)
    np.testing.assert_array_equal(a.correction,b.correction)
    np.testing.assert_array_equal(a.iterations,b.iterations)
    assert b.raw_iterations is not None
    assert b.iterations[1]==b.iterations[3]==0
