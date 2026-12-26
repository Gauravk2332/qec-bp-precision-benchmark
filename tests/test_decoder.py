import numpy as np
from qec_bp.decoder import MinSum, MODES, store_messages, read_messages, reference_decode
from qec_bp.dem import Model

def test_quantization():
    x=np.array([-200,-20,-.25,-.083333333,0,.083333333,.25,20,200],np.float32)
    q=store_messages(x,"int8")
    assert q.dtype==np.int8
    assert q.min()==-120 and q.max()==120
    np.testing.assert_array_equal(q,-q[::-1])
    np.testing.assert_array_equal(store_messages(np.array([.25,.75],np.float32),"int8"),[2,4])
    assert store_messages(x,"fp32_clipped").dtype==np.float32
    assert np.max(np.abs(read_messages(q,"int8")-np.clip(x,-20,20)))<=1/12+1e-6

def test_unique_tree_reference():
    # Nondegenerate two-check tree. Enumerate all errors for unique likelihood optimum.
    H=np.array([[1,1,0],[0,1,1]],np.uint8)
    p=np.array([.1,.001,.1]); s=np.array([[0,0],[1,0],[0,1],[1,1]],np.uint8)
    patterns=np.array([[int((i>>j)&1) for j in range(3)] for i in range(8)],np.uint8)
    cost=-(patterns*np.log(p)+(1-patterns)*np.log(1-p)).sum(axis=1)
    best=np.array([patterns[np.argmin(np.where(np.all((patterns@H.T)%2==z,axis=1),cost,np.inf))] for z in s])
    dec=MinSum(H,p)
    for mode in MODES:
        a=dec.decode(s,mode)
        assert np.all(a.converged)
        np.testing.assert_array_equal(a.correction,best)
        np.testing.assert_array_equal(a.correction,dec.decode(s,mode).correction)
    ref=reference_decode(Model(H,np.array([[1,0,0]],np.uint8),p),s)
    assert np.all(ref.converged)
    np.testing.assert_array_equal(ref.correction,best)

def test_fixed_bits_and_empty_check():
    H=np.array([[1,1,0],[0,0,0]],np.uint8); p=np.array([1.,.05,0.])
    a=MinSum(H,p).decode(np.array([[1,0],[0,0],[1,1]],np.uint8),"int8")
    np.testing.assert_array_equal(a.converged,[True,True,False])
    np.testing.assert_array_equal(a.correction[:2],[[1,0,0],[1,1,0]])

def test_zero_syndrome_and_tie():
    H=np.array([[1,1]],np.uint8); p=np.array([.5,.1])
    a=MinSum(H,p).decode(np.array([[0]],np.uint8),"fp32_unclipped")
    assert a.iterations[0]==0
    np.testing.assert_array_equal(a.correction,[[0,0]])


