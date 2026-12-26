import numpy as np
from qec_bp.dem import Model
from qec_bp.decoder import Decoded
from qec_bp.metrics import outcomes, summarize, paired

def test_all_shot_failure():
    m=Model(np.array([[1,1]],np.uint8),np.array([[1,0]],np.uint8),np.array([.1,.1]))
    s=np.array([[0],[1],[1],[1]],np.uint8); o=np.array([[0],[0],[0],[0]],np.uint8)
    d=Decoded(np.array([[0,0],[0,1],[1,0],[0,0]],np.uint8),np.array([1,1,1,0],bool),np.array([0,1,2,32]),32)
    a=outcomes(m,s,o,d); t=summarize(d,a)
    assert t["all_shot_failure"]==2
    assert t["conditional_logical_errors"]==1 and t["conditional_denominator"]==3
    assert paired([0,1,0,0],[1,0,0,1])["discordant"]==3

