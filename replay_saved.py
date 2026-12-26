"""Replay stored inputs, never regenerate samples or fit/tune decoder parameters."""
from pathlib import Path
import argparse,hashlib,json,numpy as np
from qec_bp.dem import Model
from qec_bp.decoder import MinSum,MODES
from verify_results import verify

def replay(folder):
    folder=Path(folder)
    meta=json.loads((folder/"summary.json").read_text(encoding="utf-8"))["protocol"]
    with np.load(folder/"samples.npz") as d:
        s,o,H,O,p=(d[k] for k in ("syndromes","observables","H","O","probabilities"))
    assert hashlib.sha256(s.tobytes()+o.tobytes()).hexdigest()==meta["input_sha256"]
    cfg=meta["config"]; dec=MinSum(H,p,cfg["max_iter"],cfg["ms_factor"])
    for mode in MODES:
        with np.load(folder/f"{mode}_corrections.npz") as d: expected=d["correction"]
        actual=dec.decode(s,mode)
        np.testing.assert_array_equal(actual.correction,expected)
        print(f"{folder.name}: {mode}, {len(s)} exact correction vectors reproduced")
    verify(folder)

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("folder");replay(parser.parse_args().folder)

