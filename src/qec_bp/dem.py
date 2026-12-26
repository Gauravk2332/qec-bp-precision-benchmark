"""Explicit detector-error-model conversion; one column per error instruction."""
from dataclasses import dataclass
import numpy as np
import stim

@dataclass
class Model:
    H: np.ndarray
    O: np.ndarray
    p: np.ndarray

def from_dem(dem):
    flat = dem.flattened()
    errors = [x for x in flat if x.type == "error"]
    H = np.zeros((flat.num_detectors, len(errors)), dtype=np.uint8)
    O = np.zeros((flat.num_observables, len(errors)), dtype=np.uint8)
    p = np.empty(len(errors), dtype=np.float64)
    for col, inst in enumerate(errors):
        args = inst.args_copy()
        if len(args) != 1 or not 0 <= args[0] <= 1:
            raise ValueError("Invalid mechanism probability")
        p[col] = args[0]
        for target in inst.targets_copy():
            if target.is_separator():
                raise ValueError("Unexpected DEM separator: no independent splitting is permitted")
            if target.is_relative_detector_id():
                H[target.val, col] ^= 1
            elif target.is_logical_observable_id():
                O[target.val, col] ^= 1
            else:
                raise ValueError(f"Unexpected error target {target}")
    if len(errors) != flat.num_errors:
        raise ValueError("Mechanism count mismatch")
    return Model(H, O, p)

def make_workload(cfg):
    c = stim.Circuit.generated("surface_code:rotated_memory_z",
        distance=cfg["distance"], rounds=cfg["rounds"], **cfg["noise"])
    # Do not permit approximate disjoint channels or split hyperedges.
    dem = c.detector_error_model(decompose_errors=False, approximate_disjoint_errors=False)
    return c, dem, from_dem(dem)

def sample_circuit(c, shots, seed):
    s, o = c.compile_detector_sampler(seed=seed).sample(shots, separate_observables=True)
    return s.astype(np.uint8), o.astype(np.uint8)

def verify_dem(dem, model, shots=100, seed=2332):
    s, o, e = dem.flattened().compile_sampler(seed=seed).sample(shots, return_errors=True)
    e = e.astype(np.uint8)
    if e.shape[1] != model.H.shape[1]:
        raise AssertionError("DEM error vector width mismatch")
    np.testing.assert_array_equal((e @ model.H.T) % 2, s)
    np.testing.assert_array_equal((e @ model.O.T) % 2, o)
    return True

