"""Batched flooding normalized min-sum with identical graph and storage modes."""
from dataclasses import dataclass
import numpy as np
from scipy.sparse import csr_matrix
from ldpc import BpDecoder

MODES = ("fp32_clipped", "int8", "fp32_unclipped")
CLIP = np.float32(20.)
SCALE = np.float32(6.)
HARD = np.float32(1e6)

def store_messages(x, mode):
    x = np.asarray(x, dtype=np.float32)
    if mode == "fp32_unclipped":
        return x.copy()
    z = np.clip(x, -CLIP, CLIP)
    if mode == "fp32_clipped":
        return z.astype(np.float32, copy=False)
    if mode == "int8":
        return np.clip(np.rint(z * SCALE), -120, 120).astype(np.int8)
    raise ValueError(f"Unknown mode: {mode}")

def read_messages(x, mode):
    return x.astype(np.float32) / SCALE if mode == "int8" else x

@dataclass
class Decoded:
    correction: np.ndarray
    converged: np.ndarray
    iterations: np.ndarray
    payload_bytes: int
    raw_iterations: np.ndarray | None = None

class MinSum:
    def __init__(self, H, p, max_iter=32, factor=.75):
        self.H = np.asarray(H, dtype=np.uint8)
        self.p = np.asarray(p, dtype=float)
        self.max_iter = int(max_iter)
        self.factor = np.float32(factor)
        if self.H.ndim != 2 or self.p.shape != (self.H.shape[1],):
            raise ValueError("Inconsistent matrix/prior shape")
        if np.any((self.p < 0) | (self.p > 1)):
            raise ValueError("Probability outside [0,1]")
        self.fixed = (self.p == 0) | (self.p == 1)
        self.fixed_bits = (self.p == 1).astype(np.uint8)
        self.free = np.flatnonzero(~self.fixed)
        self.Hf = self.H[:, self.free]
        self.Hfs = csr_matrix(self.Hf.astype(np.int32))
        self.prior = np.log((1-self.p[self.free])/self.p[self.free]).astype(np.float32)
        self.check, self.var = np.nonzero(self.Hf)
        self.check_edges = [np.flatnonzero(self.check == i) for i in range(self.Hf.shape[0])]
        self.var_edges = [np.flatnonzero(self.var == j) for j in range(self.Hf.shape[1])]
        self.shift = (self.H @ self.fixed_bits) % 2

    def decode(self, syndromes, mode):
        s = np.asarray(syndromes, dtype=np.uint8)
        if s.ndim != 2 or s.shape[1] != self.H.shape[0] or np.any(s > 1):
            raise ValueError("Invalid syndrome matrix")
        s = s ^ self.shift[None, :]
        n = s.shape[0]
        E = len(self.var)
        v2c = store_messages(np.broadcast_to(self.prior[self.var], (n,E)), mode)
        c2v = store_messages(np.zeros((n,E), dtype=np.float32), mode)
        # The same two arrays exist for all modes; excludes temporary arrays, priors and graph.
        payload = v2c.nbytes + c2v.nbytes
        guess = np.broadcast_to((self.prior < 0).astype(np.uint8), (n,len(self.free))).copy()
        def matched(bits):
            return np.all((self.Hfs @ bits.T).T % 2 == s, axis=1)
        converged = matched(guess)
        iterations = np.zeros(n, dtype=np.int32)
        for it in range(1,self.max_iter+1):
            active = np.flatnonzero(~converged)
            if not len(active):
                break
            v = read_messages(v2c[active], mode)
            raw = np.empty_like(v)
            for i, idx in enumerate(self.check_edges):
                if not len(idx):
                    continue
                parity = 1 - 2 * s[active,i].astype(np.float32)
                if len(idx) == 1:
                    raw[:,idx[0]] = parity * HARD
                    continue
                z = v[:,idx]
                sign = np.where(z < 0,-1.,1.).astype(np.float32)
                prod = np.prod(sign, axis=1) * parity
                magnitude = np.abs(z)
                jmin = np.argmin(magnitude,axis=1)
                mins = np.partition(magnitude,1,axis=1)[:,:2]
                exclude = np.broadcast_to(mins[:,0,None], z.shape).copy()
                exclude[np.arange(len(active)),jmin] = mins[:,1]
                raw[:,idx] = self.factor * prod[:,None] * sign * exclude
            c2v[active] = store_messages(raw,mode)
            c = read_messages(c2v[active], mode)
            belief = np.broadcast_to(self.prior,(len(active),len(self.free))).copy()
            for j, idx in enumerate(self.var_edges):
                if len(idx):
                    belief[:,j] += np.sum(c[:,idx],axis=1,dtype=np.float32)
            guess[active] = belief < 0
            iterations[active] = it
            converged = matched(guess)
            v2c[active] = store_messages(belief[:,self.var] - c, mode)
        result = np.broadcast_to(self.fixed_bits,(n,len(self.p))).copy()
        result[:,self.free] = guess
        return Decoded(result,converged,iterations,payload)

def reference_decode(model, syndromes, max_iter=32, factor=.75):
    # Only call library on stochastic columns; fixed mechanisms must be normalized separately.
    if np.any((model.p <= 0)|(model.p >= 1)):
        raise ValueError("Reference workload must have strictly stochastic probabilities")
    decoder = BpDecoder(csr_matrix(model.H), error_channel=model.p,
        bp_method="minimum_sum", schedule="parallel", max_iter=max_iter,
        ms_scaling_factor=factor, omp_thread_count=1, input_vector_type="syndrome")
    cs, conv, it, raw = [],[],[],[]
    for s in syndromes:
        c = np.array(decoder.decode(s), dtype=np.uint8, copy=True)
        ok = bool(decoder.converge)
        n = int(decoder.iter)
        # ldpc 2.4.1 reuses its previous iteration counter on a zero-syndrome
        # early return. A fresh instance reports zero. Preserve both values.
        normal = 0 if not np.any(s) and ok and not np.any(c) else n
        cs.append(c); conv.append(ok); it.append(normal); raw.append(n)
    return Decoded(np.array(cs), np.array(conv), np.array(it), -1, np.array(raw))


