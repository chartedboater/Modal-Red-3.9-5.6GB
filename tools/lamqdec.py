"""NumPy reference decoder for LookAtMyQuant inkling2 packed linears (ported from runtime_mlx/inkling/kernels.py)."""
import math, numpy as np
from functools import lru_cache

HASH_MULT_U32 = 0x9E3779B1
FMT = {  # name: (k, g, K, hash_mult)
    "ht1": (1, 4, 512, HASH_MULT_U32), "ht2": (2, 4, 512, HASH_MULT_U32), "ht3": (3, 2, 1024, HASH_MULT_U32),
    "rtr1": (1, 1, 4096, 0), "rtr2": (2, 1, 4096, 0), "rtr3": (3, 1, 4096, 0), "rtr4": (4, 1, 4096, 0),
}
FID = {0: "ht1", 1: "ht2", 2: "ht3", 3: "rtr1", 4: "rtr2", 5: "rtr3", 6: "rtr4", 7: "nvfp4"}
NVFP4_E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float64)

def _is_prime(q): return q > 1 and all(q % d for d in range(2, math.isqrt(q) + 1))
def _sylvester(a):
    H = np.ones((1, 1))
    while H.shape[0] < (1 << a): H = np.block([[H, H], [H, -H]])
    return H
def _paley(q):
    sq = {(x * x) % q for x in range(1, q)}
    chi = np.array([0.0] + [1.0 if a in sq else -1.0 for a in range(1, q)])
    idx = (np.arange(q)[None, :] - np.arange(q)[:, None]) % q
    S = np.zeros((q + 1, q + 1)); S[0, 1:] = 1; S[1:, 0] = -1; S[1:, 1:] = chi[idx]
    return S + np.eye(q + 1)

@lru_cache(maxsize=None)
def hadamard_factors(n):
    for a in range(int(math.log2(n)), -1, -1):
        if n % (1 << a): continue
        p = n // (1 << a)
        if p in (1, 2) or (_is_prime(p - 1) and (p - 1) % 4 == 3):
            if p == 1 and a > 1:
                A, B = _sylvester(a // 2), _sylvester(a - a // 2)
            else:
                A = _sylvester(a)
                B = np.array([[1., 1.], [1., -1.]]) if p == 2 else (np.ones((1, 1)) if p == 1 else _paley(p - 1))
            return A, B
    raise ValueError(n)

@lru_cache(maxsize=None)
def hadamard_matrix(n):
    A, B = hadamard_factors(n)
    return np.kron(A, B) / math.sqrt(n)   # orthogonal (Paley conference-type construction is Hadamard here)

def rin_matrix(signs):   # R_in such that x_rot = x @ R_in.T
    n = signs.size
    return hadamard_matrix(n) * signs[None, :].astype(np.float64)

def rout_apply(Y, signs_out):  # y @ R_out  (rows of Y are vectors): z = (A^T Y B) * signs/sqrt(m)
    m = signs_out.size
    A, B = hadamard_factors(m)
    Yr = Y.reshape(-1, A.shape[0], B.shape[0])
    Z = (A.T @ Yr @ B).reshape(Y.shape)
    return Z * (signs_out.astype(np.float64) / math.sqrt(m))

def read_bits(words_u32, bitpos, nbits):
    """words: (..., W) uint32 little-endian bitstream; bitpos: int array; returns uint64 values."""
    w = words_u32.astype(np.uint64)
    W = w.shape[-1]
    wi = bitpos >> 5; off = (bitpos & 31).astype(np.uint64)
    lo = np.where(wi < W, np.take(w, np.minimum(wi, W - 1), axis=-1), 0)
    hi = np.where(wi + 1 < W, np.take(w, np.minimum(wi + 1, W - 1), axis=-1), 0)
    v = (lo >> off) | np.where(off == 0, 0, (hi << (np.uint64(32) - off)) & np.uint64(0xFFFFFFFF))
    return v & np.uint64((1 << nbits) - 1)

def trellis_states(codes_u32, n, k, g):
    """Return (rows, n//g) 12-bit states per weight group, in column order j=0,g,2g,..."""
    js = np.arange(0, n, g)
    pos = (n - js - g) * k
    return read_bits(codes_u32, pos.astype(np.int64), 12)

def lut_index(states, K, hash_mult):
    if hash_mult:
        return ((states * np.uint64(hash_mult)) & np.uint64(0xFFFFFFFF)) >> np.uint64(32 - int(round(math.log2(K))))
    return states

def decode_trellis_rotated(codes_u32, scales, lut, m, n, k, g, K, hash_mult):
    """Q in rotated basis, scaled rows: y = Qs @ x_rot. Returns float64 (m, n)."""
    codes = codes_u32.reshape(m, -1)
    st = trellis_states(codes, n, k, g)
    idx = lut_index(st, K, hash_mult).astype(np.int64)
    lut = np.asarray(lut, dtype=np.float64).reshape(K, g)
    Q = lut[idx].reshape(m, n)
    return Q * np.asarray(scales, dtype=np.float64).reshape(m, 1)

def decode_lm_rotated(codes_u8, scales, levels, m, n, k):
    c = codes_u8.reshape(m, -1).astype(np.uint32)
    if k == 8:
        idx = c
    else:
        t = c.reshape(m, -1, 3)
        v = t[..., 0] | (t[..., 1] << 8) | (t[..., 2] << 16)
        idx = np.stack([(v >> s) & 63 for s in (0, 6, 12, 18)], axis=-1).reshape(m, n)
    lv = np.asarray(levels, dtype=np.float64).reshape(-1)
    return lv[idx] * np.asarray(scales, dtype=np.float64).reshape(m, 1)

def decode_nvfp4(codes_u32, scales_u8, outer, m, n, e4m3_lut):
    c = codes_u32.reshape(m, n // 8).astype(np.uint32)
    nib = np.stack([(c >> (4 * j)) & 15 for j in range(8)], axis=-1).reshape(m, n)
    vals = NVFP4_E2M1[nib]
    bs = np.asarray(e4m3_lut, dtype=np.float64)[scales_u8.reshape(m, n // 16).astype(np.int64)]
    return vals * np.repeat(bs, 16, axis=1) * float(outer)

def e4m3_table():
    t = np.zeros(256)
    for b in range(256):
        s = -1.0 if b & 0x80 else 1.0; e = (b >> 3) & 0xF; mt = b & 7
        t[b] = 0.0 if (e == 15 and mt == 7) else (s * (mt / 8) * 2.0 ** -6 if e == 0 else s * (1 + mt / 8) * 2.0 ** (e - 7))
    return t

def decode_linear_effective(meta, arrays, luts):
    """Effective W (m, n) in the ORIGINAL basis: y = x @ W.T."""
    fmt, m, n, k = meta["fmt"], int(meta["m"]), int(meta["n"]), int(meta["k"])
    safe = meta["safe"]
    codes = arrays[f"lin_{safe}_codes"]; scales = arrays[f"lin_{safe}_scales"]
    if fmt.startswith("lm"):
        Qs = decode_lm_rotated(np.ascontiguousarray(codes).view(np.uint8), scales, arrays[f"lin_{safe}_levels"], m, n, k)
    else:
        kk, g, K, hm = FMT[fmt]
        Qs = decode_trellis_rotated(np.ascontiguousarray(codes).view(np.uint32), scales, luts[fmt], m, n, kk, g, K, hm)
    W = Qs @ rin_matrix(arrays[f"lin_{safe}_signs_in"].astype(np.float64).reshape(-1))
    if meta.get("out_rot", False):
        # y_final = y @ R_out  => W_eff^T = W^T @ R_out => W_eff = R_out^T @ W ; apply rout to columns
        W = rout_apply(W.T, arrays[f"lin_{safe}_signs_out"].reshape(-1)).T
    return W
