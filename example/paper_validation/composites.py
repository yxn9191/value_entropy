"""Two retained composite evaluators on common, prespecified inputs."""
from dataclasses import dataclass,field
import numpy as np

@dataclass
class Result:
    scores: np.ndarray
    weights: np.ndarray = field(default_factory=lambda: np.array([]))
    diagnostics: dict = field(default_factory=dict)



def _prepare(x, benefits):
    x = np.asarray(x, dtype=float)
    benefits = np.asarray(benefits, dtype=bool)
    if (x.ndim != 2 or benefits.ndim != 1 or not x.shape[0] or not x.shape[1]
            or x.shape[1] != benefits.size or not np.isfinite(x).all()):
        raise ValueError("Expected a nonempty finite criterion matrix")
    active = np.ptp(x, axis=0) > 0
    return x, benefits, active



def _minmax(x, benefits):
    z = (x - x.min(axis=0)) / np.ptp(x, axis=0)
    return np.where(benefits, z, 1 - z)



def _full_weights(w, active):
    full = np.zeros(len(active))
    full[active] = w
    return full



def _tie(n, d, active):
    return Result(np.full(n, 0.5), np.zeros(d), {"constant_columns": np.flatnonzero(~active).tolist(),
                  "degeneracy": "All criteria constant: tied 0.5; no identifiable weights"})



def merec_cocoso(x, benefits, floor=1e-8):
    if not np.isfinite(floor) or not 0 < floor < 1:
        raise ValueError("MEREC/CoCoSo floor must be finite and strictly between 0 and 1")
    x, benefits, active = _prepare(x, benefits)
    n, d = x.shape
    if np.any(x < 0):
        return Result(np.full(n, np.nan), diagnostics={"reason": "Negative raw MEREC values; no translation"})
    if not active.any():
        return _tie(n, d, active)
    raw = x[:, active].copy()
    zeros = np.argwhere(raw == 0).tolist()
    for j in range(raw.shape[1]):
        raw[:, j] = np.maximum(raw[:, j], floor * raw[:, j].max())
    norm = np.where(benefits[active], raw.min(axis=0) / raw, raw / raw.max(axis=0))
    logs = np.abs(np.log(norm))
    effective_d = logs.shape[1]
    s = np.log1p(logs.sum(axis=1) / effective_d)
    removed = np.log1p((logs.sum(axis=1, keepdims=True) - logs) / effective_d)
    effect = np.abs(s[:, None] - removed).sum(axis=0)
    equal = not effect.sum() > 0
    w = effect / effect.sum() if not equal else np.full(effective_d, 1 / effective_d)
    positive = w > 0
    r = _minmax(x[:, active], benefits[active])[:, positive]
    wp = w[positive]
    si, pi = r @ wp, (r ** wp).sum(axis=1)
    floor_used = si.min() == 0 or pi.min() == 0
    if floor_used:
        r = np.maximum(r, floor)
        si, pi = r @ wp, (r ** wp).sum(axis=1)
    a = (si + pi) / (si + pi).sum()
    b = si / si.min() + pi / pi.min()
    c = (0.5 * si + 0.5 * pi) / (0.5 * si.max() + 0.5 * pi.max())
    scores = np.cbrt(a * b * c) + (a + b + c) / 3
    return Result(scores, _full_weights(w, active), {"constant_columns": np.flatnonzero(~active).tolist(),
                  "raw_zero_positions_active": zeros, "relative_raw_floor": floor,
                  "cocoso_r_floor_used": bool(floor_used), "equal_weight_fallback": equal,
                  "removed_denominator": effective_d})



def critic_edas(x, benefits):
    x, benefits, active = _prepare(x, benefits)
    n, d = x.shape
    if np.any(x < 0):
        return Result(np.full(n, np.nan), diagnostics={"reason": "EDAS requires nonnegative raw values"})
    if not active.any():
        return _tie(n, d, active)
    z = _minmax(x[:, active], benefits[active])
    count = z.shape[1]
    info = np.zeros(count)
    if count > 1:
        corr = np.clip(np.corrcoef(z, rowvar=False), -1, 1)
        info = z.std(axis=0, ddof=0) * (1 - corr).sum(axis=1)
    equal = not info.sum() > 1e-15
    w = info / info.sum() if not equal else np.full(count, 1 / count)
    raw = x[:, active]
    avg = raw.mean(axis=0)
    p = np.maximum(0, raw - avg) / avg
    q = np.maximum(0, avg - raw) / avg
    pda, nda = np.where(benefits[active], p, q), np.where(benefits[active], q, p)
    sp, sn = pda @ w, nda @ w
    nsp = sp / sp.max() if sp.max() > 0 else np.zeros(n)
    nsn = 1 - sn / sn.max() if sn.max() > 0 else np.ones(n)
    return Result((nsp + nsn) / 2, _full_weights(w, active),
                  {"constant_columns": np.flatnonzero(~active).tolist(), "equal_weight_fallback": equal,
                   "zero_positive_deviation": bool(sp.max() == 0), "zero_negative_deviation": bool(sn.max() == 0)})
