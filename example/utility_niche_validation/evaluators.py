"""Prespecified standard operators. Rows are DMUs, columns are business criteria."""
from dataclasses import dataclass, field
import numpy as np
from scipy.optimize import linprog


@dataclass
class Result:
    scores: np.ndarray
    weights: np.ndarray = field(default_factory=lambda: np.array([]))
    diagnostics: dict = field(default_factory=dict)


def business_matrix(runs):
    # This allowlist is intentional: external outcomes/VE/U_sys cannot enter baselines.
    split = all(c in runs and runs[c].notna().all() for c in ("processing_cost", "other_cost"))
    cols = ["gross_reward", "processing_cost", "other_cost"] if split else ["gross_reward", "total_cost"]
    missing = [c for c in cols if c not in runs]
    if missing:
        raise ValueError(f"Missing business columns: {missing}")
    x = runs[cols].to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("Business matrix incomplete; retain all runs and mark baselines N/A")
    if split and "total_cost" in runs and runs.total_cost.notna().all():
        if not np.allclose(x[:, 1:].sum(axis=1), runs.total_cost, rtol=1e-9, atol=1e-8):
            raise ValueError("Cost parts do not add to total_cost")
    return x, np.array([True] + [False] * (len(cols) - 1)), cols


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


def ewm_topsis(x, benefits):
    x, benefits, active = _prepare(x, benefits)
    n, d = x.shape
    if not active.any() or n == 1:
        return _tie(n, d, active)
    z = _minmax(x[:, active], benefits[active])
    p = z / z.sum(axis=0)
    plog = np.zeros_like(p)
    mask = p > 0
    plog[mask] = p[mask] * np.log(p[mask])
    information = np.maximum(0, 1 + plog.sum(axis=0) / np.log(n))
    w = information / information.sum() if information.sum() > 0 else np.full(z.shape[1], 1 / z.shape[1])
    v = z / np.linalg.norm(z, axis=0) * w
    plus = np.linalg.norm(v - v.max(axis=0), axis=1)
    minus = np.linalg.norm(v - v.min(axis=0), axis=1)
    scores = np.divide(minus, plus + minus, out=np.full(n, 0.5), where=plus + minus > 0)
    return Result(scores, _full_weights(w, active), {"constant_columns": np.flatnonzero(~active).tolist()})


def dea(x, benefits, vrs=False):
    x, benefits, _ = _prepare(x, benefits)
    n = len(x)
    if not benefits.any() or benefits.all():
        raise ValueError("DEA requires both inputs and outputs")
    if np.any(x < 0):
        return Result(np.full(n, np.nan), diagnostics={"reason": "Negative DEA inputs/outputs; no translation"})
    inputs, outputs = x[:, ~benefits], x[:, benefits]
    # Changing a criterion's units must not change CCR/BCC efficiency. Scaling
    # each LP row also prevents HiGHS from treating tiny physical units as zero.
    input_scale, output_scale = inputs.max(axis=0), outputs.max(axis=0)
    scaled_inputs = np.divide(inputs, input_scale, out=np.zeros_like(inputs), where=input_scale > 0)
    scaled_outputs = np.divide(outputs, output_scale, out=np.zeros_like(outputs), where=output_scale > 0)
    scores, details = np.full(n, np.nan), []
    for o in range(n):
        if not outputs[o].sum() or not inputs[o].sum():
            details.append({"dmu": o, "reason": "Zero output or all-zero inputs"})
            continue
        a = np.vstack([np.column_stack([scaled_inputs.T, -scaled_inputs[o]]),
                       np.column_stack([-scaled_outputs.T, np.zeros(outputs.shape[1])])])
        b = np.r_[np.zeros(inputs.shape[1]), -scaled_outputs[o]]
        kwargs = {"A_eq": np.array([[1.] * n + [0.]]), "b_eq": [1.]} if vrs else {}
        lp = linprog(np.r_[np.zeros(n), 1.], A_ub=a, b_ub=b, bounds=(0, None), method="highs", **kwargs)
        record = {"dmu": o, "status": int(lp.status), "message": lp.message}
        if lp.success:
            scaled_residual = float(np.maximum(a @ lp.x - b, 0).max())
            raw_residuals = np.r_[inputs.T @ lp.x[:-1] - lp.x[-1] * inputs[o],
                                  outputs[o] - outputs.T @ lp.x[:-1]]
            residual = float(np.maximum(raw_residuals, 0).max())
            record.update(theta=float(lp.x[-1]), lambda_=lp.x[:-1].tolist(), max_constraint_violation=residual,
                          max_scaled_constraint_violation=scaled_residual)
            if scaled_residual <= 1e-7 and lp.x[-1] <= 1 + 1e-7:
                # The efficient frontier is a mathematical tie at 1. Preserve
                # the raw LP theta above, but do not turn solver noise into ranks.
                scores[o] = 1.0 if abs(lp.x[-1] - 1) <= 1e-7 else lp.x[-1]
            else:
                record["reason"] = "LP constraint/bound validation failed"
        details.append(record)
    finite = np.isfinite(scores)
    return Result(scores, diagnostics={"orientation": "input", "returns_to_scale": "BCC" if vrs else "CCR",
                  "lp": details, "input_scales": input_scale.tolist(), "output_scales": output_scale.tolist(),
                  "efficiency_one_tie_tolerance": 1e-7,
                  "efficient_fraction": float(np.isclose(scores[finite], 1).mean()) if finite.any() else None})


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


OPERATORS = {"DEA": dea, "EWM-TOPSIS": ewm_topsis, "MEREC-CoCoSo": merec_cocoso, "CRITIC-EDAS": critic_edas}
