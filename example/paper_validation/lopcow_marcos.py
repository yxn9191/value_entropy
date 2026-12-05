"""Standard LOPCOW weights and MARCOS utility, with explicit domain handling.

Application: Asker and Kilinc (2025), doi:10.30798/makuiibf.1495165.
LOPCOW: Ecer and Pamucar (2022), doi:10.1016/j.omega.2022.102690.
MARCOS: Stevic et al. (2020), doi:10.1016/j.cie.2019.106231.
"""
from dataclasses import dataclass, field
import numpy as np


@dataclass
class Result:
    scores: np.ndarray
    weights: np.ndarray
    diagnostics: dict = field(default_factory=dict)
    intermediates: dict = field(default_factory=dict)


def lopcow_weights(x, benefits, ddof=1):
    """Return weights for varying columns, preserving zeros in min-max data."""
    x = np.asarray(x, dtype=float)
    benefits = np.asarray(benefits, dtype=bool)
    if (x.ndim != 2 or benefits.shape != (x.shape[1],) or x.shape[0] < 2
            or not x.shape[1] or not np.isfinite(x).all()):
        raise ValueError("Expected a finite decision matrix with at least two alternatives")
    if ddof not in (0, 1):
        raise ValueError("ddof must be 0 or 1")
    active = np.ptp(x, axis=0) > 0
    weights = np.zeros(x.shape[1])
    if not active.any():
        return weights, active, np.empty((len(x), 0)), np.array([])
    raw = x[:, active]
    z = (raw - raw.min(axis=0)) / np.ptp(raw, axis=0)
    z = np.where(benefits[active], z, 1 - z)
    rms = np.sqrt(np.mean(z ** 2, axis=0))
    sigma = np.std(z, axis=0, ddof=ddof)
    pv = np.abs(np.log(rms / sigma)) * 100
    if not np.isfinite(pv).all() or pv.sum() <= 0:
        raise ValueError("LOPCOW has no identifiable weights for this matrix")
    weights[active] = pv / pv.sum()
    return weights, active, z, pv


def marcos(x, benefits, weights):
    """MARCOS for strictly positive raw criteria and externally given weights."""
    x = np.asarray(x, dtype=float)
    benefits = np.asarray(benefits, dtype=bool)
    weights = np.asarray(weights, dtype=float)
    if (x.ndim != 2 or benefits.shape != (x.shape[1],)
            or weights.shape != benefits.shape or not np.isfinite(x).all()
            or not np.isfinite(weights).all() or np.any(x <= 0)
            or np.any(weights < 0) or not weights.sum() > 0):
        raise ValueError("MARCOS requires positive raw criteria and nonnegative nonzero weights")
    ideal = np.where(benefits, x.max(axis=0), x.min(axis=0))
    anti = np.where(benefits, x.min(axis=0), x.max(axis=0))
    extended = np.vstack((x, ideal, anti))
    norm = np.empty_like(extended)
    norm[:, benefits] = extended[:, benefits] / ideal[benefits]
    norm[:, ~benefits] = ideal[~benefits] / extended[:, ~benefits]
    weighted = norm @ weights
    k_plus = weighted[:-2] / weighted[-2]
    k_minus = weighted[:-2] / weighted[-1]
    f_plus = k_minus / (k_plus + k_minus)
    f_minus = k_plus / (k_plus + k_minus)
    utility = (k_plus + k_minus) / (1 + (1 - f_plus) / f_plus + (1 - f_minus) / f_minus)
    return utility, dict(ideal=ideal, anti_ideal=anti,
                         normalized=norm[:-2], weighted_sum=weighted[:-2],
                         ideal_sum=float(weighted[-2]), anti_ideal_sum=float(weighted[-1]),
                         k_plus=k_plus, k_minus=k_minus, f_plus=f_plus, f_minus=f_minus)


def lopcow_marcos(x, benefits, floor=1e-8, ddof=1):
    """Fit LOPCOW on unmodified inputs; floor zeros only for MARCOS ratios.

    floor=None keeps the strict positive MARCOS domain and returns undefined
    scores if a varying criterion contains zero. No label is used anywhere.
    """
    x = np.asarray(x, dtype=float)
    benefits = np.asarray(benefits, dtype=bool)
    if floor is not None and (not np.isfinite(floor) or not 0 < floor < 1):
        raise ValueError("floor must be None or strictly between 0 and 1")
    weights, active, z, pv = lopcow_weights(x, benefits, ddof=ddof)
    info = dict(constant_columns=np.flatnonzero(~active).tolist(), ddof=ddof,
                relative_floor=floor, weighting_uses_unmodified_raw=True)
    if not active.any():
        info['reason'] = 'All criteria constant: tied scores and unidentified correlation'
        return Result(np.full(len(x), 0.5), weights, info)
    raw = x[:, active].copy()
    if np.any(raw < 0):
        info['reason'] = 'Negative varying MARCOS input; no translation performed'
        return Result(np.full(len(x), np.nan), weights, info)
    info['zero_positions_active'] = np.argwhere(raw == 0).tolist()
    if floor is None and np.any(raw == 0):
        info['reason'] = 'Zero varying raw input outside strict positive MARCOS domain'
        return Result(np.full(len(x), np.nan), weights, info)
    before = raw.copy()
    if floor is not None:
        raw = np.maximum(raw, floor * raw.max(axis=0))
    info['floored_positions_active'] = np.argwhere(raw != before).tolist()
    scores, intermediate = marcos(raw, benefits[active], weights[active])
    assert np.isfinite(scores).all()
    intermediate.update(raw_for_marcos=raw, normalized_for_lopcow=z, percentage_values=pv)
    return Result(scores, weights, info, intermediate)
