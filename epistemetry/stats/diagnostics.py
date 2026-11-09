"""Did the chains mix? The rank-normalized and folded split R-hat and the bulk and tail effective
sample sizes of Vehtari, Gelman, Simpson, Carpenter and Bürkner (*Bayesian Analysis* 2021,
arXiv:1903.08008), and a gate over them. numpy only: the package re-exports this module, and
importing it must not load scipy.

Every chain is split in two, so that a chain that drifts shows as two chains that disagree. The
effective sample size follows Stan: the chains' pooled autocorrelation, summed by Geyer's initial
positive and monotone sequence. A quantity that does not vary has R-hat 1 and the full sample; a
quantity with a non-finite draw has R-hat infinity and no effective sample, so the gate names it.

A fit that fails the gate is not stored (spec 2026-09-22 §5): a rating from chains that did not
mix has an interval that means nothing.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np


class _Split(NamedTuple):
    z: np.ndarray            # (2 chains, draws // 2, P); non-finite components zeroed
    finite: np.ndarray       # (P,) every draw of the component is finite
    constant: np.ndarray     # (P,) finite, and every draw is the same number


def _split(x: np.ndarray) -> _Split:
    """(chains, draws, *shape) -> halves of every chain, the trailing axes flattened.

    Whether a component varies is decided on the draws themselves (their range), not on a
    variance computed from a mean that need not be exact: 1/3 repeated is constant, and
    a NaN is neither constant nor mixing."""
    z = x.reshape(x.shape[0], x.shape[1], -1)
    n = z.shape[1] // 2
    finite = np.isfinite(z).all(axis=(0, 1))
    z = np.where(finite, z, 0.0)
    constant = finite & (np.ptp(z, axis=(0, 1)) == 0.0)
    return _Split(np.concatenate([z[:, :n], z[:, n:2 * n]], axis=0), finite, constant)


def _split_r_hat(x: np.ndarray) -> np.ndarray:
    """1 for a constant quantity, infinity for a non-finite one."""
    z, finite, constant = _split(x)
    n = z.shape[1]
    within = z.var(axis=1, ddof=1).mean(axis=0)
    between = n * z.mean(axis=1).var(axis=0, ddof=1)
    var_plus = (n - 1) / n * within + between / n
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.sqrt(var_plus / within)
    r = np.where(within > 0, r, np.where(between > 0, np.inf, 1.0))
    r = np.where(constant, 1.0, np.where(finite, r, np.inf))
    return np.asarray(r).reshape(x.shape[2:])


def _ess(x: np.ndarray) -> np.ndarray:
    """The full sample for a constant quantity, 0 for a non-finite one."""
    z, finite, constant = _split(x)
    m, n, p = z.shape
    zc = z - z.mean(axis=1, keepdims=True)
    f = np.fft.rfft(zc, n=2 * n, axis=1)
    acov = np.fft.irfft(f * np.conj(f), n=2 * n, axis=1)[:, :n, :] / n
    mean_var = acov[:, 0, :] * n / (n - 1)
    mean_var = mean_var.mean(axis=0)
    var_plus = mean_var * (n - 1) / n + z.mean(axis=1).var(axis=0, ddof=1)
    mean_acov = acov.mean(axis=0)
    out = np.empty(p)
    for j in range(p):
        if not finite[j]:
            out[j] = 0.0
            continue
        if constant[j] or not var_plus[j] > 0.0:
            out[j] = m * n
            continue
        rho = 1.0 - (mean_var[j] - mean_acov[:, j]) / var_plus[j]
        rho[0] = 1.0
        pair = rho[0:n - 1:2] + rho[1:n:2]               # P_k = rho_2k + rho_2k+1
        bad = np.nonzero(~(pair > 0.0))[0]
        stop = int(bad[0]) if bad.size else len(pair)
        tau = -1.0 + 2.0 * float(np.minimum.accumulate(pair[:stop]).sum()) if stop else 1.0
        out[j] = m * n / max(tau, 1.0 / math.log10(m * n))
    return out.reshape(x.shape[2:])


#: Acklam's rational approximation to the normal quantile (relative error below 1.2e-9): numpy
#: has no inverse of the normal CDF, and this module must not import scipy.
_A = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
      1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00)
_B = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
      6.680131188771972e+01, -1.328068155288572e+01)
_C = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
      -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00)
_D = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
      3.754408661907416e+00)
_P_LOW = 0.02425


def _polyval(coef: tuple[float, ...], x: np.ndarray) -> np.ndarray:
    out = np.zeros_like(x)
    for c in coef:
        out = out * x + c
    return out


def _normal_quantile(p: np.ndarray) -> np.ndarray:
    """The standard normal's quantile at each of `p`, all strictly inside (0, 1)."""
    p = np.asarray(p, dtype=np.float64)
    out = np.empty_like(p)
    low, high = p < _P_LOW, p > 1.0 - _P_LOW
    mid = ~(low | high)
    q = p[mid] - 0.5
    r = q * q
    out[mid] = _polyval(_A, r) * q / (_polyval(_B, r) * r + 1.0)
    for mask, sign, tail in ((low, 1.0, p[low]), (high, -1.0, 1.0 - p[high])):
        s = np.sqrt(-2.0 * np.log(tail))
        out[mask] = sign * _polyval(_C, s) / (_polyval(_D, s) * s + 1.0)
    return out


def _ranks(x: np.ndarray) -> np.ndarray:
    """Each column's ranks down axis 0, from 1, ties given their average."""
    n, p = x.shape
    order = np.argsort(x, axis=0, kind="stable")
    s = np.take_along_axis(x, order, axis=0)
    new = np.ones((n, p), dtype=bool)
    new[1:] = s[1:] != s[:-1]
    group = np.cumsum(new, axis=0) - 1 + np.arange(p)[None, :] * n      # unique across columns
    flat = group.ravel()
    position = np.broadcast_to(np.arange(1.0, n + 1.0)[:, None], (n, p)).ravel()
    mean = (np.bincount(flat, weights=position, minlength=n * p)
            / np.maximum(np.bincount(flat, minlength=n * p), 1))
    out = np.empty((n, p))
    np.put_along_axis(out, order, mean[flat].reshape(n, p), axis=0)
    return out


def _rank_normalized(z: np.ndarray) -> np.ndarray:
    """(chains, draws, P) -> the normal scores of each component's ranks over every draw of
    every chain (Blom's offset, as Vehtari et al.)."""
    c, d, p = z.shape
    r = _ranks(z.reshape(c * d, p))
    return _normal_quantile((r - 0.375) / (c * d + 0.25)).reshape(c, d, p)


def _finite(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(chains, draws, *shape) -> (chains, draws, P) with non-finite components zeroed, and which
    components were finite. Every public statistic enters here, so this is where too few draws
    are refused."""
    if x.shape[1] < 4:
        raise ValueError(f"diagnostics need at least 4 draws per chain, got {x.shape[1]}")
    z = x.reshape(x.shape[0], x.shape[1], -1)
    finite = np.isfinite(z).all(axis=(0, 1))
    return np.where(finite, z, 0.0), finite


def r_hat(x: np.ndarray) -> np.ndarray:
    """The larger of the rank-normalized split R-hat and the same of the draws folded about
    their median: a chain that agrees in location but not in scale fails the second. 1 for a
    constant quantity, infinity for a non-finite one."""
    z, finite = _finite(x)
    folded = np.abs(z - np.median(z, axis=(0, 1)))
    r = np.maximum(_split_r_hat(_rank_normalized(z)), _split_r_hat(_rank_normalized(folded)))
    return np.asarray(np.where(finite, r, np.inf)).reshape(x.shape[2:])


def effective_sample_size(x: np.ndarray) -> np.ndarray:
    """The smaller of the bulk effective sample size (of the rank-normalized draws) and the
    tail one (the smaller of the indicators of the 5% and 95% quantiles). The full sample for a
    constant quantity, 0 for a non-finite one."""
    z, finite = _finite(x)
    pooled = z.reshape(-1, z.shape[2])
    q05, q95 = np.quantile(pooled, [0.05, 0.95], axis=0)
    bulk = _ess(_rank_normalized(z))
    tail = np.minimum(_ess((z <= q05).astype(np.float64)), _ess((z <= q95).astype(np.float64)))
    return np.asarray(np.where(finite, np.minimum(bulk, tail), 0.0)).reshape(x.shape[2:])


def bulk_effective_sample_size(x: np.ndarray) -> np.ndarray:
    """The bulk effective sample size alone, of the rank-normalized draws: how well the chains know a quantity's
    center and spread, without `effective_sample_size`'s tail term. The full sample for a constant quantity, 0 for a
    non-finite one."""
    z, finite = _finite(x)
    return np.asarray(np.where(finite, _ess(_rank_normalized(z)), 0.0)).reshape(x.shape[2:])


class Diagnostics(NamedTuple):
    r_hat_max: float
    r_hat_worst: str
    ess_min: float
    ess_worst: str
    divergences: int


def _name(label: str, shape: tuple[int, ...], flat: int) -> str:
    if not shape:
        return label
    return label + "[" + ",".join(str(int(i)) for i in np.unravel_index(flat, shape)) + "]"


def diagnose(quantities: Mapping[str, np.ndarray], divergences: int) -> Diagnostics:
    """The worst R-hat and the smallest effective sample size over `quantities`, each shaped
    (chains, draws, *shape), and which quantity they belong to."""
    r_max, r_name, e_min, e_name = 0.0, "", math.inf, ""
    for label, x in quantities.items():
        r = np.atleast_1d(r_hat(x)).ravel()
        e = np.atleast_1d(effective_sample_size(x)).ravel()
        i, j = int(np.argmax(r)), int(np.argmin(e))
        if float(r[i]) > r_max:
            r_max, r_name = float(r[i]), _name(label, x.shape[2:], i)
        if float(e[j]) < e_min:
            e_min, e_name = float(e[j]), _name(label, x.shape[2:], j)
    return Diagnostics(r_max, r_name, e_min, e_name, divergences)


@dataclass(frozen=True, kw_only=True)
class Gate:
    """What a fit must pass to be stored: split R-hat at most `r_hat_max`, effective sample size at least `ess_min`,
    at most `max_divergences` divergent transitions. Every bound decides whether a fit is used, so every one is stated
    where the caller is configured (consumer's stored ratings: 1.05, 100 and 0)."""

    r_hat_max: float
    ess_min: float
    max_divergences: int

    def violations(self, d: Diagnostics) -> list[str]:
        out: list[str] = []
        if not d.r_hat_max <= self.r_hat_max:
            out.append(f"R-hat {d.r_hat_max:.3f} exceeds {self.r_hat_max} ({d.r_hat_worst})")
        if not d.ess_min >= self.ess_min:
            out.append(f"effective sample size {d.ess_min:.0f} is below {self.ess_min:.0f} "
                       f"({d.ess_worst})")
        if d.divergences > self.max_divergences:
            out.append(f"{d.divergences} divergent transitions exceed {self.max_divergences}")
        return out
