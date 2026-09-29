"""Did the chains mix? Split R-hat and effective sample size (Vehtari et al., 2021, without the
rank normalization), and a gate over them.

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
    if x.shape[1] < 4:
        raise ValueError(f"diagnostics need at least 4 draws per chain, got {x.shape[1]}")
    z = x.reshape(x.shape[0], x.shape[1], -1)
    n = z.shape[1] // 2
    finite = np.isfinite(z).all(axis=(0, 1))
    z = np.where(finite, z, 0.0)
    constant = finite & (np.ptp(z, axis=(0, 1)) == 0.0)
    return _Split(np.concatenate([z[:, :n], z[:, n:2 * n]], axis=0), finite, constant)


def split_r_hat(x: np.ndarray) -> np.ndarray:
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


def effective_sample_size(x: np.ndarray) -> np.ndarray:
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
        r = np.atleast_1d(split_r_hat(x)).ravel()
        e = np.atleast_1d(effective_sample_size(x)).ravel()
        i, j = int(np.argmax(r)), int(np.argmin(e))
        if float(r[i]) > r_max:
            r_max, r_name = float(r[i]), _name(label, x.shape[2:], i)
        if float(e[j]) < e_min:
            e_min, e_name = float(e[j]), _name(label, x.shape[2:], j)
    return Diagnostics(r_max, r_name, e_min, e_name, divergences)


@dataclass(frozen=True)
class Gate:
    """What a fit must pass to be stored."""

    r_hat_max: float = 1.05
    ess_min: float = 100.0
    max_divergences: int = 0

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
