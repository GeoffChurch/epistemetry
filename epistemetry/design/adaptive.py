"""Inference beside adaptive decisions (docs/superpowers/specs/2026-10-11-decision-layer-design.md §4).

When a scheduler stops units early on a forecast, naive estimates inherit the forecaster's bias and the scheduler's
selection. Two things keep a campaign's numbers honest:

- **A ledger of decisions** (`Decision`): every action with the menu's valuations, the stop rule's recorded
  reading, the probability the action was taken with (1 for a deterministic choice; the audit coin's probability
  for an audit), the RNG seed and the consumer's state digest. Records are JSON-native; storage is the consumer's.
- **Randomised audits**: a stopped unit is sent on to completion with a recorded probability. Then the
  active-inference estimator (Zrnic & Candes, ICML 2024; the AIPW form of prediction-powered inference) is unbiased
  for the campaign's mean whatever the forecaster: mean_i [Yhat_i + xi_i (Y_i - Yhat_i) / pi_i].
  `audit_probability` follows their optimal design (pi proportional to the residual sd), divided by the square root
  of the remaining cost when audits cost unequal amounts, floored. `audit_share_for_information` sizes a uniform
  audit share from the forecaster's quality: rho = residual sd / outcome sd.

Claims about arms stay with fixed confirmatory designs; at five seeds an anytime-valid paired test has power 0.22
where the fixed one has 0.71 (the spec's §4).
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from epistemetry._shape import Float
from epistemetry.design.decide import Valuation


def audit_share_for_information(rho: float, *, keep: float) -> float:
    """The smallest uniform audit probability keeping at least `keep` of the information a full audit would give:
    n_eff / n = 1 / (1 + (1/pi - 1) rho^2) >= keep  <=>  pi >= rho^2 / (rho^2 + 1/keep - 1)."""
    if not (math.isfinite(rho) and rho >= 0):
        raise ValueError(f"rho must be finite and non-negative, got {rho}")
    if not (0 < keep < 1):
        raise ValueError(f"keep must be in (0, 1), got {keep}")
    return rho ** 2 / (rho ** 2 + 1 / keep - 1)


def audit_probability(*, residual_sd: float, remaining_cost: float, scale: float, floor: float) -> float:
    """The audit coin's probability for one stopped unit: scale * residual_sd / sqrt(remaining_cost), clipped to
    [floor, 1]. `scale` sets the expected audit budget; `floor` keeps every unit auditable."""
    if not (math.isfinite(residual_sd) and residual_sd >= 0):
        raise ValueError(f"residual_sd must be finite and non-negative, got {residual_sd}")
    if not (math.isfinite(remaining_cost) and remaining_cost > 0):
        raise ValueError(f"remaining_cost must be positive and finite, got {remaining_cost}")
    if not (math.isfinite(scale) and scale > 0):
        raise ValueError(f"scale must be positive and finite, got {scale}")
    if not (0 < floor <= 1):
        raise ValueError(f"floor must be in (0, 1], got {floor}")
    return float(min(1.0, max(floor, scale * residual_sd / math.sqrt(remaining_cost))))


@dataclass(frozen=True, kw_only=True)
class Estimate:
    """The AIPW mean with a standard error for each estimand, so a caller reads the one it means rather than
    choosing a mode:
    - `se_campaign`: about the campaign's own units' mean, random only through the audit coins (design-based:
      sum xi (1 - pi) / pi^2 (Y - Yhat)^2 / n^2, the Horvitz-Thompson estimate of sum (1/pi - 1)(Y - Yhat)^2 / n^2);
    - `se_population`: about the mean of the population the units are drawn from (the CLT over units, which adds
      the units' own spread)."""

    mean: float
    se_campaign: float
    se_population: float


def active_inference_mean(*, predictions: Float[np.ndarray, "n"], audited: np.ndarray, truths: Float[np.ndarray, "n"],
                          propensities: Float[np.ndarray, "n"]) -> Estimate:
    """The AIPW mean of a campaign's units, and its CLT standard error. `truths` is read only where `audited`."""
    n = len(predictions)
    if audited.shape != (n,) or truths.shape != (n,) or propensities.shape != (n,):
        raise ValueError("predictions, audited, truths and propensities must have one entry per unit")
    if audited.dtype != np.bool_:
        raise ValueError(f"audited must be a boolean mask, got {audited.dtype}")
    if not np.all(np.isfinite(truths[audited])):
        raise ValueError("every audited unit needs its truth")
    if not np.all((propensities > 0) & (propensities <= 1)):
        raise ValueError("propensities must be in (0, 1]: a unit that could never be audited breaks the estimator")
    resid = np.where(audited, np.nan_to_num(truths) - predictions, 0.0)
    terms = predictions + audited * resid / propensities
    design_var = float(np.sum(audited * (1 - propensities) / propensities ** 2 * resid ** 2)) / n ** 2
    return Estimate(mean=float(terms.mean()), se_campaign=math.sqrt(design_var),
                    se_population=float(terms.std(ddof=1) / math.sqrt(n)))


@dataclass(frozen=True, kw_only=True)
class Decision:
    """One ledger record."""

    step: int
    action: str                       #: the chosen action's label; "" for a stop
    propensity: float                 #: the probability this action was taken with
    rng_seed: int
    state_digest: str                 #: the consumer's digest of the state the decision read
    valuations: tuple[Valuation, ...]
    reading: Mapping[str, float | None]

    def to_json(self) -> dict[str, Any]:
        return {"step": self.step, "action": self.action, "propensity": self.propensity, "rng_seed": self.rng_seed,
                "state_digest": self.state_digest,
                "valuations": [{"label": v.label, "value": v.value, "se": v.se, "cost": v.cost}
                               for v in self.valuations],
                "reading": dict(self.reading)}

    @staticmethod
    def from_json(d: Mapping[str, Any]) -> Decision:
        return Decision(step=int(d["step"]), action=str(d["action"]), propensity=float(d["propensity"]),
                        rng_seed=int(d["rng_seed"]), state_digest=str(d["state_digest"]),
                        valuations=tuple(Valuation(label=str(v["label"]), value=float(v["value"]),
                                                   se=float(v["se"]), cost=float(v["cost"]))
                                         for v in d["valuations"]),
                        reading={str(k): (None if v is None else float(v)) for k, v in d["reading"].items()})


# --- anytime-valid confidence sequences --------------------------------------------------------------------------------
# For campaign-wide quantities a scheduler watches as data arrive (the spec's §4). A sequence's bounds hold at every
# time at once, so it may be read after every decision without the inflation repeated looks give a fixed interval.
# Claims about arms stay with fixed confirmatory designs (the module docstring).

def _check_alpha(alpha: float) -> None:
    if not (0 < alpha < 1):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")


def _series(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    if a.ndim != 1 or a.size == 0 or not np.all(np.isfinite(a)):
        raise ValueError("observations must be a non-empty finite 1-D array")
    return a


def normal_mixture_cs(x: Float[np.ndarray, "t"], *, sigma: float, rho: float,
                      alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Running (lower, upper) bounds on the mean of `x`, holding at every time at once with probability at least
    1 - alpha when each observation's deviation from the mean is sigma-sub-Gaussian (Robbins' normal mixture;
    Howard, Ramdas, McAuliffe and Sekhon, Ann. Statist. 2021). Mixing exp(lambda S_t - lambda^2 V_t / 2) over
    lambda ~ N(0, 1/rho), with S_t the sum of deviations and V_t = t sigma^2, gives a nonnegative supermartingale,
    and by Ville's inequality it crosses 1/alpha only where |S_t| >= sqrt((V_t + rho) log((V_t + rho) / (rho alpha^2))).
    The bounds are the running mean less and plus that over t, intersected over time. `rho` sets where they are
    narrowest (`normal_mixture_rho`)."""
    _check_alpha(alpha)
    if not (math.isfinite(sigma) and sigma > 0):
        raise ValueError(f"sigma must be finite and positive, got {sigma}")
    if not (math.isfinite(rho) and rho > 0):
        raise ValueError(f"rho must be finite and positive, got {rho}")
    a = _series(x)
    t = np.arange(1, a.size + 1, dtype=float)
    v = t * sigma ** 2
    radius = np.sqrt((v + rho) * np.log((v + rho) / (rho * alpha ** 2))) / t
    mean = np.cumsum(a) / t
    return np.maximum.accumulate(mean - radius), np.minimum.accumulate(mean + radius)


def normal_mixture_rho(*, t_star: float, sigma: float, alpha: float) -> float:
    """The mixture precision that makes `normal_mixture_cs` narrowest after `t_star` observations: the minimiser of
    (V + rho) log((V + rho) / (rho alpha^2)) at V = t_star sigma^2, unimodal in log rho, by golden-section search."""
    _check_alpha(alpha)
    if not (math.isfinite(t_star) and t_star > 0):
        raise ValueError(f"t_star must be finite and positive, got {t_star}")
    if not (math.isfinite(sigma) and sigma > 0):
        raise ValueError(f"sigma must be finite and positive, got {sigma}")
    v = t_star * sigma ** 2

    def boundary(log_rho: float) -> float:
        rho = math.exp(log_rho)
        return (v + rho) * math.log((v + rho) / (rho * alpha ** 2))

    lo, hi = math.log(v) - 30.0, math.log(v) + 30.0
    ratio = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(200):
        a, b = hi - ratio * (hi - lo), lo + ratio * (hi - lo)
        if boundary(a) <= boundary(b):
            hi = b
        else:
            lo = a
    return math.exp((lo + hi) / 2.0)


def betting_cs(x: Float[np.ndarray, "t"], *, alpha: float, grid: int,
               truncation: float) -> tuple[np.ndarray, np.ndarray]:
    """Running (lower, upper) bounds on the mean of observations in [0, 1], holding at every time at once with
    probability at least 1 - alpha whatever their distribution: the hedged capital process with predictable plug-in
    bets of Waudby-Smith and Ramdas (JRSS-B 2024). For a candidate mean m, a bettor stakes lambda_i (x_i - m) on each
    side, lambda_i = sqrt(2 log(2/alpha) / (s^2_{i-1} i log(1 + i))) from the observations before i (prior mean 1/2,
    variance 1/4), capped at `truncation`/m and `truncation`/(1 - m); m leaves the sequence once the two sides'
    averaged wealth reaches 1/alpha (Ville's inequality). Candidates are a `grid` of points on [0, 1], once left
    never readmitted; each bound is widened by one grid step, so a mean between grid points is never excluded by
    the grid's resolution alone."""
    _check_alpha(alpha)
    if not (0 < truncation < 1):
        raise ValueError(f"truncation must be in (0, 1), got {truncation}")
    if grid < 2:
        raise ValueError(f"grid must have at least 2 points, got {grid}")
    a = _series(x)
    if a.min() < 0.0 or a.max() > 1.0:
        raise ValueError("betting_cs bounds means of observations in [0, 1]")
    n = a.size
    i = np.arange(1, n + 1, dtype=float)
    mu_hat = (0.5 + np.cumsum(a)) / (i + 1.0)                                  # after observation i
    prev_mu = np.concatenate([[0.5], mu_hat[:-1]])
    var_hat = (0.25 + np.cumsum((a - prev_mu) ** 2)) / (i + 1.0)
    prev_var = np.concatenate([[0.25], var_hat[:-1]])
    lam = np.sqrt(2.0 * math.log(2.0 / alpha) / (prev_var * i * np.log1p(i)))   # predictable: before observation i
    m = np.linspace(0.0, 1.0, grid)
    with np.errstate(divide="ignore"):
        cap_up, cap_down = truncation / m, truncation / (1.0 - m)
    lam_up = np.minimum(lam[:, None], cap_up[None, :])
    lam_down = np.minimum(lam[:, None], cap_down[None, :])
    dev = a[:, None] - m[None, :]
    log_up = np.cumsum(np.log1p(lam_up * dev), axis=0)
    log_down = np.cumsum(np.log1p(-lam_down * dev), axis=0)
    log_wealth = np.logaddexp(log_up, log_down) - math.log(2.0)
    alive = np.logical_and.accumulate(log_wealth < math.log(1.0 / alpha), axis=0)
    step = 1.0 / (grid - 1)
    lower, upper = np.empty(n), np.empty(n)
    for t in range(n):
        idx = np.flatnonzero(alive[t])
        if idx.size == 0:
            lower[t:], upper[t:] = np.nan, np.nan
            break
        lower[t] = max(0.0, m[idx[0]] - step)
        upper[t] = min(1.0, m[idx[-1]] + step)
    return np.maximum.accumulate(lower), np.minimum.accumulate(upper)
