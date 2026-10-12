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


@dataclass(frozen=True)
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


@dataclass(frozen=True)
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
