"""Shrinkage: penalized-complexity priors on spreads, and Dirichlet/beta pooling toward a parent.

Three consumers need the same few lines (docs/superpowers/specs/2026-09-25-pairwise-priors-checks-
design.md §2): a consumer's grader profiles, the random-effect spreads of
`epistemetry.ratings.pairwise` (and through it a consumer's joint rating model), and this
package's own reliability weight, which the README lists as unvalidated -- a plug-in estimated
without shrinkage.

WHY A PC PRIOR AND NOT EMPIRICAL BAYES for a spread or a pooling strength. consumer found the
pair-level likelihood nearly flat at about one judgment per pair, so a marginal-likelihood
estimate sat wherever the optimiser started. The penalized-complexity prior (Simpson et al.,
2017) shrinks toward the simpler model -- the term absent, a spread of zero -- unless the data
demand otherwise, and it is set by one statement a reader can check: P(spread > u) = alpha.

`shrink` is the Dirichlet posterior mean of a row of counts toward a parent distribution, and
`shrink_chain` applies it down a parent chain (a consumer's prior -> population -> base -> self is one
call). `beta_shrink` is the two-outcome case for a scalar rate.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from epistemetry._shape import Float, Real


def pc_rate(u: float, alpha: float) -> float:
    """The rate of the exponential penalized-complexity prior on a spread with
    P(spread > u) = alpha: `ln(1/alpha) / u`, since an exponential's tail is exp(-rate * u)."""
    if not u > 0.0:
        raise ValueError(f"u must be positive, got {u}")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    return math.log(1.0 / alpha) / u


#: The shared default: P(spread > 1) = 0.05 on the logit scale.
PC_RATE = pc_rate(1.0, 0.05)


def shrink(counts: Real[np.ndarray, "*rows K"], parent: Float[np.ndarray, "*#rows K"],
           strength: float | Float[np.ndarray, "*#rows"]) -> Float[np.ndarray, "*rows K"]:
    """The Dirichlet posterior mean of each row of `counts` toward `parent`:
    `(counts + strength * parent) / (counts.sum() + strength)`, vectorised over leading axes.

    `parent` is a distribution over the last axis, broadcast against the rows (one parent for
    every row, or one per row); `strength` is the parent's weight in pseudo-counts, a scalar or
    one per row. A zero strength returns the raw proportions; a row of zero counts returns the
    parent. A row with neither -- no counts and zero strength -- has no estimate and raises.
    """
    c = np.asarray(counts, dtype=float)
    p = np.asarray(parent, dtype=float)
    k = np.asarray(strength, dtype=float)[..., None]
    if np.any(c < 0):
        raise ValueError("counts must be non-negative")
    if np.any(k < 0):
        raise ValueError("strength must be non-negative")
    if np.any(p < 0) or not np.allclose(p.sum(axis=-1), 1.0):
        raise ValueError("parent must be a distribution over the last axis")
    total = c.sum(axis=-1, keepdims=True) + k
    if np.any(total == 0):
        raise ValueError("a row with no counts and zero strength has no estimate")
    return (c + k * p) / total


def shrink_chain(counts_by_level: Sequence[Real[np.ndarray, "*rows K"]],
                 top: Float[np.ndarray, "*#rows K"],
                 strengths: Sequence[float]) -> list[Float[np.ndarray, "*rows K"]]:
    """Shrinkage down a parent chain, top-down. `counts_by_level` runs from the level just below
    `top` to the most specific; each level's estimate is `shrink(its counts, the estimate of the
    level above, its strength)`, the first level's parent being `top`. Returns one estimate per
    level, in the same order, so the last is the most specific.

    a consumer's grader profile is one call: `shrink_chain([population, base, self], prior, strengths)`.
    """
    if len(counts_by_level) != len(strengths):
        raise ValueError(f"{len(counts_by_level)} levels of counts against {len(strengths)} strengths")
    out: list[np.ndarray] = []
    parent = np.asarray(top, dtype=float)
    for counts, strength in zip(counts_by_level, strengths):
        parent = shrink(counts, parent, strength)
        out.append(parent)
    return out


def beta_shrink(successes: int | float, trials: int | float, mean: float,
                strength: float) -> float:
    """The beta posterior mean of a rate toward a prior `mean` carrying `strength` pseudo-trials:
    `(successes + strength * mean) / (trials + strength)`. The two-outcome case of `shrink`, for
    a copying rate or an agreement rate."""
    if not 0.0 <= successes <= trials:
        raise ValueError(f"need 0 <= successes <= trials, got {successes} of {trials}")
    if not 0.0 <= mean <= 1.0:
        raise ValueError(f"mean must lie in [0, 1], got {mean}")
    if strength < 0.0:
        raise ValueError(f"strength must be non-negative, got {strength}")
    if trials + strength == 0.0:
        raise ValueError("no trials and zero strength: there is no estimate")
    return (successes + strength * mean) / (trials + strength)
