"""A finite population's arm means under the Bayesian bootstrap: an `epistemetry.stats.belief.Belief` with no
parametric form.

The population is `population` units, and `observed` holds the units seen so far, one row each and one column per
arm (a unit's outcome under every arm: a city block's gain under each variant). Every unseen unit is a draw of a
Polya urn that starts with one ball per seen unit and returns each drawn ball with a copy: the finite-population
Bayesian bootstrap (Lo, Annals of Statistics 1988), whose limit over an infinite population is Rubin's (1981)
Dirichlet weights. So:
- the arms' population means are known exactly once every unit is seen, and nearly so when few are left;
- a unit is a ball holding all its arms, so whatever moves the arms together across units (a hard unit is hard for
  every arm) carries into the population;
- nothing is assumed about an outcome's distribution: heavy tails and rare collapses enter as they were seen. The
  urn cannot invent an outcome unlike any seen, which is the price of assuming nothing; a floor of seen units before
  any decision is the caller's.

An action is a number of units to observe next. Which units does not matter to the belief, because unseen units are
exchangeable under it: the caller must choose them by an order that cannot correlate with their outcomes (a random
order), or the belief's exchangeability is false.

Every draw is exact through the urn rather than reweighting draws, whose effective share collapses as the horizon
grows (the predecessor of `epistemetry.design`'s value of calls, measured on GeoffChurch/REU_Slum_Optimization's
blocks 2026-10-09: an effective share of 0.006 at 16 blocks). The urn's counts are Dirichlet-multinomial, so a
draw of the unseen units' total costs one Dirichlet and one multinomial draw, however many units are left.
"""
from __future__ import annotations

import numbers
from dataclasses import dataclass

import numpy as np

from epistemetry._shape import Float


def _units(action: object) -> int:
    if isinstance(action, bool) or not isinstance(action, numbers.Integral):
        raise ValueError(f"an action is a number of units to observe, got {action!r}")
    return int(action)


@dataclass(frozen=True, eq=False, kw_only=True)
class FinitePopulation:
    """The arms' means over `population` units, given the `observed` units' outcomes (seen units by arms); a
    `Belief` whose actions are numbers of units to observe next and whose parameters are the arms' population means
    (a functional is a row over the arms). Not comparable with `==`: it holds an array."""

    population: int
    observed: Float[np.ndarray, "n k"]

    def __post_init__(self) -> None:
        x = self.observed
        if x.ndim != 2:
            raise ValueError(f"observed must be units by arms, got shape {x.shape}")
        if len(x) < 1:
            raise ValueError("the urn needs at least one observed unit")
        if len(x) > self.population:
            raise ValueError(f"{len(x)} units observed of a population of {self.population}")
        if not np.all(np.isfinite(x)):
            raise ValueError("every observed outcome must be finite")

    @property
    def left(self) -> int:
        """The units not yet observed."""
        return self.population - len(self.observed)

    def moments(self, functionals: Float[np.ndarray, "p k"]) -> tuple[Float[np.ndarray, "p"],
                                                                    Float[np.ndarray, "p p"]]:
        """Exact: the mean is the seen units' mean, and the m unseen units' total under the urn has covariance
        m (m + n) / (n + 1) S, S the seen units' covariance with divisor n (a Dirichlet-multinomial's)."""
        x, n, m = self.observed, len(self.observed), self.left
        dev = x - x.mean(0)
        cov = m * (m + n) / ((n + 1) * self.population ** 2) * (dev.T @ dev) / n
        F = functionals
        out = F @ cov @ F.T
        return np.asarray(F @ x.mean(0)), (out + out.T) / 2

    def draw(self, functionals: Float[np.ndarray, "p k"], rng: np.random.Generator, *,
             draws: int) -> Float[np.ndarray, "d p"]:
        x = self.observed
        counts = rng.multinomial(self.left, rng.dirichlet(np.ones(len(x)), size=draws))      # (d, n)
        return np.asarray(((x.sum(0) + counts @ x) / self.population) @ functionals.T)

    def adds(self, action: int) -> bool:
        """Whether `action` observes at least one unit and no more than are left."""
        h = _units(action)
        return 1 <= h <= self.left

    def revise(self, action: int, functionals: Float[np.ndarray, "p k"]) -> UrnRevision:
        h = _units(action)
        if not 1 <= h <= self.left:
            raise ValueError(f"an action observes between 1 and the {self.left} units left, got {h}")
        return UrnRevision(observed=self.observed, population=self.population, units=h, functionals=functionals)

    def believe(self, action: int) -> FinitePopulation:
        """The belief as if the next `action` units were seen at their predictive mean (the seen units' mean): the
        urn's analogue of the kriging believer, for filling a batch. The mean is unchanged and the spread shrinks,
        both as seeing them would on average; it is an approximation, where `LinearGaussian.believe` is exact."""
        h = _units(action)
        if not 1 <= h <= self.left:
            raise ValueError(f"an action observes between 1 and the {self.left} units left, got {h}")
        x = self.observed
        return FinitePopulation(population=self.population,
                                observed=np.vstack([x, np.broadcast_to(x.mean(0), (h, x.shape[1]))]))


@dataclass(frozen=True, eq=False, kw_only=True)
class UrnRevision:
    """The preposterior of observing the next `units` units: a `Revision`. An outer draw is what they turn out to be
    (the urn's next draws); its inner draws are the rest of the population given them. The inner draws are urn counts
    over BALLS (the seen units, then the new ones in the order drawn), drawn once and shared by every outer draw:
    only the balls' values differ between outer draws, so the inner randomness is common, and each outer draw's inner
    draws are still exactly the urn's continuation from it."""

    observed: Float[np.ndarray, "n k"]
    population: int
    units: int
    functionals: Float[np.ndarray, "p k"]

    def draws(self, rng: np.random.Generator, *, outer: int, inner: int) -> Float[np.ndarray, "o d p"]:
        x, h = self.observed, self.units
        n, k = x.shape
        balls = np.empty((outer, n + h, k))
        balls[:, :n] = x
        rows = np.arange(outer)
        for j in range(h):                              # each new unit copies a ball drawn from those so far
            balls[:, n + j] = balls[rows, rng.integers(0, n + j, size=outer)]
        rest = self.population - n - h
        counts = rng.multinomial(rest, rng.dirichlet(np.ones(n + h), size=inner))           # (d, n + h)
        totals = balls.sum(1)[:, None, :] + np.einsum("db,obk->odk", counts, balls)       # (o, d, k)
        return np.asarray((totals / self.population) @ self.functionals.T)
