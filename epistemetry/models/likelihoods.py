"""The likelihood Strategies (the latent-model spec, §3): a link plus a sampling distribution, chosen per observation
kind.

Built so far, for the exact Gaussian path (§5, §10 step 2):
- the Gaussian sampling distribution's variance, a Strategy of its own. It is known per observation (a forecast's
  error), or a declared function of hyperparameters and per-observation covariates whose parameters are fitted with the
  spreads: consumer's seed noise, floor^2 + peak^2 * bump(level), with each observation's level and its arm's peak as
  covariates, is one (§4's candidate 1);
- a finite mixture of Gaussian components per observation (§3's mixture row), each component's mean the latent
  predictor (tied) or a location of its own, fitted by variational EM through the exact path (§11 question 7's EM
  over the components). Given each observation's responsibilities q(z), the evidence lower bound is the exact
  Gaussian likelihood at the tied components' effective variance, 1 / sum_j r_j / v_j over the tied ones, plus what the
  noise adds (`bound`); an E-step (`GaussianMixture.updated`) sets q(z) from the latent's posterior marginals. A
  location mixture (a seed converges, tied, or fails to a level of its own) and a scale mixture (two tied components
  of different variance) are both of this form (consumer's external methods, whose seeds converge or collapse, §4).

Every noise also gives the density of observations whose latent predictor has a stated Gaussian distribution
(`log_predictive`), exactly, and the CDF of their mean (`mean_cdf`): what a held-out check scores. The binomial,
Poisson-binomial Strategies are later steps' (§10).

For the non-Gaussian paths (step 3: mode plus Laplace, NUTS), a `Likelihood` gives each observation's log density
given its linear predictor eta, and its first three derivatives in eta: Newton reads the first two, the Laplace
evidence's exact gradient the third (the weights' dependence on the mode). Built: the Bernoulli contrast (a
Bradley-Terry verdict, logistic, y in {0, 1}). A link's own parameters (a learned ceiling) are step 4's: the Protocol
names them as hyperparameters, read from theta, with their own partials then.
"""
from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import NamedTuple, Protocol, runtime_checkable

import numpy as np
from scipy.special import expit

from epistemetry._shape import Float

#: Each tied component's responsibility is held at least this far from zero (and the rows renormalized), so the
#: effective variance stays finite when an observation sits far beyond every tied component (its share underflows):
#: the observation stays in the exact path, all but uninformative. A numerical guard: it moves no result by more than
#: its own size.
RESPONSIBILITY_FLOOR = 1e-12

#: The most component assignments `GaussianMixture.log_predictive` and `mean_cdf` enumerate.
MAX_ASSIGNMENTS = 1 << 20


@runtime_checkable
class NoiseVariance(Protocol):
    """The observations' noise as the exact Gaussian path reads it: a variance per observation, and what their log
    density adds to the Gaussian one at that variance (`bound`; 0 for Gaussian noise, a mixture's variational
    remainder otherwise)."""

    @property
    def hyperparameters(self) -> tuple[str, ...]:
        """The names `variance` reads from theta, fitted with the spreads."""
        ...

    @property
    def size(self) -> int:
        """The number of observations it gives a variance for."""
        ...

    def variance(self, theta: Mapping[str, float]) -> Float[np.ndarray, "m"]:
        """Each observation's noise variance (a mixture's effective one)."""
        ...

    def bound(self, theta: Mapping[str, float], *, y: Float[np.ndarray, "m"]) -> float:
        """The log density of `y` less the Gaussian one at `variance` (with the latent integrated out exactly): 0 for
        Gaussian noise, and for a mixture the evidence lower bound's remainder at its responsibilities."""
        ...

    def variance_gradient(self, theta: Mapping[str, float]) -> Mapping[str, Float[np.ndarray, "m"]]:
        """`variance`'s derivative per observation, in each of its hyperparameters."""
        ...

    def bound_gradient(self, theta: Mapping[str, float], *, y: Float[np.ndarray, "m"]) -> Mapping[str, float]:
        """`bound`'s derivative in each of its hyperparameters (a mixture's at its held responsibilities, as it is
        evaluated)."""
        ...

    def log_predictive(self, theta: Mapping[str, float], *, y: Float[np.ndarray, "m"], mean: Float[np.ndarray, "m"],
                       cov: Float[np.ndarray, "m m"]) -> float:
        """log p(y) when the observations' latent predictor is N(mean, cov), the noise integrated exactly."""
        ...

    def mean_cdf(self, theta: Mapping[str, float], *, y: Float[np.ndarray, "m"], mean: Float[np.ndarray, "m"],
                 cov: Float[np.ndarray, "m m"]) -> float:
        """The probability that the mean of a draw of the observations, their latent predictor N(mean, cov), is at
        most the mean of `y` (a held-out check's PIT)."""
        ...


def _checked(v: np.ndarray, *, size: int) -> np.ndarray:
    if v.shape != (size,):
        raise ValueError(f"the noise needs one variance per observation, {size}; got shape {v.shape}")
    if not np.all(np.isfinite(v) & (v > 0)):
        raise ValueError("every noise variance must be positive and finite")
    return v


def _gaussian_log_predictive(variance: np.ndarray, y: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> float:
    total = np.asarray(cov, dtype=np.float64) + np.diag(variance)
    chol = np.linalg.cholesky((total + total.T) / 2)
    z = np.linalg.solve(chol, np.asarray(y, dtype=np.float64) - mean)
    return float(-0.5 * (len(y) * math.log(2 * math.pi) + z @ z) - np.log(np.diag(chol)).sum())


def _gaussian_mean_cdf(variance: np.ndarray, y: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> float:
    from scipy.stats import norm

    k = len(y)
    sd = math.sqrt(float(np.sum(cov)) + float(variance.sum())) / k
    return float(norm.cdf(float(np.mean(y)), float(np.mean(mean)), sd))


def _checked_block(y: np.ndarray, mean: np.ndarray, cov: np.ndarray, *, size: int) -> tuple[np.ndarray, ...]:
    y, mean, cov = (np.asarray(a, dtype=np.float64) for a in (y, mean, cov))
    if y.shape != (size,) or mean.shape != (size,) or cov.shape != (size, size):
        raise ValueError(f"y, mean and cov must cover the noise's {size} observations: got {y.shape}, {mean.shape}, "
                         f"{cov.shape}")
    return y, mean, cov


@dataclass(frozen=True, eq=False, kw_only=True)
class KnownVariance:
    """A variance per observation, known: no hyperparameters. Not comparable with `==`: it holds an array."""

    values: Float[np.ndarray, "m"]

    def __post_init__(self) -> None:
        v = np.asarray(self.values, dtype=np.float64)
        if v.ndim != 1:
            raise ValueError(f"a known variance is one value per observation, got shape {v.shape}")
        object.__setattr__(self, "values", _checked(v, size=len(v)))

    @property
    def hyperparameters(self) -> tuple[str, ...]:
        return ()

    @property
    def size(self) -> int:
        return len(self.values)

    def variance(self, theta: Mapping[str, float]) -> Float[np.ndarray, "m"]:
        return self.values

    def bound(self, theta: Mapping[str, float], *, y: Float[np.ndarray, "m"]) -> float:
        return 0.0

    def variance_gradient(self, theta: Mapping[str, float]) -> Mapping[str, Float[np.ndarray, "m"]]:
        return {}

    def bound_gradient(self, theta: Mapping[str, float], *, y: Float[np.ndarray, "m"]) -> Mapping[str, float]:
        return {}

    def log_predictive(self, theta: Mapping[str, float], *, y: Float[np.ndarray, "m"], mean: Float[np.ndarray, "m"],
                       cov: Float[np.ndarray, "m m"]) -> float:
        return _gaussian_log_predictive(self.values, *_checked_block(y, mean, cov, size=self.size))

    def mean_cdf(self, theta: Mapping[str, float], *, y: Float[np.ndarray, "m"], mean: Float[np.ndarray, "m"],
                 cov: Float[np.ndarray, "m m"]) -> float:
        return _gaussian_mean_cdf(self.values, *_checked_block(y, mean, cov, size=self.size))


def _covariate_arrays(covariates: Mapping[str, np.ndarray], *, what: str) -> dict[str, np.ndarray]:
    if not covariates:
        raise ValueError(f"{what} needs at least one covariate, which fixes how many observations it covers")
    arrays = {k: np.asarray(v, dtype=np.float64) for k, v in covariates.items()}
    shapes = {k: a.shape for k, a in arrays.items()}
    if any(len(s) != 1 for s in shapes.values()) or len({s[0] for s in shapes.values()}) != 1:
        raise ValueError(f"{what}'s covariates must be arrays of one length, got {shapes}")
    return arrays


def _own(hyperparameters: tuple[str, ...], theta: Mapping[str, float]) -> dict[str, float]:
    return {h: float(theta[h]) for h in hyperparameters}


def _names(given: Mapping[str, object], hyperparameters: tuple[str, ...], *, what: str) -> None:
    if set(given) != set(hyperparameters):
        raise ValueError(f"{what} names exactly its hyperparameters {hyperparameters}, got {sorted(given)}")


@dataclass(frozen=True, eq=False, kw_only=True)
class VarianceFunction:
    """A declared function of `hyperparameters` and per-observation `covariates` (each one array, one value per
    observation). `function` receives only its own hyperparameters, so the variance cannot read a spread by accident.
    `jacobian` is its derivative, declared with it: each hyperparameter's, per observation, from the same arguments
    (the REML fit's exact gradient reads it; `models.lgm.ExactGaussian.restricted_gradient`).
    Not comparable with `==`: it holds arrays and callables."""

    hyperparameters: tuple[str, ...]
    covariates: Mapping[str, Float[np.ndarray, "m"]]
    function: Callable[[Mapping[str, float], Mapping[str, np.ndarray]], np.ndarray]
    jacobian: Callable[[Mapping[str, float], Mapping[str, np.ndarray]], Mapping[str, np.ndarray]]

    def __post_init__(self) -> None:
        if len(set(self.hyperparameters)) != len(self.hyperparameters):
            raise ValueError(f"a variance function names a hyperparameter twice: {self.hyperparameters}")
        object.__setattr__(self, "covariates", _covariate_arrays(self.covariates, what="a variance function"))

    @property
    def size(self) -> int:
        return len(next(iter(self.covariates.values())))

    def variance(self, theta: Mapping[str, float]) -> Float[np.ndarray, "m"]:
        own = _own(self.hyperparameters, theta)
        return _checked(np.asarray(self.function(own, self.covariates), dtype=np.float64), size=self.size)

    def bound(self, theta: Mapping[str, float], *, y: Float[np.ndarray, "m"]) -> float:
        return 0.0

    def variance_gradient(self, theta: Mapping[str, float]) -> Mapping[str, Float[np.ndarray, "m"]]:
        given = self.jacobian(_own(self.hyperparameters, theta), self.covariates)
        _names(given, self.hyperparameters, what="a variance function's jacobian")
        out = {h: np.asarray(given[h], dtype=np.float64) for h in self.hyperparameters}
        bad = {h: d.shape for h, d in out.items() if d.shape != (self.size,) or not np.all(np.isfinite(d))}
        if bad:
            raise ValueError(f"a variance function's jacobian is one finite derivative per observation, {self.size}, "
                             f"for each hyperparameter; got shapes {bad}")
        return out

    def bound_gradient(self, theta: Mapping[str, float], *, y: Float[np.ndarray, "m"]) -> Mapping[str, float]:
        return {h: 0.0 for h in self.hyperparameters}

    def log_predictive(self, theta: Mapping[str, float], *, y: Float[np.ndarray, "m"], mean: Float[np.ndarray, "m"],
                       cov: Float[np.ndarray, "m m"]) -> float:
        return _gaussian_log_predictive(self.variance(theta), *_checked_block(y, mean, cov, size=self.size))

    def mean_cdf(self, theta: Mapping[str, float], *, y: Float[np.ndarray, "m"], mean: Float[np.ndarray, "m"],
                 cov: Float[np.ndarray, "m m"]) -> float:
        return _gaussian_mean_cdf(self.variance(theta), *_checked_block(y, mean, cov, size=self.size))


@dataclass(frozen=True, eq=False, kw_only=True)
class Components:
    """Each observation's mixture components (rows observations, columns components): each one's log probability
    (-inf where an observation has no such component; each row's probabilities sum to 1), each one's own location (read
    only for a component not tied to the latent predictor; NaN for a tied one) and each one's variance. Not comparable
    with `==`: it holds arrays."""

    log_weight: Float[np.ndarray, "m k"]
    location: Float[np.ndarray, "m k"]
    variance: Float[np.ndarray, "m k"]


@dataclass(frozen=True, eq=False, kw_only=True)
class GaussianMixture:
    """Each observation's sampling distribution a mixture of Gaussian components: component j's mean is the latent
    predictor where `tied[j]`, its own location otherwise, and its probability, location and variance are a declared
    function of `hyperparameters` and per-observation `covariates` (`Components`; `function` receives only its own
    hyperparameters). `responsibilities` is the variational distribution over each observation's component, q(z):
    given it, the exact path reads the effective variance 1 / sum_{tied j} r_j / v_j and adds `bound`, and the sum is
    the evidence lower bound at the Gaussian q(eta) that variance gives (variational EM; an E-step is `updated`).
    `jacobian` is `function`'s derivative, declared with it: for each hyperparameter, the derivative of every
    component's log probability, location and variance, from the same arguments (read only where the observation
    holds responsibility on the component, and a location's only for an untied one).
    Not comparable with `==`: it holds arrays and callables."""

    hyperparameters: tuple[str, ...]
    tied: tuple[bool, ...]
    covariates: Mapping[str, Float[np.ndarray, "m"]]
    function: Callable[[Mapping[str, float], Mapping[str, np.ndarray]], Components]
    jacobian: Callable[[Mapping[str, float], Mapping[str, np.ndarray]], Mapping[str, Components]]
    responsibilities: Float[np.ndarray, "m k"]

    def __post_init__(self) -> None:
        if len(set(self.hyperparameters)) != len(self.hyperparameters):
            raise ValueError(f"a mixture names a hyperparameter twice: {self.hyperparameters}")
        if not any(self.tied):
            raise ValueError("a mixture needs a component tied to the latent predictor, or it says nothing of it")
        object.__setattr__(self, "covariates", _covariate_arrays(self.covariates, what="a mixture"))
        r = np.asarray(self.responsibilities, dtype=np.float64)
        if r.shape != (self.size, len(self.tied)):
            raise ValueError(f"the responsibilities need one row per observation and one column per component, "
                             f"{(self.size, len(self.tied))}; got {r.shape}")
        if not (np.all(np.isfinite(r)) and np.all(r >= 0) and np.allclose(r.sum(axis=1), 1.0, atol=1e-9)):
            raise ValueError("each observation's responsibilities are non-negative and its row sums to 1")
        if not np.all(r[:, list(self.tied)].sum(axis=1) > 0):
            raise ValueError("every observation needs responsibility on a tied component, or its variance is infinite")
        object.__setattr__(self, "responsibilities", r)

    @property
    def size(self) -> int:
        return len(next(iter(self.covariates.values())))

    def components(self, theta: Mapping[str, float]) -> Components:
        """The components at `theta`, checked: each row a distribution, every present component's variance positive
        and finite, every present untied one's location finite."""
        c = self.function(_own(self.hyperparameters, theta), self.covariates)
        shape = (self.size, len(self.tied))
        lw, loc, var = (np.asarray(a, dtype=np.float64) for a in (c.log_weight, c.location, c.variance))
        if lw.shape != shape or loc.shape != shape or var.shape != shape:
            raise ValueError(f"the components need shape {shape}; got {lw.shape}, {loc.shape}, {var.shape}")
        present = np.isfinite(lw)
        if np.any(np.isnan(lw)) or np.any(lw == np.inf):
            raise ValueError("a component's log probability is finite, or -inf where the observation lacks it")
        with np.errstate(under="ignore"):
            total = np.where(present, np.exp(np.where(present, lw, 0.0)), 0.0).sum(axis=1)
        if not np.allclose(total, 1.0, atol=1e-9):
            raise ValueError("each observation's component probabilities must sum to 1")
        if not np.all(np.isfinite(var[present]) & (var[present] > 0)):
            raise ValueError("every component's variance must be positive and finite")
        untied = present & ~np.array(self.tied)[None, :]
        if not np.all(np.isfinite(loc[untied])):
            raise ValueError("every untied component needs a finite location")
        if np.any(self.responsibilities[~present] > 0):
            raise ValueError("an observation has responsibility on a component it lacks")
        return Components(log_weight=lw, location=loc, variance=var)

    def _precision(self, c: Components) -> np.ndarray:
        tied = np.array(self.tied)
        return (self.responsibilities[:, tied] / c.variance[:, tied]).sum(axis=1)

    def variance(self, theta: Mapping[str, float]) -> Float[np.ndarray, "m"]:
        return _checked(1.0 / self._precision(self.components(theta)), size=self.size)

    def bound(self, theta: Mapping[str, float], *, y: Float[np.ndarray, "m"]) -> float:
        """sum_i [1/2 log(2 pi / P_i) - sum_{tied j} r_ij/2 log(2 pi v_ij) + sum_j r_ij (log w_ij - log r_ij)
        + sum_{untied j} r_ij log N(y_i; mu_ij, v_ij)], P_i the effective precision: the evidence lower bound less the
        Gaussian likelihood of y at the effective variances."""
        c = self.components(theta)
        y = np.asarray(y, dtype=np.float64)
        if y.shape != (self.size,):
            raise ValueError(f"y covers the noise's {self.size} observations, got shape {y.shape}")
        r = self.responsibilities
        tied = np.array(self.tied)
        on = r > 0
        total = 0.5 * np.log(2 * math.pi / self._precision(c)).sum()
        total -= 0.5 * (r[:, tied] * np.log(2 * math.pi * c.variance[:, tied])).sum()
        total += np.where(on, r * (np.where(on, c.log_weight, 0.0) - np.log(np.where(on, r, 1.0))), 0.0).sum()
        untied = on & ~tied[None, :]
        if np.any(untied):
            rows, cols = np.nonzero(untied)
            v = c.variance[rows, cols]
            total += float((r[rows, cols] * (-0.5 * np.log(2 * math.pi * v)
                                             - (y[rows] - c.location[rows, cols]) ** 2 / (2 * v))).sum())
        return float(total)

    def _derivatives(self, theta: Mapping[str, float]) -> dict[str, Components]:
        """The components' derivatives in each hyperparameter, checked for names and shape."""
        given = self.jacobian(_own(self.hyperparameters, theta), self.covariates)
        _names(given, self.hyperparameters, what="a mixture's jacobian")
        shape = (self.size, len(self.tied))
        out = {}
        for h in self.hyperparameters:
            lw, loc, var = (np.asarray(a, dtype=np.float64)
                            for a in (given[h].log_weight, given[h].location, given[h].variance))
            if lw.shape != shape or loc.shape != shape or var.shape != shape:
                raise ValueError(f"the jacobian's components need shape {shape} for {h!r}; got {lw.shape}, "
                                 f"{loc.shape}, {var.shape}")
            out[h] = Components(log_weight=lw, location=loc, variance=var)
        return out

    def variance_gradient(self, theta: Mapping[str, float]) -> Mapping[str, Float[np.ndarray, "m"]]:
        """d(1 / P) = sum_{tied j} r_j dv_j / v_j^2 / P^2, P the effective precision, the responsibilities held."""
        c = self.components(theta)
        held = (self.responsibilities > 0) & np.array(self.tied)[None, :]
        precision = self._precision(c)
        with np.errstate(invalid="ignore"):                 # an unread entry may be anything: it is masked out
            return {h: np.where(held, self.responsibilities * d.variance / c.variance ** 2, 0.0).sum(axis=1)
                    / precision ** 2 for h, d in self._derivatives(theta).items()}

    def bound_gradient(self, theta: Mapping[str, float], *, y: Float[np.ndarray, "m"]) -> Mapping[str, float]:
        """`bound`'s terms differentiated one by one, the responsibilities held: -dP / (2 P) per observation,
        -r dv / (2 v) per tied component, r dlog w per component, and per untied one
        r [-dv / (2 v) + (y - mu) dmu / v + (y - mu)^2 dv / (2 v^2)]."""
        c = self.components(theta)
        y = np.asarray(y, dtype=np.float64)
        if y.shape != (self.size,):
            raise ValueError(f"y covers the noise's {self.size} observations, got shape {y.shape}")
        r = self.responsibilities
        on = r > 0
        tied = on & np.array(self.tied)[None, :]
        untied = on & ~np.array(self.tied)[None, :]
        precision = self._precision(c)
        gap = y[:, None] - c.location
        out = {}
        with np.errstate(invalid="ignore"):                 # an unread entry may be anything: it is masked out
            for h, d in self._derivatives(theta).items():
                d_precision = -np.where(tied, r * d.variance / c.variance ** 2, 0.0).sum(axis=1)
                total = -0.5 * (d_precision / precision).sum()
                total -= 0.5 * np.where(tied, r * d.variance / c.variance, 0.0).sum()
                total += np.where(on, r * d.log_weight, 0.0).sum()
                total += np.where(untied, r * (-d.variance / (2 * c.variance) + gap * d.location / c.variance
                                               + gap ** 2 * d.variance / (2 * c.variance ** 2)), 0.0).sum()
                out[h] = float(total)
        return out

    def updated(self, theta: Mapping[str, float], *, y: Float[np.ndarray, "m"], mean: Float[np.ndarray, "m"],
                var: Float[np.ndarray, "m"]) -> GaussianMixture:
        """The E-step: this mixture with each observation's responsibilities set from its latent's posterior mean and
        variance, r_ij proportional to w_ij exp(E log N(y_i; eta_i or mu_ij, v_ij)), each tied one held at least
        `RESPONSIBILITY_FLOOR`."""
        c = self.components(theta)
        y, mean, var = (np.asarray(a, dtype=np.float64) for a in (y, mean, var))
        if y.shape != (self.size,) or mean.shape != (self.size,) or var.shape != (self.size,):
            raise ValueError(f"y, mean and var cover the noise's {self.size} observations")
        present = np.isfinite(c.log_weight)
        tied = np.array(self.tied)[None, :]
        square = np.where(tied, (y - mean)[:, None] ** 2 + var[:, None], (y[:, None] - c.location) ** 2)
        log_r = np.where(present, c.log_weight - 0.5 * np.log(2 * math.pi * c.variance) - square / (2 * c.variance),
                         -np.inf)
        log_r -= log_r.max(axis=1, keepdims=True)
        with np.errstate(under="ignore"):
            r = np.exp(log_r)
        r /= r.sum(axis=1, keepdims=True)
        r = np.where(present & tied, np.maximum(r, RESPONSIBILITY_FLOOR), r)
        return replace(self, responsibilities=r / r.sum(axis=1, keepdims=True))

    def _assignments(self, c: Components) -> list[tuple[int, ...]]:
        options = [np.flatnonzero(np.isfinite(c.log_weight[i])).tolist() for i in range(self.size)]
        count = math.prod(len(o) for o in options)
        if count > MAX_ASSIGNMENTS:
            raise ValueError(f"{count} component assignments to enumerate, more than {MAX_ASSIGNMENTS}")
        return list(itertools.product(*options))

    def log_predictive(self, theta: Mapping[str, float], *, y: Float[np.ndarray, "m"], mean: Float[np.ndarray, "m"],
                       cov: Float[np.ndarray, "m m"]) -> float:
        """Exact: the sum over each observation's component of the assignment's probability times its density, the
        tied observations jointly Gaussian about N(mean, cov), the untied ones each about its own location."""
        y, mean, cov = _checked_block(y, mean, cov, size=self.size)
        c = self.components(theta)
        rows = np.arange(self.size)
        terms = []
        for a in self._assignments(c):
            cols = np.array(a)
            tied = np.array([self.tied[j] for j in a])
            term = float(c.log_weight[rows, cols].sum())
            if tied.any():
                t = rows[tied]
                term += _gaussian_log_predictive(c.variance[t, cols[tied]], y[t], mean[t], cov[np.ix_(t, t)])
            u = rows[~tied]
            v = c.variance[u, cols[~tied]]
            term += float((-0.5 * np.log(2 * math.pi * v) - (y[u] - c.location[u, cols[~tied]]) ** 2 / (2 * v)).sum())
            terms.append(term)
        top = max(terms)
        return top + math.log(math.fsum(math.exp(t - top) for t in terms))

    def mean_cdf(self, theta: Mapping[str, float], *, y: Float[np.ndarray, "m"], mean: Float[np.ndarray, "m"],
                 cov: Float[np.ndarray, "m m"]) -> float:
        """Exact: under each assignment the draws' mean is Gaussian, so the CDF is the assignments' weighted normal
        CDFs."""
        from scipy.stats import norm

        y, mean, cov = _checked_block(y, mean, cov, size=self.size)
        c = self.components(theta)
        k = self.size
        rows = np.arange(k)
        out = 0.0
        for a in self._assignments(c):
            cols = np.array(a)
            tied = np.array([self.tied[j] for j in a])
            center = np.where(tied, mean, c.location[rows, cols])
            t = rows[tied]
            sd = math.sqrt(float(cov[np.ix_(t, t)].sum()) + float(c.variance[rows, cols].sum())) / k
            out += math.exp(float(c.log_weight[rows, cols].sum())) * float(norm.cdf(float(y.mean()),
                                                                                  float(center.mean()), sd))
        return out


# -- likelihoods for the non-Gaussian paths (step 3) ------------------------------------------------------------------

class Derivatives(NamedTuple):
    """Each observation's log density's derivatives in its linear predictor."""

    first: Float[np.ndarray, "m"]
    second: Float[np.ndarray, "m"]
    third: Float[np.ndarray, "m"]


@runtime_checkable
class Likelihood(Protocol):
    """Each observation's sampling distribution given its linear predictor eta."""

    @property
    def size(self) -> int:
        """The number of observations."""
        ...

    @property
    def hyperparameters(self) -> tuple[str, ...]:
        """The link's own parameters, read from theta (none for a fixed link)."""
        ...

    def log_density(self, eta: Float[np.ndarray, "m"], *, theta: Mapping[str, float]) -> Float[np.ndarray, "m"]:
        """Each observation's log density at `eta`, normalized."""
        ...

    def derivatives(self, eta: Float[np.ndarray, "m"], *, theta: Mapping[str, float]) -> Derivatives:
        """The log density's first three derivatives in eta, per observation."""
        ...


@dataclass(frozen=True, eq=False, kw_only=True)
class BernoulliContrast:
    """A verdict y in {0, 1} with P(y = 1) = logistic(eta): a Bradley-Terry comparison, eta the first item's quality
    less the second's plus the instrument's terms (`declarations.Composed`). Not comparable with `==`: it holds an
    array."""

    y: Float[np.ndarray, "m"]

    def __post_init__(self) -> None:
        y = np.asarray(self.y, dtype=np.float64)
        if y.ndim != 1:
            raise ValueError(f"one verdict per observation, got shape {y.shape}")
        if not np.all((y == 0.0) | (y == 1.0)):
            raise ValueError("a Bernoulli verdict is 0 or 1")
        object.__setattr__(self, "y", y)

    @property
    def size(self) -> int:
        return len(self.y)

    @property
    def hyperparameters(self) -> tuple[str, ...]:
        return ()

    def _eta(self, eta: Float[np.ndarray, "m"]) -> np.ndarray:
        eta = np.asarray(eta, dtype=np.float64)
        if eta.shape != self.y.shape:
            raise ValueError(f"one linear predictor per verdict: {len(self.y)} verdicts, eta of shape {eta.shape}")
        return eta

    def log_density(self, eta: Float[np.ndarray, "m"], *, theta: Mapping[str, float]) -> Float[np.ndarray, "m"]:
        eta = self._eta(eta)
        return np.asarray(self.y * eta - np.logaddexp(0.0, eta))

    def derivatives(self, eta: Float[np.ndarray, "m"], *, theta: Mapping[str, float]) -> Derivatives:
        p = expit(self._eta(eta))
        w = p * (1.0 - p)
        return Derivatives(first=np.asarray(self.y - p), second=np.asarray(-w), third=np.asarray(-w * (1.0 - 2.0 * p)))
