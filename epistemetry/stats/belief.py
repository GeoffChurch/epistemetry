"""Beliefs the decision layer reads, and the Gaussian core.

A `Belief` is a belief over latent parameters, read through linear functionals and changed by actions of its own
kind. `epistemetry.design.decide` reads a belief only through the protocol: the functionals' moments and joint draws
now, whether an action measures anything new, the preposterior of an action (a `Revision`: a sampler of the belief
after it), and the belief as if an action's measurements were taken at their predictive means. Nothing in it is
Gaussian: a Gaussian belief's revision samples a Gaussian (`GaussianRevision`), and `epistemetry.stats.urn`'s
finite-population bootstrap samples a Polya urn. It lives here, under every part, so that `ratings` can implement
it for the pairwise model without importing `design`.

`LinearGaussian` is the reference implementation. A belief over n latent units (a run's final value, an item's
quality) read through m POTENTIAL measurements, every one declared up front: its row (the linear functional of the
units it reads), its value once taken, which measurement must precede it, and one joint noise covariance over all
of them. An action takes more measurements; it never withdraws one and never edits a declared noise. So information
only accumulates, the posterior after an action is exact Gaussian conditioning, and a refinement is a measurement
like any other: a later forecast of the same unit, its error nested in the earlier one's through the joint
covariance. Correlated errors are why this framing is needed: when one unit's error is revealed, the units whose
errors it shares learn too, and only a joint covariance says how much.

`revise` is the preposterior: with the measurements an action would add, the posterior covariance after is
deterministic, and the posterior mean of any functional moves by a Gaussian with covariance
cov_now - cov_after (the law of total covariance). Targets value an action by their expected risk after.

HOW A BELIEF IS HELD is its implementation's, and a scheduling statement names it:
`Representation` is its kind, whether it is exact, and its
settings (an approximation's landmarks or draws). `LinearGaussian` is the dense one, and records as itself
(`epistemetry.stats.records`: its arrays as data), so a statement holding it crosses a process boundary and is revived
by type.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol, TypeVar

import numpy as np

from epistemetry._shape import Float
from epistemetry._values import ByValue
from epistemetry.stats.records import Recordable

#: Relative eigenvalue tolerance of the positive-semidefiniteness checks. Validation only: it never changes a
#: result, so it is not a parameter.
_PSD_TOL = 1e-9

#: An action, in a belief's own terms (`LinearGaussian`: a boolean mask of the measurements to take).
A = TypeVar("A", contravariant=True)


def psd_root(cov: np.ndarray) -> np.ndarray:
    """L with L L^T = cov: a symmetrized eigendecomposition V sqrt(w), negative eigenvalues clipped, since a shift
    covariance cov_now - cov_after is PSD in exact arithmetic but often low-rank. Its columns go in the order of the
    eigenvalues, so every action's largest shift reads the same random numbers (common random numbers across actions,
    which `kg_star`'s comparisons rest on; the symmetric root V sqrt(w) V^T gives each unit's its own, and is not used
    for that reason). Each eigenvector's sign is fixed, its largest entry positive: the eigensolver's signs vary with
    the BLAS's thread count, and with them every Monte Carlo value of a grid executor between 1 and 4 threads. Only a
    repeated eigenvalue's basis is left to the solver."""
    w, V = np.linalg.eigh((cov + cov.T) / 2)
    sign = np.sign(V[np.argmax(np.abs(V), axis=0), np.arange(V.shape[1])])
    return np.asarray(V * np.where(sign == 0.0, 1.0, sign) * np.sqrt(np.clip(w, 0.0, None)))


def gaussian_draw(center: Float[np.ndarray, "p"], cov: Float[np.ndarray, "p p"], rng: np.random.Generator, *,
                  draws: int) -> Float[np.ndarray, "d p"]:
    """Joint draws of N(center, cov)."""
    return np.asarray(center + rng.standard_normal((draws, len(center))) @ psd_root(cov).T)


class Revision(Protocol):
    """The preposterior of an action on p functionals: a sampler of the belief after it."""

    def draws(self, rng: np.random.Generator, *, outer: int, inner: int) -> Float[np.ndarray, "o d p"]:
        """`outer` draws of what the action would find, each with `inner` draws of the functionals given it. Every
        outer draw's inner draws come from one set of random numbers (common random numbers: drawn afresh per outer
        draw, `BestArm`'s max of sample means valued a null action at +7 standard errors), and pooled over the outer
        draws they are draws of the belief now, which is what `epistemetry.design.decide.value` reads the risk now
        from."""
        ...


@dataclass(frozen=True, kw_only=True)
class GaussianRevision:
    """What an action does to functionals F of the units: their posterior mean now (`center`), their covariance now
    and after, and the covariance of the mean's move (cov_now - cov_after)."""

    center: Float[np.ndarray, "p"]
    cov_now: Float[np.ndarray, "p p"]
    cov_after: Float[np.ndarray, "p p"]
    shift_cov: Float[np.ndarray, "p p"]

    def draws(self, rng: np.random.Generator, *, outer: int, inner: int) -> Float[np.ndarray, "o d p"]:
        """The mean after moves by N(0, shift_cov), and the error left after is N(0, cov_after), whatever the move."""
        p = len(self.center)
        z_outer, z_inner = rng.standard_normal((outer, p)), rng.standard_normal((inner, p))
        centers = self.center + z_outer @ psd_root(self.shift_cov).T
        return np.asarray(centers[:, None, :] + (z_inner @ psd_root(self.cov_after).T)[None, :, :])


class Belief(Protocol[A]):
    """A belief over latent parameters, read through linear functionals (p rows over its n parameters)."""

    def moments(self, functionals: Float[np.ndarray, "p n"]) -> tuple[Float[np.ndarray, "p"],
                                                                    Float[np.ndarray, "p p"]]:
        """The functionals' posterior mean and covariance now."""
        ...

    def draw(self, functionals: Float[np.ndarray, "p n"], rng: np.random.Generator, *,
             draws: int) -> Float[np.ndarray, "d p"]:
        """Joint draws of the functionals under the belief now: what a decision made now reads."""
        ...

    def adds(self, action: A) -> bool:
        """Whether `action` measures anything not measured yet."""
        ...

    def revise(self, action: A, functionals: Float[np.ndarray, "p n"]) -> Revision:
        """The preposterior of taking `action`; refuses an action the belief cannot take."""
        ...

    def believe(self, action: A) -> Belief[A]:
        """The belief as if `action`'s measurements were taken at their predictive means (the kriging believer,
        Ginsbourger, Le Riche, Carraro 2010): the mean unchanged, the covariance shrunk as if they had been taken."""
        ...


@dataclass(frozen=True, kw_only=True)
class Representation(Recordable, namespace="epistemetry"):
    """How a belief is held: its `kind` (`"dense"`, `"factored"`), whether it is `exact` (an approximation is a
    modeling choice that can change the picks, and earns its place by measurement), and its `settings` (an
    approximation's landmarks or draws; an exact one has none)."""

    kind: str
    exact: bool
    settings: Mapping[str, float]


def _psd(name: str, m: np.ndarray) -> None:
    if m.ndim != 2 or m.shape[0] != m.shape[1]:
        raise ValueError(f"{name} must be square, got shape {m.shape}")
    if not np.allclose(m, m.T, rtol=0.0, atol=_PSD_TOL * max(1.0, float(np.abs(m).max(initial=0.0)))):
        raise ValueError(f"{name} must be symmetric")
    w = np.linalg.eigvalsh((m + m.T) / 2) if len(m) else np.zeros(0)
    if len(w) and w.min() < -_PSD_TOL * max(1.0, float(np.abs(w).max())):
        raise ValueError(f"{name} must be positive semidefinite (smallest eigenvalue {w.min():.3g})")


@dataclass(frozen=True, kw_only=True)
class GaussianState:
    """The posterior over the units."""

    mean: Float[np.ndarray, "n"]
    cov: Float[np.ndarray, "n n"]


@dataclass(frozen=True, eq=False, kw_only=True)
class LinearGaussian(ByValue, Recordable, namespace="epistemetry"):
    """Units with a Gaussian prior, read through potential measurements `rows @ units + noise`. A `Belief` whose
    actions are boolean masks of the measurements to take. Dense: one joint noise covariance over every potential
    measurement (m x m), so correlated errors (a later forecast nested in an earlier one) are exact. Its record is its
    fields, compared by value."""

    prior_mean: Float[np.ndarray, "n"]
    prior_cov: Float[np.ndarray, "n n"]
    rows: Float[np.ndarray, "m n"]
    #: The measurements' values where present (finite); anything, NaN by convention, where absent.
    values: Float[np.ndarray, "m"]
    #: The joint noise covariance of every potential measurement, present or not.
    noise_cov: Float[np.ndarray, "m m"]
    #: Which measurements have been taken, (m,) bool.
    present: np.ndarray
    #: The measurement that must be present before each is taken, -1 for none, (m,) int: a run's later forecast
    #: needs its earlier one.
    predecessor: np.ndarray

    def __post_init__(self) -> None:
        n, m = len(self.prior_mean), len(self.values)
        if self.prior_cov.shape != (n, n) or self.rows.shape != (m, n) or self.noise_cov.shape != (m, m) \
                or self.present.shape != (m,) or self.predecessor.shape != (m,):
            raise ValueError(f"shapes disagree: prior {self.prior_mean.shape} / {self.prior_cov.shape}, rows "
                             f"{self.rows.shape}, values {self.values.shape}, noise {self.noise_cov.shape}, "
                             f"present {self.present.shape}, predecessor {self.predecessor.shape}")
        if self.present.dtype != np.bool_:
            raise ValueError(f"present must be a boolean mask, got {self.present.dtype}")
        if not np.issubdtype(self.predecessor.dtype, np.integer) or np.any(self.predecessor < -1) \
                or np.any(self.predecessor >= m) or np.any(self.predecessor == np.arange(m)):
            raise ValueError("predecessor must name another measurement, or -1 for none")
        _psd("prior_cov", self.prior_cov)
        _psd("noise_cov", self.noise_cov)
        if not np.all(np.isfinite(self.values[self.present])):
            raise ValueError("every present measurement needs a finite value")

    def representation(self) -> Representation:
        return Representation(kind="dense", exact=True, settings={})

    def _after(self, take: np.ndarray) -> np.ndarray:
        """The measurements present after taking `take`; refuses one taken before its predecessor."""
        if take.shape != self.present.shape or take.dtype != np.bool_:
            raise ValueError("an action must be a boolean mask over the same potential measurements")
        after = self.present | take
        for i in np.flatnonzero(after & ~self.present):
            j = int(self.predecessor[i])
            if j >= 0 and not after[j]:
                raise ValueError(f"measurement {int(i)} is taken before its predecessor {j}")
        return after

    def _posterior_cov(self, present: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """The posterior covariance with `present` measurements, and the gain K H^T S^-1 (None when nothing is)."""
        if not present.any():
            return self.prior_cov.copy(), None
        H = self.rows[present]
        S = H @ self.prior_cov @ H.T + self.noise_cov[np.ix_(present, present)]
        gain = np.linalg.solve(S, H @ self.prior_cov).T          # K H^T S^-1; S symmetric
        cov = self.prior_cov - gain @ H @ self.prior_cov
        return (cov + cov.T) / 2, gain

    def posterior(self) -> GaussianState:
        """Exact Gaussian conditioning on the present measurements."""
        cov, gain = self._posterior_cov(self.present)
        if gain is None:
            return GaussianState(mean=self.prior_mean.copy(), cov=cov)
        p = self.present
        return GaussianState(mean=self.prior_mean + gain @ (self.values[p] - self.rows[p] @ self.prior_mean), cov=cov)

    def moments(self, functionals: Float[np.ndarray, "p n"]) -> tuple[Float[np.ndarray, "p"],
                                                                    Float[np.ndarray, "p p"]]:
        now = self.posterior()
        cov = functionals @ now.cov @ functionals.T
        return functionals @ now.mean, (cov + cov.T) / 2

    def draw(self, functionals: Float[np.ndarray, "p n"], rng: np.random.Generator, *,
             draws: int) -> Float[np.ndarray, "d p"]:
        center, cov = self.moments(functionals)
        return gaussian_draw(center, cov, rng, draws=draws)

    def adds(self, action: np.ndarray) -> bool:
        if action.shape != self.present.shape or action.dtype != np.bool_:
            raise ValueError("an action must be a boolean mask over the same potential measurements")
        return bool(np.any(action & ~self.present))

    def revise(self, action: np.ndarray, functionals: Float[np.ndarray, "p n"]) -> GaussianRevision:
        """The preposterior of taking every measurement in `action` (those already present are no-ops)."""
        after = self._after(action)
        now = self.posterior()
        cov_after_units, _ = self._posterior_cov(after)
        F = functionals
        cov_now = F @ now.cov @ F.T
        cov_after = F @ cov_after_units @ F.T
        shift = cov_now - cov_after
        return GaussianRevision(center=F @ now.mean, cov_now=(cov_now + cov_now.T) / 2,
                                cov_after=(cov_after + cov_after.T) / 2, shift_cov=(shift + shift.T) / 2)

    def predictive(self, action: np.ndarray) -> tuple[Float[np.ndarray, "k"], Float[np.ndarray, "k k"]]:
        """The joint predictive of the measurements `action` adds, given those present: the conditional of the
        joint Gaussian of every measurement (y = rows @ units + noise), noise correlations with present measurements
        included. What a result is standardized against when it arrives (`epistemetry.design.escalate`). Refuses a
        measurement before its predecessor, as `revise` does."""
        after = self._after(action)
        new = after & ~self.present
        p = self.present
        Hn = self.rows[new]
        mean = Hn @ self.prior_mean
        cov = Hn @ self.prior_cov @ Hn.T + self.noise_cov[np.ix_(new, new)]
        if p.any():
            H = self.rows[p]
            S = H @ self.prior_cov @ H.T + self.noise_cov[np.ix_(p, p)]
            C = Hn @ self.prior_cov @ H.T + self.noise_cov[np.ix_(new, p)]
            mean = mean + C @ np.linalg.solve(S, self.values[p] - H @ self.prior_mean)
            cov = cov - C @ np.linalg.solve(S, C.T)
        return mean, (cov + cov.T) / 2

    def believe(self, action: np.ndarray) -> LinearGaussian:
        """The predictive mean of a measurement taken here includes its noise correlation with present measurements
        (a run's later forecast shares its earlier forecast's error), so it is not rows @ posterior mean."""
        after = self._after(action)
        new = after & ~self.present
        if not new.any():
            return self
        values = self.values.copy()
        p = self.present
        values[new] = self.rows[new] @ self.prior_mean
        if p.any():
            H = self.rows[p]
            S = H @ self.prior_cov @ H.T + self.noise_cov[np.ix_(p, p)]
            C = self.rows[new] @ self.prior_cov @ H.T + self.noise_cov[np.ix_(new, p)]
            values[new] += C @ np.linalg.solve(S, self.values[p] - H @ self.prior_mean)
        return LinearGaussian(prior_mean=self.prior_mean, prior_cov=self.prior_cov, rows=self.rows, values=values,
                              noise_cov=self.noise_cov, present=after, predecessor=self.predecessor)

    def absorbed(self, *, mean: Float[np.ndarray, "n"], cov: Float[np.ndarray, "n n"]) -> LinearGaussian:
        """This belief's measurements read against a posterior N(`mean`, `cov`) of its units that has already
        absorbed the present ones (a posterior at given hyperparameters, or a mixture over them, moment-matched).

        Given the present results e_0 = y_0 - R_0 x, every other measurement is y = R x + e with e | e_0 ~ N(G e_0,
        N_|0), G = N_.0 N_00^-1 and N_|0 = N_.. - G N_0.: y = (R - G R_0) x + G y_0 + eta, an affine map of the units,
        the same whatever the hyperparameters. So the belief's units are this one's and one constant (mean 1,
        variance 0) carrying G y_0, each other measurement's row R - G R_0 beside G y_0 and its noise N_|0; a present
        one reads nothing (a zero row, its noise apart from the rest), so it moves nothing, and stays present. A
        Gaussian prior conditioned on the results could not hold the mixture's posterior: where the results surprise
        the history, the mixture is wider in the measured directions than conditioning on them leaves any Gaussian."""
        mean, cov = np.asarray(mean, dtype=np.float64), np.asarray(cov, dtype=np.float64)
        n, m = len(self.prior_mean), len(self.values)
        if mean.shape != (n,) or cov.shape != (n, n):
            raise ValueError(f"the posterior must be over this belief's {n} units, got {mean.shape} and {cov.shape}")
        p0, other = np.flatnonzero(self.present), np.flatnonzero(~self.present)
        rows = np.zeros((m, n + 1))
        noise = np.zeros((m, m))
        if len(p0):
            n00 = self.noise_cov[np.ix_(p0, p0)]
            gain = np.linalg.solve(n00, self.noise_cov[np.ix_(p0, other)]).T
            rows[other, :n] = self.rows[other] - gain @ self.rows[p0]
            rows[other, n] = gain @ self.values[p0]
            given = self.noise_cov[np.ix_(other, other)] - gain @ self.noise_cov[np.ix_(p0, other)]
            noise[np.ix_(other, other)] = (given + given.T) / 2
            noise[np.ix_(p0, p0)] = n00
        else:
            rows[:, :n] = self.rows
            noise = self.noise_cov.copy()
        prior_cov = np.zeros((n + 1, n + 1))
        prior_cov[:n, :n] = (cov + cov.T) / 2
        return LinearGaussian(prior_mean=np.append(mean, 1.0), prior_cov=prior_cov, rows=rows, values=self.values,
                              noise_cov=noise, present=self.present, predecessor=self.predecessor)

    def with_measurement_var(self, action: np.ndarray, var: Float[np.ndarray, "k"]) -> LinearGaussian:
        """The belief with `var` added to the noise variance of each measurement `action` adds, in order: a reading
        whose own error is known only once it arrives (a value forecast from a partial learning curve, its realized
        forecast variance), read as such by `predictive` and `revise` alike. Everything else is unchanged."""
        new = np.flatnonzero(self._after(action) & ~self.present)
        var = np.asarray(var, dtype=float)
        if var.shape != new.shape:
            raise ValueError(f"one measurement variance per measurement the action adds: {len(new)}, got {var.shape}")
        if not np.all(np.isfinite(var)) or np.any(var < 0.0):
            raise ValueError("a measurement variance is finite and non-negative")
        noise = self.noise_cov.copy()
        noise[new, new] += var
        return LinearGaussian(prior_mean=self.prior_mean, prior_cov=self.prior_cov, rows=self.rows, values=self.values,
                              noise_cov=noise, present=self.present, predecessor=self.predecessor)


@dataclass(frozen=True, eq=False, kw_only=True)
class FactoredGaussian(ByValue, Recordable, namespace="epistemetry"):
    """A Gaussian belief held factored: p latents, believed N(`mean`, `cov`), and m candidate measurements, each
    `loadings[j] @ latents + e_j` with its own independent error e_j ~ N(0, `noise[j]`). A `Belief` whose actions are
    boolean masks of the candidates to take, and whose functionals are rows over the latents.

    Exact for a linear-Gaussian model whose measurement errors are independent, the same belief a `LinearGaussian` over
    the latents with `rows = loadings` and a diagonal noise covariance holds, in m x p + p^2 numbers rather than that
    one's m x m noise covariance (or the m x m predictive covariance of the candidates). Conditioning stays in the
    latent space: taking k candidates is a rank-k update of `cov` (`believe`, `revise`), and nothing m x m is formed.
    The latent belief is the posterior given the candidates already taken (`present`), whose values it has absorbed, so
    taking one again adds nothing. Errors shared between candidates (a later forecast nested in an earlier one) are
    latents of their own here; a model whose errors are correlated otherwise is the dense `LinearGaussian`'s.

    So are alternatives of one run (two ways to run one job, offered as two actions: `epistemetry.design.schedule`):
    each is its own candidate, loading on every latent the run's outcome loads on, the run's own residual included as
    a latent shared only by its alternatives, and its `noise` is only its own deviation from the others, tau^2. Never
    give each alternative the run's residual as independent noise: a second alternative would then look like a fresh
    run and be valued as one. tau = 0 is one candidate both actions take, not two with no noise, whose second would be
    conditioned on a predictive variance of zero."""

    mean: Float[np.ndarray, "p"]
    cov: Float[np.ndarray, "p p"]
    loadings: Float[np.ndarray, "m p"]
    noise: Float[np.ndarray, "m"]
    #: Which candidates have been taken, (m,) bool.
    present: np.ndarray

    def __post_init__(self) -> None:
        p, m = len(self.mean), len(self.noise)
        if self.cov.shape != (p, p) or self.loadings.shape != (m, p) or self.present.shape != (m,):
            raise ValueError(f"shapes disagree: mean {self.mean.shape}, cov {self.cov.shape}, loadings "
                             f"{self.loadings.shape}, noise {self.noise.shape}, present {self.present.shape}")
        if self.present.dtype != np.bool_:
            raise ValueError(f"present must be a boolean mask, got {self.present.dtype}")
        if not (np.all(np.isfinite(self.noise)) and np.all(self.noise >= 0.0)):
            raise ValueError("each candidate's noise variance must be finite and non-negative")
        if not (np.all(np.isfinite(self.mean)) and np.all(np.isfinite(self.loadings))):
            raise ValueError("the latent mean and the loadings must be finite")
        _psd("cov", self.cov)

    def representation(self) -> Representation:
        return Representation(kind="factored", exact=True, settings={})

    def _new(self, take: np.ndarray) -> np.ndarray:
        """The candidates `take` adds."""
        if take.shape != self.present.shape or take.dtype != np.bool_:
            raise ValueError("an action must be a boolean mask over the same candidates")
        return np.asarray(take & ~self.present)

    def _gain(self, new: np.ndarray) -> tuple[Float[np.ndarray, "p k"], Float[np.ndarray, "k k"]]:
        """cov H^T and S = H cov H^T + R for the candidates `new` (H their loadings, R their noise)."""
        H = self.loadings[new]
        CH = self.cov @ H.T
        return CH, H @ CH + np.diag(self.noise[new])

    def moments(self, functionals: Float[np.ndarray, "q p"]) -> tuple[Float[np.ndarray, "q"],
                                                                    Float[np.ndarray, "q q"]]:
        cov = functionals @ self.cov @ functionals.T
        return functionals @ self.mean, (cov + cov.T) / 2

    def draw(self, functionals: Float[np.ndarray, "q p"], rng: np.random.Generator, *,
             draws: int) -> Float[np.ndarray, "d q"]:
        center, cov = self.moments(functionals)
        return gaussian_draw(center, cov, rng, draws=draws)

    def adds(self, action: np.ndarray) -> bool:
        return bool(self._new(action).any())

    def revise(self, action: np.ndarray, functionals: Float[np.ndarray, "q p"]) -> GaussianRevision:
        """The mean of F moves by N(0, (F cov H^T) S^-1 (H cov F^T)): the rank-k shift, computed in the latent space."""
        new = self._new(action)
        F = functionals
        cov_now = F @ self.cov @ F.T
        cov_now = (cov_now + cov_now.T) / 2
        if not new.any():
            return GaussianRevision(center=F @ self.mean, cov_now=cov_now, cov_after=cov_now,
                                    shift_cov=np.zeros_like(cov_now))
        CH, S = self._gain(new)
        G = F @ CH
        shift = G @ np.linalg.solve(S, G.T)
        shift = (shift + shift.T) / 2
        return GaussianRevision(center=F @ self.mean, cov_now=cov_now, cov_after=cov_now - shift, shift_cov=shift)

    def believe(self, action: np.ndarray) -> FactoredGaussian:
        """The latent mean is unchanged (the candidates are taken at their predictive means) and the latent covariance
        moves by the rank-k update cov H^T S^-1 H cov; the loadings and the noise are shared, not copied."""
        new = self._new(action)
        if not new.any():
            return self
        CH, S = self._gain(new)
        cov = self.cov - CH @ np.linalg.solve(S, CH.T)
        return FactoredGaussian(mean=self.mean, cov=(cov + cov.T) / 2, loadings=self.loadings, noise=self.noise,
                                present=self.present | new)
