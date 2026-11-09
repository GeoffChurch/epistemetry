"""The posterior by NUTS (the latent-model spec, §5, §10 step 3; step 3's plan, D5): the latent field and the spreads
together, sampled by `epistemetry.stats.nuts`.

**Partially centred.** The position is [the treatments' coordinates | phi]. Each latent column j holds its effect at a
power of its scale s_j (a factor level's spread, a fixed effect's prior sd), between the non-centred and the centred
parametrizations (Papaspiliopoulos, Roberts and Sköld, 2007; Gorinova, Moore and Hoffman, 2020):

    u_j = s_j^(1 - w_j) phi_j,    phi_j ~ N(0, s_j^(2 w_j)),

and eta = J(1) M u, M the centring map (`models.laplace.Centring`, the identity but on an orthogonal factor's
columns). At w_j = 0 phi_j is the unit-scale z_j of the non-centred form; at w_j = 1 it is the effect itself. The log
density is the likelihood's, the prior on phi with its Jacobian, -sum_j (z_j^2 / 2 + w_j log s_j) with z_j =
phi_j / s_j^w_j, and the treatments' log prior with its Jacobians (`models.spread_priors`), up to a constant: for any
weights the posterior over the effects and the spreads is the same, and only the coordinates NUTS moves in change. Its
gradient in the treatments' coordinates is the treatments' own with the likelihood's and the prior's gradient in each
log spread pulled back, so a new factor costs a bincount. A fixed effect's scale is a constant, so its weight would
only rescale its coordinate, which the mass matrix already does: fixed columns stay at w = 0.

**Which weights** is a Strategy, `Parametrization`, stated in `Sampling` (docs/superpowers/specs/2026-11-09-partial-
centring.md, #19): `NonCentered` puts every w at 0, the sampler as it was; `PartiallyCentered` takes its weights from a
`WeightRule`. For a Gaussian effect the parametrization that decorrelates it from its spread is w = d s^2 / (1 + d s^2),
d the likelihood's curvature on the column given every other (the diagonal of J^T W J): the fraction of the effect's
precision the data supply. `FromMode` reads d and s at the fit at the mode (`models.laplace.fit`), `FromWarmup` averages
them over warmup's middle windows and freezes them there (`stats.nuts.Freeze`), and `Marginal`, the control, is one less
the Laplace posterior variance over the prior's. `Target` and `Draws` read a weight vector and never ask which rule
made it.

`Sampling` is how the chains run, every field stated where the caller is configured.
"""
from __future__ import annotations

import multiprocessing as mp
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import NamedTuple, Protocol

import numpy as np
import scipy.sparse as sp

from epistemetry._shape import Float
from epistemetry.models.laplace import Fitting, LaplaceFit, LatentModel
from epistemetry.models.laplace import fit as laplace_fit
from epistemetry.stats.nuts import ChainResult, Freeze, Frozen, run_chain
from epistemetry.stats.records import Recordable

#: How far each chain's start is jittered about the treatments' start and the prior's mean, in the coordinates and in
#: phi: dispersed starts, so the chains' agreement says they mixed.
START_JITTER = 0.1


# -- the weights ------------------------------------------------------------------------------------------------------

class ChainWeights(Protocol):
    """One chain's weights: those it starts in, the warmup hook that may change them (None when they are settled
    before the chain), and those every kept draw used, read after the chain has run."""

    @property
    def initial(self) -> Float[np.ndarray, "n"]: ...

    @property
    def freeze(self) -> Freeze | None: ...

    def final(self) -> Float[np.ndarray, "n"]: ...


class Weights(Protocol):
    """A parametrization's weights over one model: the seconds spent settling them before the chains (the fit at the
    mode's), and each chain's own."""

    @property
    def seconds(self) -> float: ...

    def chain(self) -> ChainWeights: ...


class Parametrization(Protocol):
    """The coordinates NUTS moves in (module docstring): a weight per latent column, settled from the model."""

    def settle(self, model: LatentModel) -> Weights: ...


class WeightRule(Protocol):
    """How `PartiallyCentered` chooses its weights."""

    def settle(self, model: LatentModel) -> Weights: ...


@dataclass(frozen=True, eq=False, kw_only=True)
class Settled:
    """Weights settled before the chains, the same for every chain and never changed. Not comparable with `==`: it
    holds an array."""

    weights: Float[np.ndarray, "n"]
    seconds: float

    @property
    def initial(self) -> Float[np.ndarray, "n"]:
        return self.weights

    @property
    def freeze(self) -> None:
        return None

    def final(self) -> Float[np.ndarray, "n"]:
        return self.weights

    def chain(self) -> Settled:
        return self


def _factor_columns(model: LatentModel) -> np.ndarray:
    return model.spread_of >= 0


def information_weights(model: LatentModel, *, curvature: Float[np.ndarray, "n"],
                        scale: Float[np.ndarray, "n"]) -> Float[np.ndarray, "n"]:
    """w = d s^2 / (1 + d s^2) on each factor column, `curvature` its d (the likelihood's curvature in the effect,
    given every other) and `scale` its s; 0 on the fixed columns."""
    ds2 = curvature * scale ** 2
    return np.where(_factor_columns(model), ds2 / (1.0 + ds2), 0.0)


def conditional_curvature(model: LatentModel, eta: Float[np.ndarray, "m"]) -> Float[np.ndarray, "n"]:
    """The likelihood's curvature in each latent column's effect at `eta`, the others held: diag(J^T W J), J the
    design at unit spreads (`LatentModel.unit`) and W = -l''(eta)."""
    w = -model.likelihood.derivatives(eta, theta={}).second
    return np.asarray(sp.csr_matrix(model.unit.multiply(model.unit)).T @ w)


def _mode(model: LatentModel, fitting: Fitting) -> tuple[LaplaceFit, float]:
    """The fit at the mode from the treatments' start and the latent field at zero, as `ratings.pairwise.fit` runs it,
    and the seconds it took."""
    t0 = time.perf_counter()
    lf = laplace_fit(model, newton=fitting.newton, optimiser=fitting.optimiser, elimination=fitting.elimination,
                     start=model.zeros())
    return lf, time.perf_counter() - t0


@dataclass(frozen=True, kw_only=True)
class NonCentered(Recordable, namespace="epistemetry"):
    """Every w at 0: each effect its scale times a unit z, the right geometry where the data say little about it."""

    def settle(self, model: LatentModel) -> Settled:
        return Settled(weights=np.zeros(model.n), seconds=0.0)


@dataclass(frozen=True, kw_only=True)
class FromMode(Recordable, namespace="epistemetry"):
    """The conditional information's weights (module docstring) read at the fit at the mode, found with `fitting`
    before the chains: deterministic, at the cost of one fit; the mode may sit away from where the chains go."""

    fitting: Fitting

    def settle(self, model: LatentModel) -> Settled:
        lf, seconds = _mode(model, self.fitting)
        w = information_weights(model, curvature=conditional_curvature(model, lf.mode.eta),
                                scale=model.scale(lf.sigma))
        return Settled(weights=w, seconds=seconds)


@dataclass(frozen=True, kw_only=True)
class Marginal(Recordable, namespace="epistemetry"):
    """The control (spec §2): one less the Laplace posterior variance of each factor column's effect over its prior
    variance, at the fit at the mode found with `fitting`. A marginal weight leaves an effect the data pin only given
    its neighbours non-centred."""

    fitting: Fitting

    def settle(self, model: LatentModel) -> Settled:
        lf, seconds = _mode(model, self.fitting)
        share = model.precision * lf.mode.curvature.inverse_diagonal       # posterior over prior variance, in x
        w = np.where(_factor_columns(model), np.clip(1.0 - share, 0.0, 1.0), 0.0)
        return Settled(weights=w, seconds=seconds)


class _Learning:
    """One chain's weights learned in its warmup (`FromWarmup`): non-centred until the end of the last slow window,
    then the conditional information's weights at d and s averaged over the middle windows' draws, frozen. It is the
    chain's `stats.nuts.Freeze`, and holds the weights it froze to."""

    def __init__(self, model: LatentModel, window: int) -> None:
        self.model, self.window = model, window
        self.initial = np.zeros(model.n)
        self._final: np.ndarray | None = None

    @property
    def freeze(self) -> _Learning:
        return self

    def final(self) -> Float[np.ndarray, "n"]:
        if self._final is None:
            raise ValueError("the chain has not reached the end of its slow windows, so its weights are not frozen")
        return self._final

    def __call__(self, draws: np.ndarray, at: np.ndarray) -> Frozen:
        if self._final is not None:
            raise ValueError("a chain's weights are frozen once")
        old = Target(self.model, self.initial)
        coords = draws[:, :old.n_coords]
        effects = old.unscaled(draws)
        scale = old.scale(self.model.treatments.log_spreads(coords))
        curvature = np.mean([conditional_curvature(self.model, np.asarray(self.model.unit @ u)) for u in effects],
                            axis=0)
        self._final = information_weights(self.model, curvature=curvature, scale=scale.mean(axis=0))
        new = Target(self.model, self._final)
        return Frozen(logp_grad=new.logp_grad, at=new.position(at[:old.n_coords], old.unscaled(at[None])[0]),
                      draws=np.stack([new.position(c, u) for c, u in zip(coords, effects, strict=True)]))


@dataclass(frozen=True, eq=False, kw_only=True)
class Learned:
    """Weights each chain learns in its own warmup (`_Learning`), with the final window `stats.nuts.Freeze` adapts
    the mass matrix in after them. Nothing is settled before the chains. Not comparable with `==`: it holds a model."""

    model: LatentModel
    window: int

    @property
    def seconds(self) -> float:
        return 0.0

    def chain(self) -> _Learning:
        return _Learning(self.model, self.window)


@dataclass(frozen=True, kw_only=True)
class FromWarmup(Recordable, namespace="epistemetry"):
    """The conditional information's weights (module docstring), d and s averaged over the draws of warmup's slow
    ("middle") windows, run non-centred, and frozen at their end; then a final slow window of `final_window`
    iterations adapts the mass matrix to the new coordinates, and the terminal buffer the step size
    (`stats.nuts.Freeze`). So each chain's warmup is `Sampling.warmup + final_window` iterations, and each chain learns
    its own weights: the chains sample one posterior in different coordinates, and every diagnostic reads the effects
    and the spreads, not phi."""

    final_window: int

    def __post_init__(self) -> None:
        if self.final_window < 1:
            raise ValueError(f"the final window needs at least one iteration, got {self.final_window}")

    def settle(self, model: LatentModel) -> Learned:
        return Learned(model=model, window=self.final_window)


@dataclass(frozen=True, kw_only=True)
class PartiallyCentered(Recordable, namespace="epistemetry"):
    """Each factor column at its own weight between non-centred and centred, chosen by `weights`."""

    weights: WeightRule

    def settle(self, model: LatentModel) -> Weights:
        return self.weights.settle(model)


@dataclass(frozen=True, kw_only=True)
class Sampling(Recordable, namespace="epistemetry"):
    """How the posterior is sampled: chains, warmup and draws per chain, NUTS's target acceptance and maximum tree
    depth, and the coordinates it moves in. Every field changes a fit, so every one is stated where the caller is
    configured (consumer's stored ratings: 4 chains of 1000 warmup and 1000 draws, at 0.9 and depth 10, non-centred).
    Its record is in a fit's digest (`ratings.posterior.input_digest`)."""

    chains: int
    warmup: int
    draws: int
    target_accept: float
    max_depth: int
    parametrization: Parametrization

    def __post_init__(self) -> None:
        if self.chains < 1:
            raise ValueError(f"chains must be at least 1, got {self.chains}")
        if self.warmup < 20:
            raise ValueError(f"warmup must be at least 20, got {self.warmup}")
        if self.draws < 4:
            raise ValueError(f"draws must be at least 4 (diagnostics split each chain), "
                             f"got {self.draws}")

    def longer(self) -> Sampling:
        """The same, with twice the warmup and twice the draws: the retry of a fit that did not
        mix."""
        return replace(self, warmup=2 * self.warmup, draws=2 * self.draws)


# -- the density ------------------------------------------------------------------------------------------------------

class Target:
    """The log posterior NUTS samples, over a latent model at given weights: the treatments' coordinates, then phi."""

    def __init__(self, model: LatentModel, weights: Float[np.ndarray, "n"]) -> None:
        self.model = model
        self.n_coords = len(model.treatments.coordinates)
        self.dim = self.n_coords + model.n
        self._unit = model.unit
        self._unit_t = model.unit.T.tocsr()
        self._on = model.spread_of >= 0
        self._cols = model.spread_of[self._on]
        self._fixed_sd = 1.0 / np.sqrt(model.precision[~self._on])
        weights = np.asarray(weights, dtype=np.float64)
        if weights.shape != (model.n,):
            raise ValueError(f"one weight per latent column ({model.n}), got shape {weights.shape}")
        if not bool(np.all((weights >= 0.0) & (weights <= 1.0))):
            raise ValueError("every weight lies in [0, 1]")
        if np.any(weights[~self._on] != 0.0):
            raise ValueError("a fixed column's weight is 0: its scale is a constant")
        self.weights = weights
        self._w_on = weights[self._on]

    def scale(self, log_spreads: Float[np.ndarray, "*b s"]) -> Float[np.ndarray, "*b n"]:
        """Each column's scale at these spreads: its spread for a factor level, its prior sd for a fixed effect."""
        log_spreads = np.asarray(log_spreads, dtype=np.float64)
        sc = np.empty((*log_spreads.shape[:-1], self.model.n))
        sc[..., self._on] = np.exp(log_spreads)[..., self._cols]
        sc[..., ~self._on] = self._fixed_sd
        return sc

    def start(self, rng: np.random.Generator) -> Float[np.ndarray, "d"]:
        t = self.model.treatments
        return np.concatenate([t.start() + START_JITTER * rng.standard_normal(self.n_coords),
                               START_JITTER * rng.standard_normal(self.model.n)])

    def unscaled(self, positions: Float[np.ndarray, "D d"]) -> Float[np.ndarray, "D n"]:
        """Each position's effects before the centring map, u = s^(1 - w) phi."""
        sc = self.scale(self.model.treatments.log_spreads(positions[:, :self.n_coords]))
        return np.asarray(sc ** (1.0 - self.weights) * positions[:, self.n_coords:])

    def position(self, coordinates: Float[np.ndarray, "c"], unscaled: Float[np.ndarray, "n"]) -> Float[np.ndarray, "d"]:
        """The position holding effects `unscaled` (before the centring map) at the treatments' `coordinates`."""
        sc = self.scale(self.model.treatments.log_spreads(coordinates))
        return np.concatenate([coordinates, unscaled / sc ** (1.0 - self.weights)])

    def logp_grad(self, position: Float[np.ndarray, "d"]) -> tuple[float, Float[np.ndarray, "d"]]:
        """The log posterior up to a constant, and its gradient. Written so that at w = 0 every operation is the
        non-centred form's, bit for bit: s^1 is s and s^0 is 1 exactly."""
        t = self.model.treatments
        x, phi = position[:self.n_coords], position[self.n_coords:]
        log_spreads = t.log_spreads(x)
        sc = self.scale(log_spreads)
        w = self.weights
        lead, back = sc ** (1.0 - w), sc ** w
        z = phi / back
        eta = self._unit @ (lead * phi)
        lik = self.model.likelihood
        gth = self._unit_t @ lik.derivatives(eta, theta={}).first
        g = np.empty(self.dim)
        g[self.n_coords:] = lead * gth - z / back
        per_column = (1.0 - w) * gth * z * sc + w * z * z - w
        g_log = np.bincount(self._cols, weights=per_column[self._on], minlength=len(self.model.spreads))
        lp_t, g[:self.n_coords] = t.log_prior(x, g_log)
        lp = (float(np.sum(lik.log_density(eta, theta={}))) - 0.5 * float(z @ z)
              - float(self._w_on @ log_spreads[self._cols]) + lp_t)
        return lp, g


class Seconds(NamedTuple):
    """Where a sample's time went: settling the weights before the chains (the fit at the mode's), and the chains."""

    weights: float
    chains: float


class Draws:
    """The chains' positions and the weights each chain's kept draws used, and what is read straight off them: each
    draw's spreads and centred effects."""

    def __init__(self, model: LatentModel, *, weights: Float[np.ndarray, "c n"], positions: Float[np.ndarray, "c d p"],
                 results: Sequence[ChainResult], seconds: Seconds) -> None:
        if weights.shape != (positions.shape[0], model.n):
            raise ValueError(f"one weight vector per chain, got {weights.shape} for {positions.shape[0]} chains")
        self.model = model
        self.weights = weights
        self.positions = positions
        self.results = tuple(results)
        self.seconds = seconds
        self.n_coords = len(model.treatments.coordinates)

    @property
    def chains(self) -> int:
        return int(self.positions.shape[0])

    @property
    def flat(self) -> Float[np.ndarray, "D p"]:
        return self.positions.reshape(-1, self.positions.shape[-1])

    def coordinates(self) -> Float[np.ndarray, "D c"]:
        return self.flat[:, :self.n_coords]

    def spreads(self) -> Float[np.ndarray, "D s"]:
        """Each draw's spreads, in the model's order (`LatentModel.spreads`)."""
        return np.exp(self.model.treatments.log_spreads(self.coordinates()))

    def effects(self) -> Float[np.ndarray, "D n"]:
        """Each draw's centred effects: a column's scale to the power one less its chain's weight times phi, each
        orthogonal factor's then centred (`models.laplace.Centring`)."""
        unscaled = np.concatenate([Target(self.model, w).unscaled(p)
                                   for w, p in zip(self.weights, self.positions, strict=True)])
        return self.model.centring.apply(unscaled)

    @property
    def divergences(self) -> int:
        return sum(r.divergences for r in self.results)


class _Job(NamedTuple):
    model: LatentModel
    weights: ChainWeights
    seed: np.random.SeedSequence
    sampling: Sampling


def _run_one(job: _Job) -> tuple[ChainResult, np.ndarray]:
    target = Target(job.model, job.weights.initial)
    s = job.sampling
    start = target.start(np.random.default_rng(job.seed.spawn(1)[0]))
    result = run_chain(target.logp_grad, start, warmup=s.warmup, draws=s.draws, seed=job.seed,
                       target_accept=s.target_accept, max_depth=s.max_depth, freeze=job.weights.freeze)
    return result, job.weights.final()


def sample(model: LatentModel, *, sampling: Sampling, seed: np.random.SeedSequence, parallel: bool) -> Draws:
    """The posterior's draws: `sampling.chains` chains, each started from its own jittered start and seeded from its
    own child of `seed`, run in forked processes when `parallel` and there is more than one (a result is the same
    whichever process runs a chain). The parametrization's weights are settled first (`Seconds.weights`)."""
    weights = sampling.parametrization.settle(model)
    jobs = [_Job(model=model, weights=weights.chain(), seed=c, sampling=sampling) for c in seed.spawn(sampling.chains)]
    t0 = time.perf_counter()
    if parallel and sampling.chains > 1:
        with mp.get_context("fork").Pool(sampling.chains) as pool:
            ran = pool.map(_run_one, jobs)
    else:
        ran = [_run_one(j) for j in jobs]
    seconds = Seconds(weights=weights.seconds, chains=time.perf_counter() - t0)
    return Draws(model, weights=np.stack([w for _, w in ran]), positions=np.stack([r.draws for r, _ in ran]),
                 results=[r for r, _ in ran], seconds=seconds)
