"""The posterior by NUTS (the latent-model spec, §5, §10 step 3; step 3's plan, D5): the latent field and the spreads
together, sampled by `epistemetry.stats.nuts`.

**Non-centred.** The position is [the treatments' coordinates | z], z the latent field at unit scale: a factor
level's effect is its spread times its z, a fixed effect its prior sd times its z, so every z is N(0, 1) a priori and
eta = J(1) M (scale * z), M the centring map (`models.laplace.Centring`, the identity but on an orthogonal factor's
columns). The log density is the likelihood's, -z^T z / 2, and the treatments' log prior with its
Jacobians (`models.spread_priors`), up to a constant; its gradient in the treatments' coordinates is the treatments'
own with the likelihood's gradient in each log spread pulled back, so a new factor costs a bincount. Built over `models.laplace.LatentModel`, so for the designs that reads.

`Sampling` is how the chains run, every field stated where the caller is configured.
"""
from __future__ import annotations

import multiprocessing as mp
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from epistemetry._shape import Float
from epistemetry.models.laplace import LatentModel
from epistemetry.stats.nuts import ChainResult, run_chain

#: How far each chain's start is jittered about the treatments' start and the prior's mean, in the coordinates and in
#: z: dispersed starts, so the chains' agreement says they mixed.
START_JITTER = 0.1


@dataclass(frozen=True, kw_only=True)
class Sampling:
    """How the posterior is sampled: chains, warmup and draws per chain, and NUTS's target acceptance and maximum tree
    depth. Every field changes a fit, so every one is stated where the caller is configured (consumer's stored ratings:
    4 chains of 1000 warmup and 1000 draws, at 0.9 and depth 10)."""

    chains: int
    warmup: int
    draws: int
    target_accept: float
    max_depth: int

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


class Target:
    """The log posterior NUTS samples, over a latent model: the treatments' coordinates, then z."""

    def __init__(self, model: LatentModel) -> None:
        self.model = model
        self.n_coords = len(model.treatments.coordinates)
        self.dim = self.n_coords + model.n
        self._unit = model.unit
        self._unit_t = model.unit.T.tocsr()
        self._on = model.spread_of >= 0
        self._cols = model.spread_of[self._on]
        self._fixed_sd = 1.0 / np.sqrt(model.precision[~self._on])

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

    def logp_grad(self, phi: Float[np.ndarray, "d"]) -> tuple[float, Float[np.ndarray, "d"]]:
        """The log posterior up to a constant, and its gradient."""
        t = self.model.treatments
        x, z = phi[:self.n_coords], phi[self.n_coords:]
        sc = self.scale(t.log_spreads(x))
        eta = self._unit @ (sc * z)
        lik = self.model.likelihood
        gth = self._unit_t @ lik.derivatives(eta, theta={}).first
        g = np.empty(self.dim)
        g[self.n_coords:] = sc * gth - z
        g_log = np.bincount(self._cols, weights=(gth * z * sc)[self._on], minlength=len(self.model.spreads))
        lp_t, g[:self.n_coords] = t.log_prior(x, g_log)
        lp = float(np.sum(lik.log_density(eta, theta={}))) - 0.5 * float(z @ z) + lp_t
        return lp, g


class Draws:
    """The chains' positions, and what is read straight off them: each draw's spreads and centred effects."""

    def __init__(self, target: Target, positions: Float[np.ndarray, "c d p"], results: Sequence[ChainResult]) -> None:
        self.target = target
        self.positions = positions
        self.results = tuple(results)

    @property
    def chains(self) -> int:
        return int(self.positions.shape[0])

    @property
    def flat(self) -> Float[np.ndarray, "D p"]:
        return self.positions.reshape(-1, self.positions.shape[-1])

    def coordinates(self) -> Float[np.ndarray, "D c"]:
        return self.flat[:, :self.target.n_coords]

    def spreads(self) -> Float[np.ndarray, "D s"]:
        """Each draw's spreads, in the model's order (`LatentModel.spreads`)."""
        return np.exp(self.target.model.treatments.log_spreads(self.coordinates()))

    def effects(self) -> Float[np.ndarray, "D n"]:
        """Each draw's centred effects: a factor level's spread times its z, a fixed effect its sd times its z, each
        orthogonal factor's then centred (`models.laplace.Centring`)."""
        logs = self.target.model.treatments.log_spreads(self.coordinates())
        return self.target.model.centring.apply(self.target.scale(logs) * self.flat[:, self.target.n_coords:])

    @property
    def divergences(self) -> int:
        return sum(r.divergences for r in self.results)


def _run_one(job: tuple[Target, np.ndarray, np.random.SeedSequence, Sampling]) -> ChainResult:
    target, start, seed, s = job
    return run_chain(target.logp_grad, start, warmup=s.warmup, draws=s.draws, seed=seed,
                     target_accept=s.target_accept, max_depth=s.max_depth, freeze=None)


def sample(model: LatentModel, *, sampling: Sampling, seed: np.random.SeedSequence, parallel: bool) -> Draws:
    """The posterior's draws: `sampling.chains` chains, each started from its own jittered start and seeded from its
    own child of `seed`, run in forked processes when `parallel` and there is more than one (a result is the same
    whichever process runs a chain)."""
    target = Target(model)
    jobs = [(target, target.start(np.random.default_rng(c.spawn(1)[0])), c, sampling)
            for c in seed.spawn(sampling.chains)]
    if parallel and sampling.chains > 1:
        with mp.get_context("fork").Pool(sampling.chains) as pool:
            results = pool.map(_run_one, jobs)
    else:
        results = [_run_one(j) for j in jobs]
    return Draws(target, np.stack([r.draws for r in results]), results)
