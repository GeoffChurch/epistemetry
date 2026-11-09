"""panel_fit's posterior density in JAX, for `models.jax_nuts`: the log density on NUTS's flat vector, its gradient by
JAX's autodiff, and the cells' quantities that the posterior's readouts take from each draw.

The model is `panel_fit`'s (its `sample`'s docstring and `_Layout`): the contamination marginalized cell by cell,
every spread on the log scale with its Jacobian, the difficulties and propensities non-centered, the offsets sheared
and the loadings rescaled.

**The shear.** The likelihood is unchanged when every item's latents move by m and every offset by -L m: only the
priors (delta ~ N(0, I), alpha ~ N(0, offset_sd^2)) pin that direction, so it is a long ridge in (alpha, delta) that
NUTS with a diagonal mass matrix crosses slowly (measured: the clean one-factor model's latents and offsets at
effective sample sizes of 38 to 72 from 800 draws, every spread above 90). The sampled offsets are
alpha~ = alpha + L mean(delta), a shear with unit Jacobian: the likelihood reads alpha~ and the centered latents, and
the ridge's direction enters only the priors.

**The rescaling.** Likewise L_fk delta_ik is unchanged when latent k's scores grow by s and its loadings shrink by s: a
curved ridge (a hyperbola in each loading and the scores' scale). The sampled loadings are L~ = L s(delta), s_k the
root mean square of latent k's centered scores, with log Jacobian -F sum_k log s_k: the likelihood reads L~ and the
scores' direction, and their scale enters only the priors.

**The priors on the vector's own coordinates** (the latents, covariate effects, log noise sds, the non-centered
difficulties and propensities, the intercept, the off-pattern loadings, and each spread's log) are arrays over it: a
diagonal normal, and the spreads' penalized-complexity priors. The offsets' and on-pattern loadings' priors are on
what the shear and rescaling derive, so they are written out.

A leapfrog step far into a tail can overflow a variance; the density there is -inf or NaN, which the sampler counts
as a divergence.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import log_ndtr

_LOG_2PI = math.log(2 * math.pi)


class PanelData(NamedTuple):
    """What the density reads, as arrays (traced, so panels of one shape share a compiled chain)."""

    y: np.ndarray                                #: (F, N) the scores, standardized
    observed: np.ndarray                         #: (F, N) bool
    censored: np.ndarray                         #: (F, N) bool, observed as an interval
    lower: np.ndarray                            #: (F, N) a censored cell's interval, 0 at an infinite end
    upper: np.ndarray
    lower_finite: np.ndarray                     #: (F, N) bool, a censored cell's finite ends
    upper_finite: np.ndarray
    log_marginal: np.ndarray                     #: (F, N) a cell's log density under contamination
    covariates: np.ndarray                       #: (N, P)
    pattern: np.ndarray                          #: (F, D) bool, which latents each instrument loads on
    mean: np.ndarray                             #: each coordinate's normal prior's mean
    precision: np.ndarray                        #: and its precision, 0 where it has none
    spreads: np.ndarray                          #: the log spreads' coordinates
    rates: np.ndarray                            #: their penalized-complexity priors' rates
    offset_sd: float
    loading_sd: float


class Cells(NamedTuple):
    """A draw's quantities that the readouts take."""

    z: jax.Array                                 #: (N, D) each item's latents, the covariates' effect on the first
    loadings: jax.Array                          #: (F, D) the loadings, unscaled
    share: jax.Array                             #: (F, N) each cell's clean share


@dataclass(frozen=True, kw_only=True)
class PanelTarget:
    """The density's static shape (what its compiled chain is specialized to): hashable, and the log density itself
    (`jax_nuts.LogDensity`)."""

    parts: tuple[tuple[str, int, int], ...]     #: each part of the flat vector, its start and stop (`panel_fit._Layout`)
    instruments: int
    items: int
    latents: int
    difficulty: bool
    contamination: bool
    censored: bool                               #: whether any cell is censored (else its terms are not traced)

    def _terms(self, x: jax.Array, data: PanelData) -> tuple[jax.Array, Cells]:
        """The log density but its priors on the coordinates, and the cells."""
        v = {name: x[start:stop] for name, start, stop in self.parts}
        f, n, d = self.instruments, self.items, self.latents
        delta = v["delta"].reshape(n, d)
        z = delta.at[:, 0].add(data.covariates @ v["beta"])
        mean_delta = delta.mean(axis=0)
        spread = jnp.sqrt(((delta - mean_delta) ** 2).mean(axis=0))
        lmat = jnp.where(data.pattern, v["loadings"].reshape(f, d) / spread[None, :], 0.0)
        alpha = v["alpha"] - lmat @ mean_delta
        eta = alpha[:, None] + lmat @ z.T
        log_v = jnp.broadcast_to(2 * v["log_sigma"][:, None], (f, n))
        if self.difficulty:
            log_v = log_v + jnp.exp(v["log_sd_d"][0]) * v["t"][None, :]
        clean = -0.5 * (_LOG_2PI + log_v + (data.y - eta) ** 2 / jnp.exp(log_v))
        if self.censored:
            clean = jnp.where(data.censored, _log_interval(eta, jnp.exp(0.5 * log_v), data), clean)
        if self.contamination:
            logit = (jnp.exp(v["log_sd_a"][0]) * v["a"][:, None] + jnp.exp(v["log_sd_b"][0]) * v["b"][None, :]
                     + v["c"][0])
            a_ = -jnp.logaddexp(0.0, logit) + clean
            total = jnp.logaddexp(a_, -jnp.logaddexp(0.0, -logit) + data.log_marginal)
            share = jnp.exp(a_ - total)
        else:
            total, share = clean, jnp.ones_like(clean)
        lp = (jnp.where(data.observed, total, 0.0).sum() - 0.5 * ((alpha / data.offset_sd) ** 2).sum()
              - 0.5 * ((lmat / data.loading_sd) ** 2).sum() - f * jnp.log(spread).sum())
        return lp, Cells(z=z, loadings=lmat, share=share)

    def __call__(self, x: jax.Array, data: PanelData) -> jax.Array:
        lp, _ = self._terms(x, data)
        dx = x - data.mean
        log_s = x[data.spreads]
        return lp - 0.5 * data.precision @ dx ** 2 + (log_s - data.rates * jnp.exp(log_s)).sum()

    def cells(self, x: jax.Array, data: PanelData) -> Cells:
        return self._terms(x, data)[1]


def _log_interval(eta: jax.Array, sd: jax.Array, data: PanelData) -> jax.Array:
    """Each censored cell's log probability of its interval, log(Phi(b) - Phi(a)) in standard units: an interval
    above 0 mirrored below it, where `log_ndtr` keeps its precision, so neither tail underflows. Each end's standard
    unit is read only where that end is finite, so no infinity reaches the gradient."""
    both = data.lower_finite & data.upper_finite
    a, b = (data.lower - eta) / sd, (data.upper - eta) / sd
    a_, b_ = jnp.where(both, a, -1.0), jnp.where(both, b, 1.0)
    flip = (a_ + b_) > 0
    lo, hi = jnp.where(flip, -b_, a_), jnp.where(flip, -a_, b_)
    top = log_ndtr(hi)
    interval = top + jnp.log1p(-jnp.exp(log_ndtr(lo) - top))
    above = log_ndtr(jnp.where(data.lower_finite, -a, 0.0))       # only the lower end finite
    below = log_ndtr(jnp.where(data.upper_finite, b, 0.0))        # only the upper end finite
    return jnp.where(both, interval, jnp.where(data.lower_finite, above, jnp.where(data.upper_finite, below, 0.0)))


def _readouts(target: PanelTarget, xs: jax.Array, data: PanelData) -> Cells:
    return jax.vmap(lambda x: target.cells(x, data))(xs)


_compiled_readouts = jax.jit(_readouts, static_argnames=("target",))


class CellDraws(NamedTuple):
    """`Cells` at each of several draws, in numpy, with a leading axis of draws."""

    z: np.ndarray
    loadings: np.ndarray
    share: np.ndarray


def readouts(target: PanelTarget, xs: np.ndarray, data: PanelData) -> CellDraws:
    """Each draw's cells, the draws `xs` one a row."""
    with jax.enable_x64(True):
        out = _compiled_readouts(target, jnp.asarray(xs, dtype=jnp.float64), data)
        return CellDraws(z=np.asarray(out.z), loadings=np.asarray(out.loadings), share=np.asarray(out.share))
