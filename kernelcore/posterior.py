"""The posterior of `kernelcore.pairwise`'s model, sampled.

a consumer's docs/specs/2026-09-22-benchmark-design.md §5 (amended
2026-09-28) says why. `PairwiseFit` plugs the four random-effect spreads in at their mode, and
where the data are thin that mode is the floor, where a term adds no uncertainty: its 95%
intervals covered x of true percentiles at about 40 judgments per judge, against y for
the posterior. Here every effect and every spread is sampled together, so an interval carries
the uncertainty about the spreads too.

The model is `pairwise`'s, exactly. For a comparison by instrument s with item a shown first:
eta = J theta, with theta = scale * z: each item's quality is N(0, sq^2) with sq ~ Gamma(2) with
its mode at QUALITY_SPREAD_MODE; the order advantage and the affinity bonus are N(0, BIAS_SD^2);
each random effect is N(0, spread^2) with its spread drawn from a `SpreadPrior`. The random
effects are NON-CENTERED (z standard normal, the spread a factor), which is the right geometry
exactly where the data are weak: there a centered effect and its spread form a funnel.

The position of the sampler is phi = [log sq | u | z]: `u` is the prior's parameters (for
`PenalizedComplexity`, the four log spreads per instrument).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.special import expit

from kernelcore.pairwise import BIAS_SD, QUALITY_SPREAD_MODE, QUALITY_SPREAD_START, Design
from kernelcore.spread_priors import SpreadPrior


class Model:
    def __init__(self, design: Design, prior: SpreadPrior) -> None:
        self.design, self.prior = design, prior
        self.n_u = prior.n_params(design.n_inst)
        self.dim = 1 + self.n_u + design.n
        self._jt = design.J.T.tocsr()
        self._scale = np.empty(design.n)
        self._scale[design.o_a:design.o_u] = BIAS_SD          # the order advantage and the bonus

    def start(self, rng: np.random.Generator) -> np.ndarray:
        phi = np.empty(self.dim)
        phi[0] = math.log(QUALITY_SPREAD_START) + 0.1 * rng.standard_normal()
        phi[1:1 + self.n_u] = self.prior.start(self.design.n_inst, rng)
        phi[1 + self.n_u:] = 0.1 * rng.standard_normal(self.design.n)
        return phi

    def logp_grad(self, phi: np.ndarray) -> tuple[float, np.ndarray]:
        """The log posterior, up to a constant, and its gradient. eta is linear in theta, so the
        gradient is two sparse matrix-vector products and a few bincounts."""
        d, S = self.design, self.design.n_inst
        u, z = phi[1:1 + self.n_u], phi[1 + self.n_u:]
        sq = math.exp(phi[0])
        sig = self.prior.spreads(u, S)
        blocks = d.blocks()
        sc = self._scale
        sc[:d.n_item] = sq
        for k, (a, b, owner) in enumerate(blocks):
            sc[a:b] = sig[k][owner]
        eta = d.J @ (sc * z)
        ll = float(d.y @ eta - np.logaddexp(0.0, eta).sum())
        gth = self._jt @ (d.y - expit(eta))
        t = gth * z
        g = np.empty(self.dim)
        g[1 + self.n_u:] = sc * gth - z
        g_ls = np.empty((4, S))
        for k, (a, b, owner) in enumerate(blocks):
            g_ls[k] = sig[k] * np.bincount(owner, weights=t[a:b], minlength=S)
        lp_u, g[1:1 + self.n_u] = self.prior.logp_grad(u, S, g_ls)
        g[0] = sq * float(t[:d.n_item].sum()) + 2.0 - sq / QUALITY_SPREAD_MODE
        lp = ll - 0.5 * float(z @ z) + 2.0 * phi[0] - sq / QUALITY_SPREAD_MODE + lp_u
        return lp, g
