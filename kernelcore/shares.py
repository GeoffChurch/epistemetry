"""How a quality's variance divides: the joint prior on the factor model's spreads
(a consumer's docs/specs/2026-09-22-benchmark-design.md §5, decision 36).

A quality is q_t = sum over factors f of beta_f[level_f(t)] + epsilon_t. Independent priors on
the spreads would make every factor added add prior variance to q, and so move every other
factor's contrasts. The prior is instead on the total and on how it divides -- the hierarchical
decomposition of Fuglstad, Hem, Knight, Rue and Riebler (arXiv:1902.00242):

- the total spread W, with W^2 = sigma_epsilon^2 + sum_f sigma_f^2, has the prior the quality
  spread had alone (stated by the caller, which owns W's coordinate);
- rho, the residual's share of W^2, is Beta(2, 1): its density vanishes at zero, so no item is
  ever exactly its configuration, and is largest at one, so every factor may be null;
- pi, the factors' shares of the rest, is Dirichlet(1).

So sigma_epsilon = W sqrt(rho) and sigma_f = W sqrt((1 - rho) pi_f). With no factors there is
nothing to divide: rho is 1 and sigma_epsilon is W, exactly the model before.

The division lives in unconstrained coordinates: rho's logit, then the factors' additive
log-ratios against the last (pi = softmax(y, 0)). The log prior includes both maps' Jacobians,
rho (1 - rho) and prod_f pi_f, so up to a constant it is 2 log rho + log(1 - rho) + sum_f log
pi_f. Its mode is off every boundary, which is what lets the fit at the mode use it as it is.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np


def n_coords(k: int) -> int:
    """How many coordinates a division among `k` factors has: none without factors, else rho's
    logit and k - 1 log-ratios."""
    if k < 0:
        raise ValueError(f"a division is among a non-negative number of factors, not {k}")
    return k


class Division(NamedTuple):
    residual: np.ndarray    #: (...,) rho, the residual's share of W^2
    factors: np.ndarray     #: (..., k) pi, each factor's share of the rest; each row sums to 1


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.asarray(np.maximum(x, 0.0) + np.log1p(np.exp(-np.abs(x))))


def divide(coords: np.ndarray, k: int) -> Division:
    """`coords` (..., n_coords(k)) -> the division."""
    c = np.asarray(coords, dtype=np.float64)
    if c.shape[-1] != n_coords(k):
        raise ValueError(f"a division among {k} factors has {n_coords(k)} coordinates, "
                         f"not {c.shape[-1]}")
    lead = c.shape[:-1]
    if k == 0:
        return Division(np.ones(lead), np.empty((*lead, 0)))
    rho = np.exp(-_softplus(-c[..., 0]))
    y = np.concatenate([c[..., 1:], np.zeros((*lead, 1))], axis=-1)
    e = np.exp(y - y.max(axis=-1, keepdims=True))
    return Division(rho, e / e.sum(axis=-1, keepdims=True))


def spreads(log_total: np.ndarray | float, d: Division) -> tuple[np.ndarray, np.ndarray]:
    """(sigma_epsilon (...,), sigma_f (..., k)) from log W and the division."""
    w = np.exp(np.asarray(log_total, dtype=np.float64))
    rest = (1.0 - d.residual)[..., None] * d.factors
    return w * np.sqrt(d.residual), w[..., None] * np.sqrt(rest)


def log_prior(coords: np.ndarray, k: int) -> float:
    """The division's log prior density in its coordinates, Jacobians included, up to a
    constant; 0 without factors."""
    if k == 0:
        return 0.0
    c = np.asarray(coords, dtype=np.float64)
    b = c[0:1]
    y = np.concatenate([c[1:], [0.0]])
    log_pi = y - (y.max() + np.log(np.sum(np.exp(y - y.max()))))
    return float(-2.0 * _softplus(-b)[0] - _softplus(b)[0] + np.sum(log_pi))


def gradient(coords: np.ndarray, k: int, g_residual: float,
             g_factors: np.ndarray) -> np.ndarray:
    """The gradient, in the coordinates, of the log prior plus the rest of a log density given
    the rest's gradient in log sigma_epsilon (`g_residual`) and in each log sigma_f
    (`g_factors`). log sigma_epsilon = log W + log(rho) / 2 and log sigma_f = log W + (log(1 -
    rho) + log pi_f) / 2, so W's own coordinate takes g_residual + sum(g_factors), which the
    caller adds."""
    if k == 0:
        return np.empty(0)
    d = divide(coords, k)
    rho = float(d.residual)
    pi = d.factors
    total = float(np.sum(g_factors))
    out = np.empty(k)
    out[0] = 0.5 * g_residual * (1.0 - rho) - 0.5 * total * rho + 2.0 * (1.0 - rho) - rho
    out[1:] = 0.5 * (g_factors[:-1] - pi[:-1] * total) + 1.0 - k * pi[:-1]
    return out


def sample(rng: np.random.Generator, k: int, n: int) -> Division:
    """`n` draws of the division from its prior."""
    if k == 0:
        return Division(np.ones(n), np.empty((n, 0)))
    return Division(rng.beta(2.0, 1.0, n), rng.dirichlet(np.ones(k), n))
