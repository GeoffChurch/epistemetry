"""Stated chances of events over finitely many worlds: whether they are coherent, the nearest coherent ones when they
are not, and the maximum-entropy weights that give them (GeoffChurch/epistemetry#35).

`events` is an (m, e) 0/1 matrix, one row per possible world and one column per event (a `worlds.Block`'s values are
its variables' events), and `chances` the e stated chances. Each question is one program on those two arrays:

- `support`: the worlds that some distribution giving every chance can weigh. None means the chances are incoherent
  (de Finetti: some book of bets on them loses whatever world is true). One linear program: maximize the sum of
  t_j <= min(w_j, 1) over unnormalized weights w giving the chances, so every world that can be weighed is.
- `nearest`: when they are incoherent, the coherent chances at least total (L1) distance, and a distribution giving
  them. One linear program; the nearest chances need not be unique, and this is one of them.
- `maximum_entropy`: among the distributions giving the chances, the one of most entropy (the I-projection of the
  uniform), for a consumer that has only marginals and no generative model. Solved on the support, where a strictly
  positive solution exists, so the dual (a log-sum-exp, minimized by L-BFGS) attains its minimum. Chances of exactly
  0 or 1, and the zeros they imply, are hard constraints and leave the support rather than the dual.

Against a belief already held, an event's derived chance is `worlds.chances(block, events)`, to set beside the stated
one.

scipy (HiGHS for the linear programs, L-BFGS-B for the dual) is imported inside the functions that need it, so that
importing `stats` loads numpy alone (`tests/test_layout.py`).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from epistemetry._shape import Bool, Float


def _checked(events: Float[np.ndarray, "m e"], chances: Float[np.ndarray, "e"]) -> tuple[np.ndarray, np.ndarray]:
    events, chances = np.asarray(events, dtype=float), np.asarray(chances, dtype=float)
    if events.ndim != 2 or events.shape[0] == 0:
        raise ValueError(f"events must be (worlds, events) with at least one world, got {events.shape}")
    if chances.shape != (events.shape[1],):
        raise ValueError(f"chances must be ({events.shape[1]},), got {chances.shape}")
    if not np.isin(events, (0.0, 1.0)).all():
        raise ValueError("events must be 0/1: whether each world is in each event")
    if not (np.isfinite(chances).all() and ((chances >= 0) & (chances <= 1)).all()):
        raise ValueError("chances must lie in [0, 1]")
    return events, chances


def support(events: Float[np.ndarray, "m e"], chances: Float[np.ndarray, "e"]) -> Bool[np.ndarray, "m"]:
    """Which worlds some distribution giving every chance weighs; all False when the chances are incoherent."""
    import scipy.sparse as sp
    from scipy.optimize import linprog

    events, chances = _checked(events, chances)
    m, e = events.shape
    # Variables [w (m), t (m), s]: maximize sum t subject to t <= w, sum w = s, events^T w = chances s.
    cost = np.concatenate([np.zeros(m), -np.ones(m), [0.0]])
    eye = sp.identity(m, format="csr")
    upper = sp.hstack([-eye, eye, sp.csr_matrix((m, 1))], format="csr")
    equal = sp.vstack([sp.hstack([sp.csr_matrix(np.ones((1, m))), sp.csr_matrix((1, m)), sp.csr_matrix([[-1.0]])]),
                       sp.hstack([sp.csr_matrix(events.T), sp.csr_matrix((e, m)), sp.csr_matrix(-chances[:, None])])],
                      format="csr")
    bounds = [(0, None)] * m + [(0, 1)] * m + [(0, None)]
    out = linprog(cost, A_ub=upper, b_ub=np.zeros(m), A_eq=equal, b_eq=np.zeros(1 + e), bounds=bounds,
                  method="highs")
    if out.status != 0 or out.x is None:
        raise RuntimeError(f"support's linear program did not solve: {out.message}")
    return np.asarray(out.x[m:2 * m] > 0.5)  # 0 or 1 at the optimum: a world that can be weighed is scaled to t = 1


def coherent(events: Float[np.ndarray, "m e"], chances: Float[np.ndarray, "e"]) -> bool:
    """Whether some distribution over the worlds gives every chance."""
    return bool(support(events, chances).any())


@dataclass(frozen=True, kw_only=True)
class Nearest:
    """Coherent chances at least total distance from the stated ones (`moved` = chances - stated, nonzero where an
    event's chance had to change), and a distribution over the worlds giving them."""

    chances: Float[np.ndarray, "e"]
    moved: Float[np.ndarray, "e"]
    weights: Float[np.ndarray, "m"]


def nearest(events: Float[np.ndarray, "m e"], chances: Float[np.ndarray, "e"]) -> Nearest:
    """The coherent chances nearest the stated ones in total absolute change (one of them, when several tie)."""
    import scipy.sparse as sp
    from scipy.optimize import linprog

    events, chances = _checked(events, chances)
    m, e = events.shape
    # Variables [w (m), up (e), down (e)]: minimize sum(up + down) subject to events^T w - up + down = chances, sum w = 1.
    cost = np.concatenate([np.zeros(m), np.ones(2 * e)])
    equal = sp.vstack([sp.hstack([sp.csr_matrix(events.T), -sp.identity(e), sp.identity(e)]),
                       sp.hstack([sp.csr_matrix(np.ones((1, m))), sp.csr_matrix((1, 2 * e))])], format="csr")
    out = linprog(cost, A_eq=equal, b_eq=np.concatenate([chances, [1.0]]), bounds=[(0, None)] * (m + 2 * e),
                  method="highs")
    if out.status != 0 or out.x is None:
        raise RuntimeError(f"nearest's linear program did not solve: {out.message}")
    weights = np.clip(out.x[:m], 0.0, None)
    weights = weights / weights.sum()
    derived = weights @ events
    return Nearest(chances=derived, moved=derived - chances, weights=weights)


@dataclass(frozen=True, kw_only=True)
class Fit:
    """The maximum-entropy weights over the worlds (0 off the support), and the largest gap between an event's chance
    under them and the stated one."""

    weights: Float[np.ndarray, "m"]
    worst: float


def maximum_entropy(events: Float[np.ndarray, "m e"], chances: Float[np.ndarray, "e"], *, tolerance: float) -> Fit:
    """The distribution of most entropy giving every chance, each to within `tolerance`, or an error. Refuses
    incoherent chances: fit `nearest(...).chances` instead, deliberately."""
    from scipy.optimize import minimize
    from scipy.special import logsumexp, softmax

    if not tolerance > 0:
        raise ValueError(f"tolerance must be positive, got {tolerance!r}")
    events, chances = _checked(events, chances)
    keep = support(events, chances)
    if not keep.any():
        raise ValueError("the chances are incoherent: no distribution over the worlds gives them (see nearest)")
    live = events[keep]

    def dual(lam: np.ndarray) -> tuple[float, np.ndarray]:
        z = live @ lam
        return float(logsumexp(z) - lam @ chances), np.asarray(live.T @ softmax(z) - chances)

    out = minimize(dual, np.zeros(events.shape[1]), jac=True, method="L-BFGS-B",
                   options={"gtol": tolerance, "ftol": 0.0, "maxiter": 10_000})
    weights = np.zeros(events.shape[0])
    weights[keep] = softmax(live @ out.x)
    worst = float(np.abs(weights @ events - chances).max())
    if worst > tolerance:
        raise RuntimeError(f"the fit stopped {worst:.3g} from the stated chances, above the tolerance "
                           f"{tolerance:g}: {out.message}")
    return Fit(weights=weights, worst=worst)
