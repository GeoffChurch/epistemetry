"""Maximum diversity: the effective number of distinct things in a set, given how similar each pair is.

`similarity` is a symmetric (n, n) matrix with nonnegative entries and a positive diagonal (1 where each thing is
wholly similar to itself). Leinster and Meckes ("Maximizing diversity in biology and beyond", Entropy 2016) show that
the largest similarity-sensitive diversity any distribution over the n things attains is the same at every order q,
and attained by one distribution. At order 2 it is

    D = 1 / min { p' Z p : p on the simplex },

which counts n mutually dissimilar things as n, k exact duplicates as one, and two things at similarity s as
2 / (1 + s). Adding a thing never lowers it: the old maximizer, with zero on the new thing, is still feasible. That
is the property a count of correlated instruments needs and a sum of per-member discounts lacks (two independent
members and a third correlated 0.5 with both read 1.833 by `sum_i 1 / sum_j Z_ij`, 2.0 here).

The minimum is a quadratic program, convex when Z is positive semidefinite. Two ways to solve it, `DiversityProgram`:

- `ConvexProgram` needs Z positive semidefinite, and scales to hundreds of things.
- `SubsetSearch` needs only the conditions above, and is exact. Leinster and Meckes' theorem: D is the largest
  magnitude (the sum of w where Z_B w = 1) of any principal submatrix Z_B that has a nonnegative such w, and p is that
  w / D on B. It visits all 2^n - 1 subsets, so it is for tens of things at most. A matrix that is not positive
  semidefinite needs it, e.g. a correlation matrix with its negative entries set to zero.

The maximizing distribution need not be unique (it is not, between exact duplicates); `effective` always is.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import NamedTuple, Protocol

import numpy as np
from epistemetry._shape import Float


class MaxDiversity(NamedTuple):
    effective: float
    """The maximum diversity D: the effective number of things."""
    weights: Float[np.ndarray, "n"]
    """A maximizing distribution over the things, p with 1 / (p' Z p) = D."""


class DiversityProgram(Protocol):
    """How the maximum diversity of a similarity matrix is computed."""

    def maximize(self, similarity: Float[np.ndarray, "n n"]) -> MaxDiversity:
        ...


def _checked(similarity: np.ndarray) -> np.ndarray:
    z = np.asarray(similarity, dtype=float)
    if z.ndim != 2 or z.shape[0] != z.shape[1] or z.shape[0] == 0:
        raise ValueError(f"a similarity is a nonempty square matrix, got shape {z.shape}")
    if not np.all(np.isfinite(z)):
        raise ValueError("a similarity must be finite")
    if not np.allclose(z, z.T, rtol=0.0, atol=1e-12):
        raise ValueError("a similarity must be symmetric")
    if (z < 0).any():
        raise ValueError("a similarity must be nonnegative")
    if (np.diag(z) <= 0).any():
        raise ValueError("a similarity's diagonal must be positive: each thing is similar to itself")
    return z


@dataclass(frozen=True, kw_only=True)
class ConvexProgram:
    """The quadratic program by SLSQP from the uniform distribution; refuses a similarity that is not positive
    semidefinite, where the program is not convex and a local minimum need not be the global one."""

    def maximize(self, similarity: Float[np.ndarray, "n n"]) -> MaxDiversity:
        # scipy only here: `stats` and `panel` import without it (tests/test_layout.py).
        from scipy.optimize import Bounds, LinearConstraint, minimize

        z = _checked(similarity)
        n = len(z)
        if np.linalg.eigvalsh(z).min() < -1e-9 * np.abs(z).max():
            raise ValueError("ConvexProgram needs a positive semidefinite similarity; SubsetSearch takes any")
        def quadratic(p: np.ndarray) -> tuple[float, np.ndarray]:
            zp = z @ p
            return float(p @ zp), 2.0 * zp

        res = minimize(quadratic, np.full(n, 1.0 / n), jac=True, bounds=Bounds(np.zeros(n), np.ones(n)),
                       constraints=LinearConstraint(np.ones((1, n)), lb=1.0, ub=1.0),
                       method="SLSQP", options={"ftol": 1e-14, "maxiter": 1000})
        if not res.success:
            raise RuntimeError(f"maximum diversity did not converge: {res.message}")
        p = np.clip(np.asarray(res.x), 0.0, None)
        p = p / p.sum()
        return MaxDiversity(effective=float(1.0 / (p @ z @ p)), weights=p)


@dataclass(frozen=True, kw_only=True)
class SubsetSearch:
    """Leinster and Meckes' exact characterization over every principal submatrix (this module's docstring). A
    singular submatrix is skipped: one holding exact duplicates has a nonsingular submatrix, one copy of each, with
    the same magnitude, so nothing is lost and ties go to the earlier subset."""

    def maximize(self, similarity: Float[np.ndarray, "n n"]) -> MaxDiversity:
        z = _checked(similarity)
        n = len(z)
        best, best_b, best_w = -np.inf, tuple[int, ...]((0,)), np.ones(1)
        for k in range(1, n + 1):
            for b in itertools.combinations(range(n), k):
                zb = z[np.ix_(b, b)]
                if np.linalg.cond(zb) > 1e12:
                    continue
                w = np.linalg.solve(zb, np.ones(k))
                if (w >= -1e-12).all() and w.sum() > best + 1e-12:
                    best, best_b, best_w = float(w.sum()), b, w
        p = np.zeros(n)
        p[list(best_b)] = np.clip(best_w, 0.0, None) / best
        return MaxDiversity(effective=float(1.0 / (p @ z @ p)), weights=p)
