"""GENERATOR 3 -- telephone retention/dispersion/half-life + collision/fidelity.

  - Three numpy-only numeric helpers over a telephone chain's embeddings: mean_pairwise_dispersion,
    half_life, hop0_pca_project. Corpus IO and the chain's run orchestration (translator, embedder,
    index) are the caller's.
  - `Fidelity` and `CollisionFidelityEstimator`, stdlib-only (`dataclasses`, `math.comb`).
    collision()'s var is a within-cell monitoring proxy, not the design-based two-stage cluster
    variance used for formal inference.

Only numpy + stdlib (`dataclasses`, `math.comb`, `__future__`) are imported here.
"""
from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass, field
from math import comb
from typing import TypeVar

import numpy as np


# ---------------------------------------------------------------------------------------------
# Telephone-chain numerics.
# ---------------------------------------------------------------------------------------------


def mean_pairwise_dispersion(emb: np.ndarray) -> float:
    """Mean pairwise cosine distance over the cloud (rows assumed L2-normalized). 0 = identical."""
    n = emb.shape[0]
    if n < 2:
        return 0.0
    C = emb @ emb.T
    off_mean = (float(C.sum()) - float(np.trace(C))) / (n * (n - 1))
    return 1.0 - off_mean


#: `half_life`'s labels, returned as given. An old-style TypeVar: beartype checks a parameter
#: annotated with one, and skips one annotated with a PEP 695 parameter (see epistemetry.ratings.pairwise).
Label = TypeVar("Label")


def half_life(values: Sequence[float], labels: Sequence[Label], *,
              threshold: float = 0.5) -> Label | None:
    """The label of the first entry whose value falls below `threshold`; None if none does.

    Takes two parallel sequences rather than records plus a field NAME. The previous signature was
    `half_life(hops: list[dict], *, key="mrr")` and indexed `h[key]` / `h["hop"]` -- a runtime
    string lookup into a record whose fields are fixed and known wherever a caller is written, so
    a renamed field failed at runtime (or silently, had the key carried a default) instead of
    being caught. The caller now names its own field, where it knew the name anyway:

        half_life([h["mrr"] for h in hops], [h["hop"] for h in hops])

    `labels` is returned verbatim and is not required to be numeric -- callers label hops by index
    today, but nothing here depends on that."""
    for label, v in zip(labels, values):
        if v < threshold:
            return label
    return None


def hop0_pca_project(embs: list[np.ndarray]) -> list[np.ndarray]:
    """Project every hop into the 2-D frame FIXED by hop 0 (top-2 PCA of the originals): centered
    on the hop-0 mean, axes = hop-0's leading right singular vectors. Honest — the frame is the
    initial diversity, independent of any later hop, so it can only understate collapse."""
    mu = embs[0].mean(axis=0)
    centered = embs[0] - mu
    if centered.shape[0] < 2 or centered.shape[1] < 2:
        raise ValueError(f"hop0_pca_project needs n>=2 and d>=2; got {centered.shape}")
    _, _, Vt = np.linalg.svd(centered, full_matrices=False)
    W = Vt[:2].T                                  # (d, 2)
    return [(E - mu) @ W for E in embs]


# ---------------------------------------------------------------------------------------------
# Collision/fidelity estimation.
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class Fidelity:
    """Closed result of CollisionFidelityEstimator.fidelity(). Serialize via asdict() on the wire."""
    mrr: float
    dist_ratio: float
    escape_rate: float
    n: int


@dataclass(kw_only=True)
class CollisionFidelityEstimator:
    golden_ids: set[Hashable]
    _counts: dict[Hashable, int] = field(default_factory=dict)
    _n: int = 0
    _mrr_sum: float = 0.0
    _dist_ratio_sum: float = 0.0
    _dist_ratio_k: int = 0
    _escape: int = 0

    def update(self, sent_id: Hashable, ranked_ids: Sequence[Hashable],
               ranked_dists: Sequence[float], golden_id: Hashable) -> None:
        nn_id = ranked_ids[0]
        self._n += 1
        self._counts[nn_id] = self._counts.get(nn_id, 0) + 1
        if nn_id not in self.golden_ids:
            self._escape += 1
        if golden_id in ranked_ids:
            rank = ranked_ids.index(golden_id) + 1
            self._mrr_sum += 1.0 / rank
            d_nn1 = ranked_dists[0]
            d_gold = ranked_dists[ranked_ids.index(golden_id)]
            # dist_ratio uses cosine distance (1-cos, non-negative) from the index; >= 1 when the
            # CSLS top-1 is also the cosine-nearest (the usual case), can be < 1 otherwise.
            if d_nn1 != 0:
                self._dist_ratio_sum += d_gold / d_nn1
                self._dist_ratio_k += 1
            elif d_gold == 0:
                self._dist_ratio_sum += 1.0          # golden IS nn1, both at distance 0
                self._dist_ratio_k += 1
            # else d_nn1==0 < d_gold: true ratio is +inf -> skip (don't fabricate 1.0)

    def collision(self) -> tuple[float, float]:
        if self._n < 2:
            return (0.0, 0.0)
        colliding = sum(comb(c, 2) for c in self._counts.values())
        total = comb(self._n, 2)
        u = colliding / total
        return (u, self._collision_var(u))

    def _collision_var(self, u: float) -> float:
        """Plug-in U-statistic variance: Var(U) = [4(n-2) z1 + 2 z2] / (n(n-1)),
        z2 = u(1-u); z1 = E_i[g_i^2] - u^2 with g_i = (count[nn_i]-1)/(n-1) the per-item
        agreement projection. Both computable from the histogram."""
        n = self._n
        if n < 3:
            return 0.0
        denom = n - 1
        sum_g = 0.0
        sum_g2 = 0.0
        for c in sorted(self._counts.values()):
            g = (c - 1) / denom
            sum_g += c * g
            sum_g2 += c * g * g
        mean_g = sum_g / n
        z1 = max(0.0, sum_g2 / n - mean_g * mean_g)
        z2 = u * (1.0 - u)
        return (4.0 * (n - 2) * z1 + 2.0 * z2) / (n * (n - 1))

    def fidelity(self) -> Fidelity:
        n = max(1, self._n)
        return Fidelity(
            mrr=self._mrr_sum / n,
            dist_ratio=(self._dist_ratio_sum / self._dist_ratio_k) if self._dist_ratio_k else float("nan"),
            escape_rate=self._escape / n,
            n=self._n,
        )
