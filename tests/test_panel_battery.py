"""The injection battery's claims about a panel, as properties checked here.

A consumer certified `panel` on its own 14-embedder panel by injecting three corruptions into 3% of
cells: REAL (the same cells in every embedder, a bad reference), ARTIFACT (cells in one embedder
only) and SPLIT (cells in half the embedders). There the consensus score detected REAL (AUC 0.996),
filtered ARTIFACT (0.52) and its conflict caught SPLIT (0.99). Those numbers need that panel; what
this file checks is what they rest on, in two layers:

- the scorer: a swapped reference vector in one frame ranks first or second among its cells;
- the reduction: one frame cannot move the consensus score, every frame agreeing can, and a panel
  split in half is conflict. These are exact on constructed per-frame scores, and each is checked
  against the fault it exists to catch, a weighted mean in place of the weighted median.

Exact properties of the reduction are not the battery's numbers on embeddings, where frames spike by
different amounts. On simulated panels (`experiments/panel_battery.py --embedders 6 14 --seeds 15
--noise 0.2 1.5`: embedders from true reliability 0.98 down to 0.42, 3% of cells), with 6 and 14
embedders:
- REAL: score AUC 0.964 and 0.981;
- ARTIFACT, made in the most reliable embedder: score AUC 0.660 and 0.583. That embedder's weight
  pulls the lower median toward it, and a lone frame moves the median by one order statistic of the
  others, which matters more on a small panel. On a panel of near-equal embedders (`--noise 0.2 0.8`)
  it is 0.552 and 0.518;
- SPLIT: conflict AUC 0.963 at both sizes, while the score still rises (AUC 0.84 and 0.79) rather
  than abstaining as it does on the exact panels below;
- conflict also reads REAL at 0.93 and 0.95: a unanimous error is not unanimous in size.
"""
from __future__ import annotations

import numpy as np
import pytest

from epistemetry.panel import (
    AUDITING,
    IndependentFrames,
    WeightedMean,
    anomaly_from_stack,
    consensus_anomaly,
    frame_reliability,
)
from tests.panel_readouts import R2_RAW_MEDIAN, RAW_MEDIAN

_N, _C = 3, 8
_SPIKE = 100.0


def _flat(F: int) -> list[np.ndarray]:
    """F frames that agree exactly: each cell's score is the same in every frame."""
    base = np.arange(_N * _C, dtype=float).reshape(_N, _C) / 10.0
    return [base.copy() for _ in range(F)]


def _readout(scores: list[np.ndarray], noise_floors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    v = consensus_anomaly(scores, noise_floors, reduction=R2_RAW_MEDIAN, counting=IndependentFrames())
    return v.score, v.conflict


def _mean(scores: list[np.ndarray], noise_floors: np.ndarray) -> np.ndarray:
    """The fault: the same weights, reduced by their mean."""
    w = frame_reliability(noise_floors)
    return WeightedMean().present(WeightedMean().prepare(np.stack(scores), w, axis=0))


def _spiked(scores: list[np.ndarray], frames: range | list[int], cell: tuple[int, int]) -> list[np.ndarray]:
    out = [s.copy() for s in scores]
    for f in frames:
        out[f][cell] += _SPIKE
    return out


@pytest.mark.parametrize("F", [2, 3, 4, 5, 6, 14])
def test_a_lone_frame_cannot_move_the_score(F: int) -> None:
    """ARTIFACT: one frame of equal weight flags a cell the others score as usual. The score there
    is what the agreeing frames say, exactly; a weighted mean moves by spike/F."""
    clean, nf = _flat(F), np.zeros((F, _N))
    hit = _spiked(clean, [0], (1, 4))
    score, _ = _readout(hit, nf)
    base_score, _ = _readout(clean, nf)
    np.testing.assert_array_equal(score, base_score)
    leaked = _mean(hit, nf)[1, 4] - _mean(clean, nf)[1, 4]
    assert leaked == pytest.approx(_SPIKE / F), "the mean is the fault this test exists to catch"


@pytest.mark.parametrize("F", [2, 3, 4, 5, 6, 14])
def test_a_lone_frame_is_conflict_only_on_a_panel_of_three_or_fewer(F: int) -> None:
    """The conflict is the inter-quartile width, so a lone dissenter is inside it while it is a
    quarter or more of the panel's weight: on two or three equal frames it is the whole spike, and
    from four frames on it is zero."""
    clean, nf = _flat(F), np.zeros((F, _N))
    _, conflict = _readout(_spiked(clean, [0], (1, 4)), nf)
    assert conflict[1, 4] == (_SPIKE if F <= 3 else 0.0)
    assert np.count_nonzero(conflict) == (1 if F <= 3 else 0)


def test_a_lone_frame_holding_most_of_the_weight_does_move_the_score() -> None:
    """The boundary of the claim above: the median filters a frame only while its weight is below
    half the panel's. A frame holding more than half IS the consensus."""
    F = 5
    clean = _flat(F)
    nf = np.full((F, _N), 0.9)
    nf[0] = 0.0                                       # frame 0: reliability 1; the rest 0.01 each
    score, _ = _readout(_spiked(clean, [0], (1, 4)), nf)
    base_score, _ = _readout(clean, nf)
    assert score[1, 4] == pytest.approx(base_score[1, 4] + _SPIKE)


@pytest.mark.parametrize("F", [3, 6, 14])
def test_every_frame_agreeing_moves_the_score_and_is_not_conflict(F: int) -> None:
    """REAL: every frame flags the cell by the same amount. The score moves by all of it, and the
    conflict, which measures disagreement rather than size, stays zero."""
    clean, nf = _flat(F), np.zeros((F, _N))
    score, conflict = _readout(_spiked(clean, range(F), (2, 7)), nf)
    base_score, _ = _readout(clean, nf)
    assert score[2, 7] == pytest.approx(base_score[2, 7] + _SPIKE)
    np.testing.assert_array_equal(conflict, np.zeros((_N, _C)))


@pytest.mark.parametrize("F", [4, 6, 14])
def test_a_panel_split_in_half_is_conflict_and_the_score_abstains(F: int) -> None:
    """SPLIT: half the frames flag the cell. The conflict there is the whole spike and zero
    elsewhere; the lower median stays with the unflagged half, where the mean commits halfway."""
    clean, nf = _flat(F), np.zeros((F, _N))
    hit = _spiked(clean, range(F // 2), (0, 2))
    score, conflict = _readout(hit, nf)
    base_score, _ = _readout(clean, nf)
    assert conflict[0, 2] == pytest.approx(_SPIKE)
    assert np.count_nonzero(conflict) == 1
    assert score[0, 2] == base_score[0, 2]
    assert _mean(hit, nf)[0, 2] - _mean(clean, nf)[0, 2] == pytest.approx(_SPIKE / 2)


def _structured_stack(rng: np.random.Generator, *, languages: int, concepts: int, dim: int,
                      rank: int, noise: float) -> np.ndarray:
    """One embedder's (languages, concepts, dim) reference vectors, unit length: concepts share a
    rank-`rank` geometry, so each language's kernel rows have structure, and each language sees it
    with its own noise."""
    B = rng.normal(size=(concepts, rank)) @ rng.normal(size=(rank, dim))
    G = B[None] + noise * rng.normal(size=(languages, concepts, dim))
    return G / np.linalg.norm(G, axis=-1, keepdims=True)


@pytest.mark.parametrize("seed", range(25))
def test_a_swapped_reference_is_its_frame_s_most_anomalous_cell(seed: int) -> None:
    """The scorer: replace one language's vector for concept c with its vector for another concept
    (a bad reference). That cell ranks first or second of all 480. Second, because the swap also
    disturbs the cells it now duplicates and is compared with; measured first on 22 of these 25
    seeds and never below second.

    Without the shared low-rank geometry (independent random concepts) the kernels' rows are mostly
    noise and the same swap ranked as low as 16th: the property is about structured references."""
    rng = np.random.default_rng(seed)
    languages, concepts = 12, 40
    G = _structured_stack(rng, languages=languages, concepts=concepts, dim=16, rank=8, noise=0.3)
    lang, c = int(rng.integers(languages)), int(rng.integers(concepts))
    G[lang, c] = G[lang, (c + 1 + int(rng.integers(concepts - 1))) % concepts]
    score = anomaly_from_stack(G, scope=AUDITING).score
    rank = int(np.argsort(-score.ravel()).tolist().index(lang * concepts + c))
    assert rank <= 1, f"the swapped cell ranked {rank + 1} of {score.size}"
