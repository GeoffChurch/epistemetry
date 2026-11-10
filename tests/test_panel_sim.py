"""The panel simulator's truth: what an evaluation scores the panel pipeline against has to mean what it says."""
from __future__ import annotations

import numpy as np
import pytest

from tests.panel_sim import Blind, Geometry, Homogeneous, OneExcellent, Spread, corrupt, draw

GEOMETRY = Geometry(languages=6, concepts=20, dim=16, rank=8, language_noise=0.3)


def test_a_noiseless_embedder_reproduces_the_references_exactly() -> None:
    panel = draw(np.random.default_rng(0), geometry=GEOMETRY, noise=np.array([0.0, 0.5]))
    np.testing.assert_allclose(panel.embeddings[0], panel.references, rtol=0, atol=1e-12)
    np.testing.assert_allclose(panel.true_reliability[0], 1.0, rtol=0, atol=1e-12)


def test_a_blind_embedder_carries_nothing_and_reliability_falls_with_noise() -> None:
    noise = Blind(count=1, low=0.1, high=0.8, blind=50.0).noise(5)
    panel = draw(np.random.default_rng(1), geometry=GEOMETRY, noise=noise)
    per_embedder = np.median(panel.true_reliability, axis=1)
    assert abs(per_embedder[-1]) < 0.2, per_embedder
    assert (np.diff(per_embedder[:-1]) < 0).all(), per_embedder


@pytest.mark.parametrize("regime,expected", [
    (Homogeneous(level=0.5), [0.5, 0.5, 0.5]),
    (Spread(low=0.2, high=0.8), [0.2, 0.5, 0.8]),
    (OneExcellent(best=0.05, rest=0.6), [0.05, 0.6, 0.6]),
    (Blind(count=1, low=0.2, high=0.6, blind=20.0), [0.2, 0.6, 20.0]),
])
def test_each_regime_sets_the_noise_it_names(regime: Homogeneous | Spread | OneExcellent | Blind,
                                             expected: list[float]) -> None:
    np.testing.assert_allclose(regime.noise(3), expected)


def test_a_blind_regime_refuses_a_panel_with_no_one_left_to_see() -> None:
    with pytest.raises(ValueError, match="more than 2"):
        Blind(count=2, low=0.2, high=0.6, blind=20.0).noise(2)


def test_a_swap_copies_another_concept_s_vector_in_the_corrupted_frames_only() -> None:
    rng = np.random.default_rng(2)
    panel = draw(rng, geometry=GEOMETRY, noise=np.array([0.2, 0.4, 0.6]))
    bad = corrupt(rng, panel, frames=[0, 2], cells=5, sizes=(1.0, 1.0))
    assert bad.mask.sum() == 5 and (bad.size[bad.mask] == 1.0).all() and (bad.size[~bad.mask] == 0.0).all()
    np.testing.assert_array_equal(bad.embeddings[1], panel.embeddings[1])
    for f in (0, 2):
        np.testing.assert_array_equal(bad.embeddings[f][~bad.mask], panel.embeddings[f][~bad.mask])
        changed = bad.embeddings[f][bad.mask]
        # each corrupted vector is, exactly, some other concept's vector of the same language
        for (lang, c), v in zip(np.argwhere(bad.mask), changed):
            others = np.delete(bad.embeddings[f][lang], c, axis=0)
            assert (others == v).all(-1).any()


def test_a_graded_corruption_moves_a_vector_part_of_the_way() -> None:
    rng = np.random.default_rng(3)
    panel = draw(rng, geometry=GEOMETRY, noise=np.array([0.3, 0.3]))
    bad = corrupt(rng, panel, frames=[0, 1], cells=8, sizes=(0.2, 0.6))
    a = bad.size[bad.mask]
    assert ((a >= 0.2) & (a <= 0.6)).all()
    cos = (bad.embeddings[0] * panel.embeddings[0]).sum(-1)[bad.mask]
    assert ((cos < 1.0 - 1e-6) & (cos > 0.0)).all(), "moved, but not all the way"
    np.testing.assert_allclose(np.linalg.norm(bad.embeddings[0], axis=-1), 1.0)
