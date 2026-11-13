"""7e: a factor's main effect with its interactions averaged out, under a named weighting, from either centering."""
from __future__ import annotations

import numpy as np
import pytest

from epistemetry.models.declarations import AbsentLevel, Categorical, Nesting, Orthogonal, Part, Raw
from epistemetry.models.kernels import Identity
from epistemetry.models.lgm import LEVEL_JOIN
from epistemetry.models.posterior import NonCentered, Sampling
from epistemetry.ratings.main_effects import EachCell, RatedItems
from epistemetry.ratings.pairwise import (
    PER_ITEM, BradleyTerry, Comparison, ComparisonData, Decomposition, InstrumentDecomposition, QualityFactor,
)
from epistemetry.ratings.posterior import Posterior
from tests.pairwise_sim import PRIORS

DRAWS = 8
SAMPLING = Sampling(chains=1, warmup=20, draws=DRAWS, target_accept=0.8, max_depth=5, parametrization=NonCentered())
#: A 3 x 3 grid with two cells empty; items 9 to 14 repeat cells, so the rated items weigh the cells unequally.
CELLS = [(0, 0), (0, 1), (1, 0), (1, 1), (1, 2), (2, 0), (2, 2), (0, 0), (0, 0), (1, 2), (2, 2), (0, 1), (2, 0)]


def _part(name: str) -> Part:
    return Part(attribute=name, kernel=Identity())


def _data(centering: Raw | Orthogonal, cells: list[tuple[int, int]] = CELLS,
          nestings: tuple[Nesting, ...] = ()) -> ComparisonData[str, str]:
    rng = np.random.default_rng(0)
    n = len(cells)
    cs = [Comparison(instrument=int(rng.integers(2)), first=t, second=(t + d) % n,
                     first_won=float(rng.random() < 0.5), first_affine=0.0, second_affine=0.0)
          for t in range(n) for d in (1, 3)]
    decomposition = Decomposition(
        attributes=(Categorical(name="a", absent=AbsentLevel()), Categorical(name="b", absent=AbsentLevel())),
        implications=(), nestings=nestings,
        factors=(QualityFactor(name="a", parts=(_part("a"),), centering=Raw()),
                 QualityFactor(name="b", parts=(_part("b"),), centering=Raw()),
                 QualityFactor(name="a:b", parts=(_part("a"), _part("b")), centering=centering)),
        levels=tuple({"a": f"a{i}", "b": f"b{j}"} for i, j in cells), covariates=())
    return ComparisonData.of([f"i{t}" for t in range(n)], ["s0", "s1"], cs, decomposition, instrument_decomposition=InstrumentDecomposition.independent(2))


def _posterior(data: ComparisonData[str, str], *, seed: int, spread: float = 1.0) -> Posterior[str, str]:
    """A posterior whose draws are arbitrary centered effects: every column at random, put through the centering map, so
    an orthogonal factor's draws hold its constraints exactly; the spreads at random, or `a:b`'s at `spread` times."""
    model = BradleyTerry.of(data, PRIORS)
    rng = np.random.default_rng(seed)
    effects = model.latent.centering.apply(rng.normal(0.0, 1.0, (DRAWS, model.latent.n)))
    spreads = rng.uniform(0.5, 1.5, (DRAWS, len(model.latent.spreads)))
    spreads[:, model.spread_index(model.factor_spread("a:b"))] *= spread
    coordinates = rng.normal(0.0, 1.0, (DRAWS, len(model.latent.treatments.coordinates)))   # read by no main effect
    return Posterior(data=data, model=model, sampling=SAMPLING, digest="d", chains=1, spreads=spreads,
                     effects=effects, coordinates=coordinates, divergences=0)


def _by_item(post: Posterior[str, str], name: str) -> np.ndarray:
    """Each item's effect of factor `name` under every draw, read by its labels."""
    labels, eff = post.effect_draws(name)
    at = {lv: k for k, lv in enumerate(labels)}
    parts = [p.attribute for f in post.data.decomposition.factors if f.name == name for p in f.parts]
    return np.stack([eff[:, at[LEVEL_JOIN.join(r[p] for p in parts)]] for r in post.data.decomposition.levels], axis=1)


def test_over_the_rated_items_it_is_each_level_s_mean_quality_of_those_two_factors() -> None:
    """m_a is the mean of alpha + gamma over the items at a, less their mean over every item; beta is not read."""
    post = _posterior(_data(Raw()), seed=1)
    q = _by_item(post, "a") + _by_item(post, "a:b")
    assert np.max(np.abs(_by_item(post, "b"))) > 0.1
    labels, m = post.main_effect_draws("a", over="b", weighting=RatedItems())
    a_of = np.array([r["a"] for r in post.data.decomposition.levels])
    want = np.stack([q[:, a_of == lv].mean(axis=1) for lv in labels], axis=1) - q.mean(axis=1)[:, None]
    assert labels == ("a0", "a1", "a2")
    assert np.allclose(m, want, atol=1e-12)


def test_under_orthogonal_interactions_it_is_the_factor_s_own_effects_centered() -> None:
    """The interactions average to zero over each level of a among the rated items, so nothing of them is left."""
    post = _posterior(_data(Orthogonal(weights=PER_ITEM)), seed=2)
    labels, alpha = post.effect_draws("a")
    a_of = np.array([r["a"] for r in post.data.decomposition.levels])
    n_at = np.array([np.sum(a_of == lv) for lv in labels])
    assert np.max(np.abs(_by_item(post, "a:b"))) > 0.1
    _, m = post.main_effect_draws("a", over="b", weighting=RatedItems())
    assert np.allclose(m, alpha - (alpha @ n_at / n_at.sum())[:, None], atol=1e-12)


def test_each_cell_weighs_the_grid_equally_an_empty_cell_from_its_prior() -> None:
    """At a:b's spread zero an empty cell holds alpha alone; elsewhere it adds a draw from N(0, sigma^2), which the
    seed fixes."""
    data = _data(Raw())
    flat = _posterior(data, seed=3, spread=0.0)
    alpha = flat.effect_draws("a")[1]
    labels, gamma = flat.effect_draws("a:b")
    cell = np.zeros((DRAWS, 3, 3))
    for k, lv in enumerate(labels):
        i, j = (int(x[1]) for x in lv.split(LEVEL_JOIN))
        cell[:, i, j] = gamma[:, k]
    c = alpha[:, :, None] + cell
    want = c.mean(axis=2) - c.mean(axis=(1, 2))[:, None]
    assert np.allclose(flat.main_effect_draws("a", over="b", weighting=EachCell(seed=0))[1], want, atol=1e-12)

    post = _posterior(data, seed=3)
    one = post.main_effect_draws("a", over="b", weighting=EachCell(seed=0))[1]
    assert np.array_equal(one, post.main_effect_draws("a", over="b", weighting=EachCell(seed=0))[1])
    assert not np.allclose(one, post.main_effect_draws("a", over="b", weighting=EachCell(seed=1))[1])
    assert not np.allclose(one, post.main_effect_draws("a", over="b", weighting=RatedItems())[1])


@pytest.mark.parametrize(("factor", "over", "message"), [
    ("c", "b", "no quality factor 'c'"),
    ("a", "a", "one of 'a''s own attributes"),
    ("a", "c", "no attribute 'c'"),
])
def test_what_names_no_main_effect_is_refused(factor: str, over: str, message: str) -> None:
    post = _posterior(_data(Raw()), seed=4)
    with pytest.raises(ValueError, match=message):
        post.main_effect_draws(factor, over=over, weighting=RatedItems())


def test_each_cell_refuses_a_grid_a_nesting_constrains() -> None:
    """b nested in a: the grid's off-nest cells are no item's, and the rated items still read."""
    nested = [(0, 0), (0, 1), (1, 2), (2, 3), (0, 0), (1, 2), (2, 3), (0, 1)]
    post = _posterior(_data(Raw(), nested, (Nesting(outer="a", inner="b"),)), seed=5)
    with pytest.raises(ValueError, match="'b' is nested in 'a'"):
        post.main_effect_draws("a", over="b", weighting=EachCell(seed=0))
    assert post.main_effect_draws("a", over="b", weighting=RatedItems())[1].shape == (DRAWS, 3)
