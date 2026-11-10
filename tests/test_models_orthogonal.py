"""Orthogonal joint factors (E10, amended 2026-11-05; the step-5 plan's task 7a and 7b): a factor's effects average
to zero over each constituent's levels under the stated weights, in the covariance, the exact Gaussian Strategy, the
Laplace fit and the posterior's draws; Pi is the ANOVA's on a balanced grid; a factor adding nothing beyond its parts
is left out; merging needs equal Pi; and everything an orthogonal factor cannot read is refused."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from epistemetry.models.declarations import (
    AbsentLevel, Categorical, Declarations, Factor, GroupedSpread, Loading, Observation, Ordered, Orthogonal, Part,
    PerDistinct, PerRow, PowerScale, Raw, ScaledSpread, ShiftedPart, Spread,
)
from epistemetry.models.kernels import Identity, Log2, SquaredExponential
from epistemetry.models.laplace import EliminateSmallBlocks, LatentModel, Newton
from epistemetry.models.lgm import CarryAll, CompiledFactor, Design, ExactGaussian
from epistemetry.models.likelihoods import KnownVariance
from epistemetry.models.posterior import NonCentered, Sampling
from epistemetry.models.posterior import sample as sample_latent
from epistemetry.ratings.pairwise import (
    PER_ITEM, BradleyTerry, Comparison, ComparisonData, Decomposition, InstrumentDecomposition, QualityFactor, fit,
)
from tests.pairwise_sim import FITTING, PRIORS


def cat(name: str) -> Categorical:
    return Categorical(name=name, absent=AbsentLevel())


def part(name: str) -> Part:
    return Part(attribute=name, kernel=Identity())


def main(name: str) -> Factor:
    return Factor(name=name, parts=(part(name),), spread=Spread(name=f"{name}_sd"), centering=Raw())


def joint(name: str, *names: str, centering: Raw | Orthogonal) -> Factor:
    return Factor(name=name, parts=tuple(part(n) for n in names), spread=Spread(name=f"{name}_sd"), centering=centering)


def design(attributes: Sequence[str], factors: Sequence[Factor], rows: Sequence[Mapping[str, str]]) -> Design:
    d = Declarations(attributes=tuple(cat(a) for a in attributes), implications=(), nestings=(),
                     factors=tuple(factors), fixed=(), covariates=())
    return Design.of(d, [Observation(levels=r, covariates={}) for r in rows])


def constraints(f: CompiledFactor, weight: np.ndarray) -> np.ndarray:
    """B^T W over `f`'s levels, B the constant and each proper subset of its parts' indicators (every main factor of
    its parts is declared in these tests), W `weight`."""
    blocks = [np.ones((len(f.levels), 1))]
    for k in range(len(f.parts)):
        held = sorted({lv[k] for lv in f.levels})
        blocks.append(np.array([[float(lv[k] == h) for h in held] for lv in f.levels]))
    return np.asarray((np.hstack(blocks) * weight[:, None]).T)


def per_row(f: CompiledFactor) -> np.ndarray:
    return np.bincount(f.level_of[f.level_of >= 0], minlength=len(f.levels)).astype(np.float64)


def per_distinct(f: CompiledFactor, rows: Sequence[Mapping[str, str]], attribute: str) -> np.ndarray:
    held: list[set[str]] = [set() for _ in f.levels]
    for r, lv in zip(rows, f.level_of.tolist(), strict=True):
        if lv >= 0:
            held[lv].add(r[attribute])
    return np.array([len(h) for h in held], dtype=np.float64)


def unbalanced(seed: int) -> list[dict[str, str]]:
    """Items each at one (a, b) cell, some cells empty, each item read an uneven number of times."""
    rng = np.random.default_rng(seed)
    rows = []
    cells = [(i, j) for i in range(3) for j in range(3) if (i, j) not in {(0, 2), (2, 0)}]
    for t in range(20):
        i, j = cells[t % len(cells)] if t < len(cells) else cells[int(rng.integers(len(cells)))]
        rows += [{"item": f"t{t}", "a": f"a{i}", "b": f"b{j}"}] * int(rng.integers(1, 5))
    return rows


# -- 7a: the design ---------------------------------------------------------------------------------------------------

def test_on_a_balanced_grid_pi_is_the_anova_s() -> None:
    """Every cell twice: the joint factor's Pi is the Kronecker product of the centering matrices I - J/n, and a main
    factor declared orthogonal is centered over the constant alone."""
    rows = [{"a": f"a{i}", "b": f"b{j}"} for i in range(3) for j in range(4) for _ in range(2)]
    d = design(("a", "b"), (main("a"), main("b"), joint("a:b", "a", "b", centering=Orthogonal(weights=PerRow()))), rows)

    def centering(n: int) -> np.ndarray:
        return np.eye(n) - np.ones((n, n)) / n

    ab = d.factor("a:b")
    assert ab.levels == tuple((f"a{i}", f"b{j}") for i in range(3) for j in range(4))
    assert ab.projection is not None
    assert np.allclose(ab.projection.projector, np.kron(centering(3), centering(4)), rtol=0, atol=1e-12)
    assert ab.projection.gain == pytest.approx(12 / 6)          # each level's weight 1/12, rank (3-1)(4-1)
    alone = design(("a", "b"), (joint("a", "a", centering=Orthogonal(weights=PerRow())),), rows).factor("a")
    assert alone.projection is not None
    assert np.allclose(alone.projection.projector, centering(3), rtol=0, atol=1e-12)


def test_the_covariance_averages_to_zero_over_each_constituent() -> None:
    """Unbalanced, with empty cells: under per-row weights the summed effect over the units at any level of a, of b,
    or over all of them has variance 0 in `Design.covariance`; under per-item weights B^T W Pi = 0 with W each
    level's distinct items. Pi is a projector of the rank the constraints leave."""
    rows = unbalanced(0)
    for weights in (PerRow(), PerDistinct(attribute="item")):
        d = design(("item", "a", "b"), (main("a"), main("b"), joint("a:b", "a", "b", centering=Orthogonal(weights=weights))),
                   rows)
        ab = d.factor("a:b")
        assert ab.projection is not None
        pi = ab.projection.projector
        w = per_row(ab) if isinstance(weights, PerRow) else per_distinct(ab, rows, "item")
        bw = constraints(ab, w)
        assert np.allclose(bw @ pi, 0.0, atol=1e-12)
        assert np.allclose(pi, pi.T, atol=1e-14) and np.allclose(pi @ pi, pi, atol=1e-12)
        assert round(float(np.trace(pi))) == len(ab.levels) - np.linalg.matrix_rank(bw) > 0
        # sigma^2 is the effects' expected weighted variance: tr(W K) = 1, W the weights normalized
        assert (w / w.sum()) @ np.diag(ab.projection.correlation) == pytest.approx(1.0, abs=1e-12)
    cov = design(("item", "a", "b"), (main("a"), main("b"), joint("a:b", "a", "b", centering=Orthogonal(weights=PerRow()))),
                 rows).covariance({"a_sd": 0.0, "b_sd": 0.0, "a:b_sd": 1.3})
    assert np.trace(cov) > 1.0
    for attribute in ("a", "b"):
        for level in sorted({r[attribute] for r in rows}):
            v = np.array([float(r[attribute] == level) for r in rows])
            assert v @ cov @ v == pytest.approx(0.0, abs=1e-10)
    assert np.ones(len(rows)) @ cov @ np.ones(len(rows)) == pytest.approx(0.0, abs=1e-10)


def test_a_factor_adding_nothing_beyond_its_parts_is_left_out() -> None:
    """b nested in a: each a:b cell is one b level, so b's indicators span every direction and Pi has rank 0. Raw, the
    same factor is b's partition and merges into it."""
    rows = [{"a": a, "b": b} for a, b in (("a0", "b0"), ("a0", "b1"), ("a1", "b2"), ("a1", "b3"))] * 2
    orthogonal = design(("a", "b"), (main("a"), main("b"), joint("a:b", "a", "b", centering=Orthogonal(weights=PerRow()))),
                        rows)
    assert orthogonal.left_out == ("a:b",)
    assert orthogonal.structure.factors == (("a",), ("b",))
    with pytest.raises(ValueError, match="separates nothing"):
        orthogonal.factor("a:b")
    raw = design(("a", "b"), (main("a"), main("b"), joint("a:b", "a", "b", centering=Raw())), rows)
    assert raw.left_out == () and raw.structure.factors == (("a",), ("b", "a:b"))


def test_factors_merge_only_at_equal_pi() -> None:
    """Two orthogonal factors of one tuple and weighting merge; another weighting gives another Pi here (items read
    unevenly), and a raw factor of the tuple has none: each stays apart."""
    rows = unbalanced(1)
    per_item = Orthogonal(weights=PerDistinct(attribute="item"))
    d = design(("item", "a", "b"), (main("a"), main("b"),
                                    joint("a:b", "a", "b", centering=Orthogonal(weights=PerRow())),
                                    joint("a:b again", "a", "b", centering=Orthogonal(weights=PerRow())),
                                    joint("a:b per item", "a", "b", centering=per_item),
                                    joint("a:b raw", "a", "b", centering=Raw())), rows)
    assert d.structure.factors == (("a",), ("b",), ("a:b", "a:b again"), ("a:b per item",), ("a:b raw",))
    by_row, by_item = d.factor("a:b").projection, d.factor("a:b per item").projection
    assert by_row is not None and by_item is not None
    assert not np.allclose(by_row.correlation, by_item.correlation, atol=1e-6)


def test_what_an_orthogonal_factor_cannot_read_is_refused() -> None:
    orthogonal = Orthogonal(weights=PerRow())
    with pytest.raises(ValueError, match="'f' is orthogonal, and shifts"):
        Factor(name="f", parts=(part("a"), ShiftedPart(attribute="size", kernel=Identity(), by="a", offsets="o",
                                                       prior="o_sd")),
               spread=Spread(name="s"), centering=orthogonal)
    with pytest.raises(ValueError, match="'f' is orthogonal, and places a kernel other than Identity on"):
        Factor(name="f", parts=(part("a"), Part(attribute="size", kernel=SquaredExponential(length="l"))),
               spread=Spread(name="s"), centering=orthogonal)
    for spread in (GroupedSpread(by="a", names=(("a0", "s0"),)), Loading(by="a", names=(("a0", "s0"),)),
                   ScaledSpread(spread=Spread(name="s"), scale=PowerScale(attribute="size", exponent="g", at=0.0))):
        with pytest.raises(ValueError, match=f"'f' is orthogonal, and its spread is a {type(spread).__name__}"):
            Factor(name="f", parts=(part("a"),), spread=spread, centering=orthogonal)
    ordered = Ordered(name="size", coordinate=Log2(), absent=AbsentLevel())
    with pytest.raises(ValueError, match="identity kernel is for categorical"):
        Declarations(attributes=(cat("a"), ordered), implications=(), nestings=(),
                     factors=(joint("f", "a", "size", centering=orthogonal),), fixed=(), covariates=())
    with pytest.raises(ValueError, match="'f''s weights names 'item', which is not a declared attribute"):
        Declarations(attributes=(cat("a"), cat("b")), implications=(), nestings=(),
                     factors=(joint("f", "a", "b", centering=Orthogonal(weights=PerDistinct(attribute="item"))),),
                     fixed=(), covariates=())
    with pytest.raises(ValueError, match="factor 'f': a level is weighed per distinct 'item'"):
        design(("item", "a", "b"), (joint("f", "a", "b", centering=Orthogonal(weights=PerDistinct(attribute="item"))),),
               [{"item": "t0", "a": "a0", "b": "b0"}, {"a": "a1", "b": "b0"}])


@dataclass(frozen=True, kw_only=True)
class FoldThese:
    """Folds the factors named."""

    names: frozenset[str]

    def folded(self, factors: Sequence[CompiledFactor], observed: np.ndarray) -> frozenset[str]:
        return self.names


@pytest.mark.parametrize("folding", [CarryAll(), FoldThese(names=frozenset({"a:b"}))], ids=["carried", "folded"])
def test_the_exact_gaussian_reads_pi(folding: CarryAll | FoldThese) -> None:
    """The exact Strategy's log-likelihood is the dense multivariate normal's over `Design.covariance`, the
    orthogonal factor carried as latent cells (Pi relates cells at unequal levels, `_cell_pairs`) or folded into the
    noise (its blocks Pi's components)."""
    rows = [{k: v for k, v in r.items() if k != "item"} | {"seed": str(k)} for k, r in enumerate(unbalanced(2))]
    d = design(("a", "b", "seed"),
               (main("a"), main("b"), joint("a:b", "a", "b", centering=Orthogonal(weights=PerRow())), main("seed")),
               rows)
    theta = {"a_sd": 0.4, "b_sd": 0.3, "a:b_sd": 0.7, "seed_sd": 0.2}
    n = len(rows)
    noise = np.random.default_rng(4).uniform(0.01, 0.05, n)
    y = np.random.default_rng(5).normal(0.0, 1.0, n)
    model = ExactGaussian.of(design=d, observed=np.arange(n), y=y, noise=KnownVariance(values=noise), folding=folding, hyperpriors=())
    assert model.folded == folding.folded(d.factors, np.arange(n))
    want = multivariate_normal(mean=np.zeros(n), cov=d.covariance(theta) + np.diag(noise)).logpdf(y)
    assert model.log_likelihood(theta, beta=np.zeros(0)) == pytest.approx(float(want), rel=1e-10)


# -- 7b: the Laplace fit, the posterior and the pairwise model --------------------------------------------------------

def comparisons_data(seed: int) -> ComparisonData[str, str]:
    """Fifteen items over a 3 x 3 grid with two cells empty, two instruments, items compared unevenly often."""
    rng = np.random.default_rng(seed)
    cells = [(i, j) for i in range(3) for j in range(3) if (i, j) not in {(0, 2), (2, 1)}]
    levels = [{"a": f"a{i}", "b": f"b{j}"} for i, j in (cells + [cells[int(rng.integers(len(cells)))]
                                                             for _ in range(15 - len(cells))])]
    quality = rng.normal(0.0, 1.0, 15)
    cs = []
    for _ in range(260):
        first, second = (int(x) for x in rng.choice(15 if rng.random() < 0.7 else 6, size=2, replace=False))
        won = float(rng.random() < 1.0 / (1.0 + np.exp(-(quality[first] - quality[second]))))
        cs.append(Comparison(instrument=int(rng.integers(2)), first=first, second=second,
                             first_won=won, first_affine=0.0, second_affine=0.0))
    decomposition = Decomposition(
        attributes=(cat("a"), cat("b")), implications=(), nestings=(),
        factors=(QualityFactor(name="a", parts=(part("a"),), centering=Raw()),
                 QualityFactor(name="b", parts=(part("b"),), centering=Raw()),
                 QualityFactor(name="a:b", parts=(part("a"), part("b")), centering=Orthogonal(weights=PER_ITEM))),
        levels=tuple(levels))
    return ComparisonData.of([f"i{t}" for t in range(15)], ["s0", "s1"], cs, decomposition, instrument_decomposition=InstrumentDecomposition.independent(2))


def item_constraints(model: BradleyTerry, data: ComparisonData[str, str]) -> tuple[np.ndarray, np.ndarray]:
    """The a:b factor's latent columns, and B^T W over them with W each level's count of items."""
    latent = model.latent
    k = latent.design.names.index("a:b")
    f = latent.design.factors[k]
    w = np.array([sum(1 for r in data.decomposition.levels if (r["a"], r["b"]) == lv) for lv in f.levels],
                 dtype=np.float64)
    return latent.offsets[k] + np.arange(len(f.levels)), constraints(f, w)


def test_the_fit_s_effects_and_curvature_average_to_zero_over_the_rated_items() -> None:
    """At the mode the a:b effects sum to zero over each level of a, of b and over all items, each item once however
    often it was compared; so does each row of their covariance, whose diagonal and leverages are its own."""
    data = comparisons_data(0)
    f = fit(data, priors=PRIORS, fitting=FITTING)
    cols, bw = item_constraints(f.model, data)
    assert np.max(np.abs(f.theta[cols])) > 1e-3
    assert np.allclose(bw @ f.theta[cols], 0.0, atol=1e-10)
    cov = f.curvature.solve(np.eye(f.model.latent.n))
    assert np.allclose(bw @ cov[cols], 0.0, atol=1e-10)
    assert np.allclose(cov, cov.T, atol=1e-12)
    assert np.allclose(f.curvature.inverse_diagonal, np.diag(cov), rtol=1e-9, atol=1e-12)
    rows = f.model.latent.unit[:7]
    assert np.allclose(f.curvature.leverages(rows), np.einsum("ij,jk,ik->i", rows.toarray(), cov, rows.toarray()),
                       rtol=1e-9, atol=1e-12)


def test_the_posterior_s_draws_average_to_zero_draw_by_draw() -> None:
    data = comparisons_data(1)
    model = BradleyTerry.of(data, PRIORS)
    draws = sample_latent(model.latent, sampling=Sampling(chains=1, warmup=20, draws=6, target_accept=0.8,
                                                          max_depth=5, parametrization=NonCentered()),
                          seed=np.random.SeedSequence(0), parallel=False)
    cols, bw = item_constraints(model, data)
    effects = draws.effects()
    assert effects.shape == (6, model.latent.n) and np.max(np.abs(effects[:, cols])) > 1e-3
    assert np.allclose(effects[:, cols] @ bw.T, 0.0, atol=1e-10)


def test_one_row_per_item_gives_the_comparison_model_s_pi() -> None:
    """`Decomposition._per_item` weighs each item once by construction; the comparison design reads each item at
    every verdict and counts it once under `PER_ITEM`, so the two Pi agree."""
    data = comparisons_data(2)
    per_item = data.decomposition._per_item().factor("a:b")
    compared = BradleyTerry.of(data, PRIORS).latent.design.factor("a:b")
    assert per_item.levels == compared.levels
    assert per_item.projection is not None and compared.projection is not None
    assert np.allclose(per_item.projection.correlation, compared.projection.correlation, rtol=0, atol=1e-12)


def test_the_evidence_s_gradient_is_its_derivative_with_an_orthogonal_factor() -> None:
    """d log Z / d log sigma by central differences, the mode re-found at each point, through J Pi."""
    model: LatentModel = BradleyTerry.of(comparisons_data(3), PRIORS).latent
    assert model.centering.blocks
    newton = Newton(tolerance=1e-20, max_iterations=100)
    blocks = model.blocks(EliminateSmallBlocks(max_block=4))
    log_sigma = np.log(np.random.default_rng(3).uniform(0.3, 1.5, len(model.spreads)))

    def at(ls: np.ndarray) -> tuple[float, np.ndarray]:
        sigma = np.exp(ls)
        return model.evidence(sigma, model.mode(sigma, start=model.zeros(), newton=newton, blocks=blocks))

    _, grad = at(log_sigma)
    step = 1e-5
    fd = np.array([(at(log_sigma + step * e)[0] - at(log_sigma - step * e)[0]) / (2 * step)
                   for e in np.eye(len(log_sigma))])
    assert np.allclose(grad, fd, rtol=1e-5, atol=1e-6)
