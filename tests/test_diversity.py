import itertools

import numpy as np
import pytest

from epistemetry.stats.diversity import ConvexProgram, SubsetSearch

PROGRAMS = [ConvexProgram(), SubsetSearch()]


@pytest.mark.parametrize("program", PROGRAMS)
@pytest.mark.parametrize("n", [1, 3, 7])
def test_dissimilar_things_count_fully(program, n):
    d = program.maximize(np.eye(n))
    assert d.effective == pytest.approx(n, rel=1e-9)
    assert d.weights == pytest.approx(np.full(n, 1.0 / n), abs=1e-7)


@pytest.mark.parametrize("program", PROGRAMS)
@pytest.mark.parametrize("s", [0.0, 0.3, 0.7, 1.0])
def test_a_pair_at_similarity_s_counts_two_over_one_plus_s(program, s):
    assert program.maximize(np.array([[1.0, s], [s, 1.0]])).effective == pytest.approx(2 / (1 + s), rel=1e-9)


@pytest.mark.parametrize("program", PROGRAMS)
def test_exact_duplicates_count_once(program):
    blocks = [3, 1, 2]                                       # three distinct things, held 3, 1 and 2 times
    labels = np.repeat(np.arange(3), blocks)
    z = (labels[:, None] == labels[None, :]).astype(float)
    assert program.maximize(z).effective == pytest.approx(3.0, rel=1e-9)


@pytest.mark.parametrize("program", PROGRAMS)
def test_a_third_thing_correlated_with_two_does_not_lower_the_count(program):
    """The case a per-member discount gets wrong: sum_i 1 / sum_j Z_ij reads 1.833 here, below the pair's 2."""
    z = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.5, 0.5, 1.0]])
    assert program.maximize(z).effective == pytest.approx(2.0, rel=1e-9)


def test_adding_a_thing_never_lowers_the_count():
    rng = np.random.default_rng(0)
    for _ in range(40):
        x = rng.normal(size=(6, 30)) + rng.normal(size=(1, 30)) * rng.uniform(0, 2)
        z = np.maximum(np.corrcoef(x), 0.0)                  # clipped: not always positive semidefinite
        whole = SubsetSearch().maximize(z).effective
        for drop in range(6):
            keep = [i for i in range(6) if i != drop]
            assert SubsetSearch().maximize(z[np.ix_(keep, keep)]).effective <= whole + 1e-9


def test_the_two_programs_agree_where_both_apply():
    rng = np.random.default_rng(1)
    for _ in range(30):
        x = rng.normal(size=(5, 40))
        z = np.corrcoef(x) ** 2                              # elementwise square of a correlation: PSD (Schur)
        a, b = ConvexProgram().maximize(z), SubsetSearch().maximize(z)
        assert a.effective == pytest.approx(b.effective, rel=1e-6)


def test_subset_search_is_the_global_optimum_where_the_program_is_not_convex():
    """Against brute force over a fine grid of the simplex, on clipped correlations that are not PSD."""
    rng = np.random.default_rng(2)
    grid = np.array([p for p in itertools.product(np.linspace(0, 1, 201), repeat=2) if sum(p) <= 1])
    grid = np.column_stack([grid, 1 - grid.sum(1)])
    seen_non_psd = 0
    for _ in range(200):
        z = np.eye(3)
        z[np.triu_indices(3, 1)] = rng.uniform(0, 1, 3)
        z = np.maximum(z, z.T)
        if np.linalg.eigvalsh(z).min() >= 0:
            continue
        seen_non_psd += 1
        brute = 1.0 / np.einsum("gi,ij,gj->g", grid, z, grid).min()
        found = SubsetSearch().maximize(z)
        assert found.effective >= brute - 1e-9
        assert found.effective == pytest.approx(1.0 / (found.weights @ z @ found.weights), rel=1e-12)
        assert found.effective == pytest.approx(brute, rel=1e-3)
    assert seen_non_psd >= 20


@pytest.mark.parametrize("program", PROGRAMS)
def test_the_weights_are_a_maximizing_distribution(program):
    z = np.array([[1.0, 0.2, 0.6], [0.2, 1.0, 0.1], [0.6, 0.1, 1.0]])
    d = program.maximize(z)
    assert d.weights.sum() == pytest.approx(1.0) and (d.weights >= 0).all()
    assert d.effective == pytest.approx(1.0 / (d.weights @ z @ d.weights), rel=1e-9)


def test_the_convex_program_refuses_a_similarity_that_is_not_psd():
    z = np.array([[1.0, 0.9, 0.0], [0.9, 1.0, 0.9], [0.0, 0.9, 1.0]])
    assert np.linalg.eigvalsh(z).min() < 0
    with pytest.raises(ValueError, match="positive semidefinite"):
        ConvexProgram().maximize(z)


@pytest.mark.parametrize("bad, match", [
    (np.array([[1.0, -0.1], [-0.1, 1.0]]), "nonnegative"),
    (np.array([[1.0, 0.2], [0.3, 1.0]]), "symmetric"),
    (np.array([[0.0, 0.0], [0.0, 1.0]]), "diagonal"),
    (np.ones((2, 3)), "square"),
])
def test_a_matrix_that_is_not_a_similarity_is_refused(bad, match):
    with pytest.raises(ValueError, match=match):
        SubsetSearch().maximize(bad)
