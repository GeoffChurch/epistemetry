"""The spread treatments (step 3's plan, D3; `epistemetry.models.spread_priors`): each log prior's gradient, the joint
division against `epistemetry.stats.shares` and the pairwise model's quality terms, the penalized-complexity and pooled
priors against `epistemetry.ratings.spread_priors`, the mode fit's prior against `ratings.pairwise`'s evidence, and
the draws."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.special import gammaln

from epistemetry.models.spread_priors import (
    JointDivision, PenalizedComplexity, Pooled, Treatment, Treatments, mode_log_prior,
)
from epistemetry.ratings import spread_priors as old
from epistemetry.stats import shares
from epistemetry.stats.records import revive

MODE = 1.0
RATE = 3.0
FLOOR, CAP = 1e-3, 10.0


def _division(k: int) -> JointDivision:
    return JointDivision(total="W", residual="eps", factors=tuple(f"f{j}" for j in range(k)), total_mode=MODE,
                         floor=FLOOR, cap=CAP, start_total=1.0)


def _pc(n: int) -> PenalizedComplexity:
    return PenalizedComplexity(spreads=tuple(f"s{j}" for j in range(n)), rate=RATE, floor=FLOOR, cap=CAP,
                               start_spread=0.1)


def _pooled(n_inst: int) -> Pooled:
    return Pooled(groups=tuple(tuple(f"{term}[{s}]" for s in range(n_inst)) for term in "uvwz"),
                  mean=math.log(0.25), mean_sd=1.5, scale=1.0, start_spread=0.23, start_scale=0.5)


TREATMENTS: list[Treatment] = [_division(0), _division(1), _division(4), _pc(5), _pooled(3),
                               Treatments(treatments=(_division(3), _pc(2), _pooled(2)))]


@pytest.mark.parametrize("t", TREATMENTS, ids=lambda t: type(t).__name__)
def test_the_log_prior_s_gradient_with_the_rest_pulled_back_is_its_derivative(t: Treatment) -> None:
    """d/dx [log_prior(x) + h . log_spreads(x)] for a fixed h, by central differences: the gradient `log_prior`
    returns with g = h is that, the pull-back of the rest's gradient included."""
    rng = np.random.default_rng(0)
    x = 0.4 * rng.standard_normal(len(t.coordinates))
    h = rng.standard_normal(len(t.spreads))

    def f(y: np.ndarray) -> float:
        return t.log_prior(y, np.zeros(len(t.spreads)))[0] + float(h @ t.log_spreads(y))

    _, grad = t.log_prior(x, h)
    step = 1e-6
    fd = np.array([(f(x + step * e) - f(x - step * e)) / (2 * step) for e in np.eye(len(x))])
    assert np.allclose(grad, fd, rtol=1e-6, atol=1e-6)
    assert len(t.on_log_scale) == len(t.bounds()) == len(t.start()) == len(x)


@pytest.mark.parametrize("k", [0, 1, 4])
def test_the_joint_division_is_the_shares_and_the_pairwise_posterior_s_quality_terms(k: int) -> None:
    """The spreads are `shares.spreads`'; the log prior is the pairwise posterior's terms in log W and the
    coordinates (2 log W - W / mode + `shares.log_prior`) plus the normalisers that model left out."""
    t = _division(k)
    rng = np.random.default_rng(k)
    for _ in range(3):
        x = 0.5 * rng.standard_normal(1 + k)
        res, fac = shares.spreads(x[0], shares.divide(x[1:], k))
        assert np.allclose(np.exp(t.log_spreads(x)), np.concatenate([[res], fac]), rtol=1e-14)
        w = math.exp(x[0])
        want = 2.0 * x[0] - w / MODE + shares.log_prior(x[1:], k) - 2.0 * math.log(MODE)
        if k:
            want += math.log(2.0) + float(gammaln(k))
        assert t.log_prior(x, np.zeros(1 + k))[0] == pytest.approx(want, rel=1e-14, abs=1e-14)


def test_the_mode_fit_s_prior_is_the_pairwise_fit_s_evidence_terms() -> None:
    """`ratings.pairwise._evidence`'s prior terms, log W - W / mode + `shares.log_prior` - rate * sum of the spreads,
    are the joint division's and the penalized-complexity prior's on their own scales, to a constant."""
    k, n = 3, 6
    both = Treatments(treatments=(_division(k), _pc(n)))
    rng = np.random.default_rng(1)
    gaps = []
    for _ in range(4):
        x = 0.5 * rng.standard_normal(1 + k + n)
        old_terms = (x[0] - math.exp(x[0]) / MODE + shares.log_prior(x[1:1 + k], k)
                     - RATE * float(np.sum(np.exp(x[1 + k:]))))
        gaps.append(mode_log_prior(both, x, np.zeros(1 + k + n))[0] - old_terms)
    assert np.ptp(gaps) < 1e-12


def test_penalized_complexity_is_the_ratings_prior() -> None:
    n_inst = 3
    t = PenalizedComplexity(spreads=tuple(f"{term}[{s}]" for term in "uvwz" for s in range(n_inst)), rate=RATE,
                            floor=FLOOR, cap=CAP, start_spread=0.1)
    o = old.PenalizedComplexity(rate=RATE)
    rng = np.random.default_rng(2)
    u = rng.standard_normal(4 * n_inst)
    g = rng.standard_normal((4, n_inst))
    lp_old, g_old = o.logp_grad(u, n_inst, g)
    lp_new, g_new = t.log_prior(u, g.ravel())
    assert lp_new == lp_old
    assert np.array_equal(g_new, g_old)
    assert np.array_equal(np.exp(t.log_spreads(u)), o.spreads(u, n_inst).ravel())


def test_pooled_is_the_ratings_prior_to_its_normalisers() -> None:
    """The same density up to a constant, and the same gradient, under the coordinates' reordering (the ratings prior
    holds every mean, then every scale, then the eps; this one each group's in turn)."""
    n_inst = 3
    t, o = _pooled(n_inst), old.Pooled(mean=math.log(0.25), mean_sd=1.5, scale=1.0)
    rng = np.random.default_rng(3)
    order = np.concatenate([[k, 4 + k, *(8 + k * n_inst + np.arange(n_inst))] for k in range(4)])
    gaps = []
    for _ in range(3):
        u = rng.standard_normal(8 + 4 * n_inst)
        g = rng.standard_normal((4, n_inst))
        lp_old, g_old = o.logp_grad(u, n_inst, g)
        lp_new, g_new = t.log_prior(u[order], g.ravel())
        assert np.allclose(g_new, g_old[order], rtol=1e-14, atol=1e-14)
        assert np.allclose(np.exp(t.log_spreads(u[order])), o.spreads(u, n_inst).ravel(), rtol=1e-14)
        gaps.append(lp_new - lp_old)
    assert np.ptp(gaps) < 1e-12


def test_the_draws_have_the_prior_s_moments() -> None:
    rng = np.random.default_rng(4)
    n = 200_000
    d = _division(3).sample(rng, n)
    w = np.sqrt(np.sum(d ** 2, axis=1))                          # W, Gamma(2) with mode MODE: mean 2 MODE
    assert w.mean() == pytest.approx(2.0 * MODE, rel=0.01)
    rho = d[:, 0] ** 2 / w ** 2                                  # Beta(2, 1): mean 2/3
    assert rho.mean() == pytest.approx(2.0 / 3.0, abs=0.005)
    assert _pc(2).sample(rng, n).mean() == pytest.approx(1.0 / RATE, rel=0.01)
    logs = np.log(_pooled(2).sample(rng, n))                     # log sigma's mean is the population mean's
    assert logs.mean() == pytest.approx(math.log(0.25), abs=0.03)


def test_restricted_to_the_spreads_a_design_reads() -> None:
    t = Treatments(treatments=(_division(3), _pc(3), _pooled(2)))
    used = {"eps", "f0", "f2", "s1", "u[0]", "v[0]", "v[1]"}
    r = t.over(used)
    assert r.spreads == ("eps", "f0", "f2", "s1", "u[0]", "v[0]", "v[1]")
    assert len(r.coordinates) == 3 + 1 + (3 + 4)
    with pytest.raises(ValueError, match="residual"):
        _division(2).over({"f0", "f1"})


def test_every_declared_spread_is_claimed_once() -> None:
    with pytest.raises(ValueError, match="twice"):
        Treatments(treatments=(_pc(2), _pc(3)))
    t = Treatments(treatments=(_division(1), _pc(1)))
    t.claim({"eps", "f0", "s0"})
    with pytest.raises(ValueError, match=r"unclaimed \['extra'\]"):
        t.claim({"eps", "f0", "s0", "extra"})
    with pytest.raises(ValueError, match=r"not declared \['s0'\]"):
        t.claim({"eps", "f0"})


def test_refusals() -> None:
    with pytest.raises(ValueError, match="floor"):
        PenalizedComplexity(spreads=("a",), rate=1.0, floor=1.0, cap=0.5, start_spread=0.7)
    with pytest.raises(ValueError, match="start"):
        JointDivision(total="W", residual="e", factors=(), total_mode=1.0, floor=0.1, cap=1.0, start_total=2.0)
    with pytest.raises(ValueError, match="twice"):
        JointDivision(total="W", residual="e", factors=("e",), total_mode=1.0, floor=0.1, cap=1.0, start_total=0.5)


def test_records_revive() -> None:
    t = Treatments(treatments=(_division(2), _pc(2), _pooled(2)))
    assert revive(t.record()) == t
