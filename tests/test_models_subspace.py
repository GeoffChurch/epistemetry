"""Which directions of the hyperparameters a decision reads (`subspace.DecisionSubspace`), on
`test_models_hyperposterior`'s history.

Checked: the conditioned posterior's exact tangents and the Fisher information against differences; the directions'
length and order; the selection and the KL share; and the results read at their responsibilities under a seed tail."""
from __future__ import annotations

import math

import numpy as np
import pytest

from epistemetry.models.hyperposterior import LaplaceHyperposterior, Mode, TrustRegion
from epistemetry.models.seed_tail import inflated
from epistemetry.models.subspace import DecisionSubspace, Results, conditioned, conditioned_tangents
from tests.test_models_hyperposterior import REFITS, TAIL, _posterior, _results, _with_outlier


def _setup(shift: float = 1.0) -> tuple[LaplaceHyperposterior, Mode, Results, np.ndarray]:
    post = _posterior(TrustRegion(drift_sd=50.0, max_refits=0, tolerance=1e-8, max_steps=50, max_step=1.0))
    rows, noise, values = _results(post, shift=shift)
    rows, noise, values = rows[:3], noise[:3, :3], values[:3]          # the targets on v1 measured, v3's not
    mode = post.update(rows=rows, noise=noise, values=values, responsibilities=np.zeros(3))
    assert mode.trusted
    w = np.array([[1.0, -1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0, -1.0], [0.0, 0.0, 1.0, 0.0, -1.0]])
    return post, mode, Results(rows=rows, noise=noise, values=values), w


def _differences(f, x: np.ndarray, step: float) -> np.ndarray:
    out = []
    for i in range(len(x)):
        e = np.zeros(len(x))
        e[i] = step
        d = [(f(x + s * e) - f(x - s * e)) / (2 * s * step) for s in (1.0, 2.0)]
        out.append((4 * d[0] - d[1]) / 3)
    return np.stack(out, axis=-1)


def test_the_conditioned_tangents_are_their_differences() -> None:
    post, mode, results, _ = _setup()
    e, n = post.expansion, post.coordinates.linearized
    _, dm, dc = conditioned_tangents(e, mode.x, results=results, linearized=n)
    want_m = _differences(lambda z: conditioned(e, z, results=results)[0], mode.x, 1e-4)
    want_c = np.moveaxis(_differences(lambda z: conditioned(e, z, results=results)[1], mode.x, 1e-4), -1, 0)
    assert np.allclose(dm, want_m, rtol=1e-6, atol=1e-9) and np.allclose(dc, want_c, rtol=1e-6, atol=1e-9)


def test_the_fisher_information_and_its_directions() -> None:
    """The Fisher information of the functionals' Gaussian in x is its KL's curvature: twice the KL between the
    functionals at x and at x + h v is h^2 v^T F v to second order. The directions are one posterior sd long and
    independent under it, their scores descending."""
    post, mode, results, w = _setup()
    sub = DecisionSubspace.of(post, mode, results=results, functionals=w)
    e = post.expansion
    m0, c0 = conditioned(e, mode.x, results=results)
    mz, cz = w @ m0, w @ c0 @ w.T
    rng = np.random.default_rng(3)
    inv = np.linalg.inv(cz)

    def quotient(v: np.ndarray, h: float) -> float:
        m1, c1 = conditioned(e, mode.x + h * v, results=results)
        mz1, cz1 = w @ m1, w @ c1 @ w.T
        kl = 0.5 * (np.trace(inv @ cz1) - len(mz) + (mz1 - mz) @ inv @ (mz1 - mz) + np.linalg.slogdet(cz)[1]
                    - np.linalg.slogdet(cz1)[1])
        return 2 * kl / h ** 2

    for v in rng.normal(size=(3, len(mode.x))):                   # the quotient's error is linear in h: extrapolated
        assert 2 * quotient(v, 1e-4) - quotient(v, 2e-4) == pytest.approx(float(v @ sub.fisher @ v), rel=1e-5)
    precision = np.linalg.inv(sub.covariance)
    assert np.allclose(sub.directions.T @ precision @ sub.directions, np.eye(len(mode.x)), atol=1e-8)
    assert np.all(np.diff(sub.scores) <= 0) and sub.scores[0] > 0


def test_the_selection_and_the_kl_share() -> None:
    post, mode, results, w = _setup()
    sub = DecisionSubspace.of(post, mode, results=results, functionals=w)
    assert sub.select(threshold=sub.scores[2] - 1e-12, max_dims=10).shape[1] == 3
    assert sub.select(threshold=0.0, max_dims=2).shape[1] == 2
    assert sub.select(threshold=math.inf, max_dims=5).shape[1] == 0
    top = sub.directions[:, :2]
    assert sub.captured(top, dims=2) == pytest.approx(1.0)
    turn = np.array([[math.cos(0.4), -math.sin(0.4)], [math.sin(0.4), math.cos(0.4)]])
    assert sub.captured(top @ turn, dims=2) == pytest.approx(1.0)               # a rotation within keeps it all
    assert sub.captured(sub.directions[:, 2:4], dims=2) < 0.9
    assert sub.captured(top[:, :0], dims=2) == 0.0 and sub.captured(top, dims=0) == 1.0
    with pytest.raises(ValueError):
        sub.select(threshold=0.0, max_dims=-1)
    with pytest.raises(ValueError):
        sub.captured(top, dims=-1)


def test_under_a_seed_tail_the_results_are_read_at_the_mode_s_responsibilities() -> None:
    """One of the first target's three results 15 noise sds off is called wide: the subspace is the one its noise
    inflated at the mode's responsibilities gives, read on the base component."""
    post = _posterior(REFITS, TAIL)
    given, _ = _with_outlier(post, by=15.0)
    mode = post.update(**given)
    assert mode.responsibilities[2] > 0.99
    rows, noise, values = given["rows"], given["noise"], given["values"]
    w = np.eye(rows.shape[1])[:3]
    sub = DecisionSubspace.of(post, mode, results=Results(rows=rows, noise=noise, values=values), functionals=w)
    read = Results(rows=rows, noise=inflated(noise, TAIL.inflation(mode.responsibilities)), values=values)
    base = DecisionSubspace.of(post, mode._replace(responsibilities=np.zeros(len(values))), results=read,
                               functionals=w)
    raw = DecisionSubspace.of(post, mode._replace(responsibilities=np.zeros(len(values))),
                              results=Results(rows=rows, noise=noise, values=values), functionals=w)
    assert np.allclose(sub.fisher, base.fisher, rtol=1e-12, atol=1e-14)
    assert not np.allclose(sub.fisher, raw.fisher, rtol=1e-3)                  # the outlier's reading matters
    with pytest.raises(ValueError):
        DecisionSubspace.of(post, mode, results=Results(rows=rows[:2], noise=noise[:2, :2], values=values[:2]),
                            functionals=w)
