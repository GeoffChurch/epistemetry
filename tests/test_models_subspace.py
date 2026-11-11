"""The decision's subspace of the hyperparameters and the integral over it (`subspace.DecisionSubspace`,
`SubspaceIntegral`), on `test_models_hyperposterior`'s history, and the belief over measurements a posterior has not
absorbed (`LinearGaussian.absorbed`).

Checked: the conditioned posterior's exact tangents and the Fisher information against differences; the directions'
length and order, the selection, the KL share and the split; and the integral against the exact integrand's line
integral by a fine trapezoid (log p(x | H) and the targets' posterior from the model itself, not the expansion), along
an outer direction and along an inner one, with no direction (the mode plugged in), after the mode drifts, and with
nodes outside the box."""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from epistemetry.models.hyperposterior import LaplaceHyperposterior, Mode, TrustRegion
from epistemetry.models.subspace import (
    DecisionSubspace, ExpansionTangents, Integrated, NodeCarry, OwnTangents, Results, Split, SubspaceIntegral,
    conditioned, conditioned_tangents, hermite,
)
from epistemetry.stats.belief import LinearGaussian
from tests.test_models_hyperposterior import TRUST, _posterior, _results


OWN = OwnTangents()
CARRIES = [OwnTangents(), ExpansionTangents()]


def _setup(shift: float = 1.0) -> tuple[LaplaceHyperposterior, Mode, Results, np.ndarray]:
    post = _posterior(TrustRegion(drift_sd=50.0, max_refits=0, tolerance=1e-8, max_steps=50, max_step=1.0))
    rows, noise, values = _results(post, shift=shift)
    rows, noise, values = rows[:3], noise[:3, :3], values[:3]          # the targets on v1 measured, v3's not
    mode = post.update(rows=rows, noise=noise, values=values)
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


def test_the_selection_the_kl_share_and_the_split() -> None:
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
    chosen = sub.directions[:, :4]
    split = sub.split(chosen, outer_share=0.1)
    both = np.concatenate([split.outer, split.inner], axis=1)
    precision = np.linalg.inv(sub.covariance)
    assert np.allclose(both.T @ precision @ both, np.eye(4), atol=1e-8)        # the rule's standard normal kept
    assert np.linalg.matrix_rank(np.concatenate([both, chosen], axis=1), tol=1e-8) == 4
    assert np.all(split.inner[:post.coordinates.linearized] == 0.0)
    with pytest.raises(ValueError):
        sub.split(chosen, outer_share=1.0)


def _brute(post: LaplaceHyperposterior, mode: Mode, results: Results, direction: np.ndarray) -> tuple[np.ndarray,
                                                                                                     np.ndarray]:
    """The targets' posterior given H and T integrated along mode.x + t direction by a fine trapezoid in t, every
    term from the model itself: log p(x | H) its restricted log-likelihood and prior, the targets' posterior its own."""
    c, e, model = post.coordinates, post.expansion, post.model
    ts = np.linspace(-7.0, 7.0, 561)
    log_w, means, covs = [], [], []
    for t in ts:
        x = mode.x + t * direction
        if not c.inside(x):
            continue
        theta = c.theta(x, additive_zero=False)
        mean, cov = model.posterior(theta, beta=e.beta, targets=post.targets)
        rows, noise, values = results
        s = rows @ cov @ rows.T + noise
        r = values - rows @ mean
        log_density = -0.5 * (r @ np.linalg.solve(s, r) + np.linalg.slogdet(s)[1] + len(r) * math.log(2 * math.pi))
        gain = np.linalg.solve(s, rows @ cov).T
        log_w.append(model.restricted(theta) + post.log_prior(x) + log_density)
        means.append(mean + gain @ r)
        covs.append(cov - gain @ rows @ cov)
    w = np.exp(np.array(log_w) - max(log_w))
    w /= w.sum()
    m = np.einsum("j,jt->t", w, np.array(means))
    second = np.einsum("j,jtu->tu", w, np.array(covs) + np.einsum("jt,ju->jtu", means, means))
    return m, second - np.outer(m, m)


@pytest.mark.parametrize("carry", CARRIES, ids=lambda c: type(c).__name__)
def test_with_no_direction_the_integral_is_the_exact_posterior_at_the_mode(carry: NodeCarry) -> None:
    post, mode, results, _ = _setup()
    none = np.zeros((len(mode.x), 0))
    integral = SubspaceIntegral.made(post, mode, split=Split(outer=none, inner=none), outer_points=5, inner_points=5,
                                     carry=carry)
    got = integral.integrate(post, mode, results=results)
    assert isinstance(got, Integrated) and got.nodes == 1 and got.node_ess == pytest.approx(1.0)
    c, e = post.coordinates, post.expansion
    mean, cov = post.model.posterior(c.theta(mode.x, additive_zero=False), beta=e.beta, targets=post.targets)
    rows, noise, values = results
    gain = np.linalg.solve(rows @ cov @ rows.T + noise, rows @ cov).T
    assert np.allclose(got.mean, mean + gain @ (values - rows @ mean), atol=1e-10)
    assert np.allclose(got.cov, cov - gain @ rows @ cov, atol=1e-10)
    assert np.allclose(got.hyperparameter_mean, mode.x) and np.allclose(got.hyperparameter_sd, 0.0, atol=1e-6)


@pytest.mark.parametrize("carry", CARRIES, ids=lambda c: type(c).__name__)
def test_along_an_outer_direction_the_integral_is_the_exact_line_integral(carry: NodeCarry) -> None:
    """With no drift a node's carry is not read: either carry gives the line integral."""
    post, mode, results, w = _setup()
    sub = DecisionSubspace.of(post, mode, results=results, functionals=w)
    split = sub.split(sub.directions[:, :1], outer_share=0.0)
    assert split.outer.shape[1] == 1
    got = SubspaceIntegral.made(post, mode, split=split, outer_points=12, inner_points=1, carry=carry).integrate(
        post, mode, results=results)
    mean, cov = _brute(post, mode, results, split.outer[:, 0])
    assert np.abs(got.mean - mean).max() < 1e-3 * np.abs(mean).max()
    assert np.abs(got.cov - cov).max() < 1e-3 * np.abs(cov).max()
    assert got.node_ess > 0 and got.hyperparameter_sd.max() > 0


def test_along_an_inner_direction_the_integral_is_the_exact_line_integral() -> None:
    """Along the additive spread alone: every node one conditioning, batched."""
    post, mode, results, _ = _setup()
    c = post.coordinates
    a = c.names.index("fresh_sd")
    direction = np.zeros(len(mode.x))
    direction[a] = math.sqrt(mode.covariance[a, a])
    none = np.zeros((len(mode.x), 0))
    got = SubspaceIntegral.made(post, mode, split=Split(outer=none, inner=direction[:, None]), outer_points=1,
                                inner_points=16, carry=OWN).integrate(post, mode, results=results)
    mean, cov = _brute(post, mode, results, direction)
    assert np.abs(got.mean - mean).max() < 1e-4 * np.abs(mean).max()
    assert np.abs(got.cov - cov).max() < 1e-4 * np.abs(cov).max()


def test_a_kept_node_s_posterior_is_the_exact_one_there_to_first_order() -> None:
    """Under `OwnTangents` a node moved by h carries the targets' posterior by its own Jacobians: off the exact
    posterior at the moved point by O(h^2), so halving h quarters the gap. Under `ExpansionTangents` the node holds
    the expansion's Jacobians themselves, none of its own computed."""
    post, mode, results, w = _setup()
    c = post.coordinates
    sub = DecisionSubspace.of(post, mode, results=results, functionals=w)
    integral = SubspaceIntegral.made(post, mode, split=sub.split(sub.directions[:, :1], outer_share=0.0),
                                     outer_points=4, inner_points=1, carry=OWN)
    node = integral.outer[-1]
    off = sub.directions[:, 2]
    gaps = []
    for h in (0.02, 0.04):
        mean, cov = node.carried(h * off[:c.linearized])
        want_mean, want_cov = post.model.posterior(c.theta(node.x + h * off, additive_zero=True),
                                                   beta=post.expansion.beta, targets=post.targets)
        gaps.append(max(np.abs(mean - want_mean).max(), np.abs(cov - want_cov).max()))
    assert gaps[1] / gaps[0] == pytest.approx(4.0, rel=0.15)
    assert node.carried(np.zeros(c.linearized))[0] is node.mean
    cheap = SubspaceIntegral.made(post, mode, split=integral.split, outer_points=4, inner_points=1,
                                  carry=ExpansionTangents())
    assert all(o.mean_jacobian is post.expansion.mean_jacobian and o.cov_jacobian is post.expansion.cov_jacobian
               for o in cheap.outer)
    assert all(np.array_equal(a.mean, b.mean) and a.log_history == b.log_history
               for a, b in zip(cheap.outer, integral.outer, strict=True))


@pytest.mark.parametrize("carry, mean_share, cov_share", [(OwnTangents(), 0.05, 0.1),
                                                             (ExpansionTangents(), 0.15, 0.1)],
                         ids=["own", "expansion"])
def test_kept_nodes_carry_most_of_the_mode_s_drift(carry: NodeCarry, mean_share: float, cov_share: float) -> None:
    """Nodes made at one mode and read at a mode moved off their subspace give most of the move that nodes made there
    give: each node's posterior carried by its `NodeCarry`'s Jacobians, log p(x | H) by the expansion's quadratic.
    Measured at the build (2026-11-11) along the leading direction off the subspace, a move of 0.1 sd: 0.98 of the
    mean's move and 0.96 of the covariance's by the nodes' own Jacobians, 0.91 and 0.97 by the expansion's; what is
    left is held under `mean_share` and `cov_share` of the move."""
    post, mode, results, w = _setup()
    post.expansion = post.expanded(mode.x)
    sub = DecisionSubspace.of(post, mode, results=results, functionals=w)
    split = sub.split(sub.directions[:, :1], outer_share=0.0)
    kept = SubspaceIntegral.made(post, mode, split=split, outer_points=6, inner_points=1, carry=carry)
    before = kept.integrate(post, mode, results=results)
    moved = mode._replace(x=mode.x + 0.1 * sub.directions[:, 1])
    fresh = SubspaceIntegral.made(post, moved, split=split, outer_points=6, inner_points=1, carry=OWN).integrate(
        post, moved, results=results)
    carried = kept.integrate(post, moved, results=results)
    assert np.abs(carried.mean - fresh.mean).max() < mean_share * np.abs(fresh.mean - before.mean).max()
    assert np.abs(carried.cov - fresh.cov).max() < cov_share * np.abs(fresh.cov - before.cov).max()


def test_a_node_outside_the_box_is_not_computed_and_serves_says_when_to_remake() -> None:
    post, mode, results, w = _setup()
    sub = DecisionSubspace.of(post, mode, results=results, functionals=w)
    split = sub.split(sub.directions[:, :1], outer_share=0.0)
    wide = SubspaceIntegral.made(post, mode, split=Split(outer=split.outer * 40.0, inner=split.inner), outer_points=9,
                                 inner_points=1, carry=OWN)
    assert 0 < len(wide.outer) < 9 and all(post.coordinates.inside(o.x) for o in wide.outer)
    integral = SubspaceIntegral.made(post, mode, split=split, outer_points=6, inner_points=1, carry=OWN)
    got = integral.integrate(post, mode, results=results)
    common = dict(integrated=got, dims=1, efficiency_floor=0.0)
    assert integral.serves(sub, expansion=post.expansion, containment=0.99, **common)
    assert not integral.serves(sub, expansion=post.expanded(mode.x + 0.01), containment=0.99, **common)
    lower = SubspaceIntegral.made(post, mode, split=sub.split(sub.directions[:, 3:4], outer_share=0.0),
                                  outer_points=3, inner_points=1, carry=OWN)
    assert not lower.serves(sub, expansion=post.expansion, containment=0.5, **common)
    assert not integral.serves(sub, expansion=post.expansion, containment=0.0, integrated=got, dims=1,
                               efficiency_floor=1.01 * got.node_ess / got.rule_ess)


def test_the_rule_is_a_standard_normal_s() -> None:
    nodes, weights = hermite(4, 2)
    assert nodes.shape == (16, 2) and weights.sum() == pytest.approx(1.0)
    assert np.allclose(weights @ nodes, 0.0) and np.allclose((weights[:, None] * nodes).T @ nodes, np.eye(2))
    assert weights @ nodes[:, 0] ** 6 == pytest.approx(15.0)                  # exact to degree 7
    assert hermite(3, 0)[0].shape == (1, 0)
    with pytest.raises(ValueError):
        hermite(0, 1)


def test_an_absorbed_belief_reads_the_rest_as_the_full_one_does() -> None:
    """A posterior given the present measurements, absorbed: taking another then gives the units the posterior the
    full belief gives with both, its constant unit at 1 with no variance."""
    rng = np.random.default_rng(2)
    n, m = 3, 4
    a = rng.normal(size=(n, n))
    noise_root = rng.normal(size=(m, m))
    belief = LinearGaussian(prior_mean=rng.normal(size=n), prior_cov=a @ a.T + np.eye(n), rows=rng.normal(size=(m, n)),
                            values=rng.normal(size=m), noise_cov=noise_root @ noise_root.T + np.eye(m),
                            present=np.array([True, True, False, False]), predecessor=np.full(m, -1))
    given = belief.posterior()
    absorbed = belief.absorbed(mean=given.mean, cov=given.cov)
    assert np.allclose(absorbed.posterior().mean[:n], given.mean) and absorbed.posterior().mean[n] == 1.0
    both = np.array([True, True, True, False])
    want = dataclasses.replace(belief, present=both).posterior()
    got = dataclasses.replace(absorbed, present=both).posterior()
    assert np.allclose(got.mean[:n], want.mean) and np.allclose(got.cov[:n, :n], want.cov)
    assert got.cov[n, n] == 0.0
    with pytest.raises(ValueError, match="units"):
        belief.absorbed(mean=given.mean[:2], cov=given.cov)
