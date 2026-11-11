"""What one expansion of a Laplace posterior over the hyperparameters costs, exact against central differences
(`lgm.ExactGaussian.restricted_curvature`, `posterior_tangents`).

A simulated campaign's history of realistic size: arms that combine levels of `axes` design axes, each axis's main
effect and every pair of axes' interaction its own spread (the per-pair spreads a decision reads), each arm's own curve
over size shifted by venue, the arm-by-venue interaction, a seed draw Markov in size (which `FoldCheapest` folds into
the noise) and a seed noise floor^2 + peak^2 bump(level). Every hyperparameter is differentiated, the spreads and the
lengths on their logs.

Measured, each against the other on one model and one thread:

- the Hessian of the restricted log-likelihood: `restricted_curvature` once, against central differences of
  `restricted_gradient` (two factorizations per hyperparameter);
- the targets' posterior's mean and covariance Jacobians: `posterior_tangents` once, against central differences of
  `posterior` (two factorizations per hyperparameter);

and the largest disagreement of each, relative to the largest entry. Then what an integral over the hyperparameters
costs per node (`subspace.SubspaceIntegral`): a node's one factorization with the value and the targets' posterior
alone (`posterior_tangents` over no name) against with that posterior's own Jacobians in every linearized coordinate,
which carry the node when the mode drifts (no further solve: the tangents read the two solves the posterior makes);
and one kept round, `integrate` with the mode moved off the subspace, every target measured.

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python \\
        experiments/hyperposterior_cost.py --axes 7 --arms 60 --venues 6 --sizes 4 --seeds 3 --keep 0.7 \\
        --targets 100 --seed 0 --step 1e-5
"""
from __future__ import annotations

import argparse
import itertools
import math
import time
from collections.abc import Mapping

import numpy as np

from epistemetry.models.declarations import (
    AbsentLevel, Categorical, Declarations, Factor, FixedEffect, Flat, Intercept, Observation, Ordered, Part, Raw,
    ShiftedPart, Spread,
)
from epistemetry.models.kernels import Exponential, Identity, Log2, SquaredExponential
from epistemetry.models.hyperposterior import Coordinates, LaplaceHyperposterior, TrustRegion
from epistemetry.models.lgm import Design, ExactGaussian, FoldCheapest
from epistemetry.models.subspace import DecisionSubspace, Results, SubspaceIntegral
from epistemetry.models.likelihoods import VarianceFunction

SIZES = ("2", "4", "8", "16", "32", "64")


def _bump(level: np.ndarray) -> np.ndarray:
    return np.exp(-(level - 0.4) ** 2 / 0.02)


def _variance(theta: Mapping[str, float], covariates: Mapping[str, np.ndarray]) -> np.ndarray:
    return theta["floor"] ** 2 + theta["peak"] ** 2 * _bump(covariates["level"])


def _jacobian(theta: Mapping[str, float], covariates: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {"floor": np.full(len(covariates["level"]), 2 * theta["floor"]),
            "peak": 2 * theta["peak"] * _bump(covariates["level"])}


def model(*, axes: int, arms: int, venues: int, sizes: int, seeds: int, keep: float, targets: int,
          seed: int) -> tuple[ExactGaussian, dict[str, float], np.ndarray]:
    """The simulated history (its responses drawn from the model at `theta`), its theta, and the target units: new
    arm-venue-size cells at the largest size."""
    rng = np.random.default_rng(seed)
    names = [f"ax{i}" for i in range(axes)]
    levels = [("a", "b", "c")[: 2 + (i % 2)] for i in range(axes)]
    combos = list(itertools.product(*levels))
    chosen = [combos[k] for k in rng.choice(len(combos), size=arms + targets, replace=len(combos) < arms + targets)]
    venue = [f"v{k}" for k in range(venues)]
    size = SIZES[:sizes]
    cat = [Categorical(name=n, absent=AbsentLevel()) for n in (*names, "arm", "venue", "seed")]
    shifted_se = ShiftedPart(attribute="size", kernel=SquaredExponential(length="size_length"), by="venue",
                             offsets="shift", prior="shift_sd")
    factors = [Factor(name=n, parts=(Part(attribute=n, kernel=Identity()),), spread=Spread(name=f"main_sd[{n}]"),
                      centering=Raw()) for n in names]
    factors += [Factor(name=f"{a}&{b}", parts=(Part(attribute=a, kernel=Identity()),
                                               Part(attribute=b, kernel=Identity())),
                       spread=Spread(name=f"pair_sd[{a}&{b}]"), centering=Raw())
                for a, b in itertools.combinations(names, 2)]
    factors += [
        Factor(name="arm", parts=(Part(attribute="arm", kernel=Identity()), shifted_se), spread=Spread(name="arm_sd"),
               centering=Raw()),
        Factor(name="venue", parts=(Part(attribute="venue", kernel=Identity()),), spread=Spread(name="venue_sd"),
               centering=Raw()),
        Factor(name="interaction", parts=(Part(attribute="arm", kernel=Identity()),
                                          Part(attribute="venue", kernel=Identity()), shifted_se),
               spread=Spread(name="interaction_sd"), centering=Raw()),
        Factor(name="draw", parts=(Part(attribute="venue", kernel=Identity()), Part(attribute="seed", kernel=Identity()),
                                   Part(attribute="size", kernel=Exponential(length="draw_length"))),
               spread=Spread(name="draw_sd"), centering=Raw())]
    declarations = Declarations(
        attributes=(*cat, Ordered(name="size", coordinate=Log2(), absent=AbsentLevel())), implications=(),
        nestings=(), factors=tuple(factors), fixed=(FixedEffect(name="mean", columns=Intercept(), prior=Flat()),),
        covariates=())
    rows = []
    for k in range(arms):
        arm = {n: lv for n, lv in zip(names, chosen[k], strict=True)} | {"arm": f"arm{k}"}
        rows += [arm | {"venue": v, "size": z, "seed": str(s)} for v in venue for z in size for s in range(seeds)
                 if rng.uniform() < keep]
    history = len(rows)
    for k in range(arms, arms + targets):
        arm = {n: lv for n, lv in zip(names, chosen[k], strict=True)} | {"arm": f"arm{k}"}
        rows.append(arm | {"venue": venue[k % venues], "size": SIZES[sizes], "seed": "0"})
    design = Design.of(declarations, [Observation(levels=r, covariates={}) for r in rows])
    theta = {h: 0.1 for h in design.hyperparameters}
    theta |= {f"main_sd[{n}]": 0.2 for n in names} | {"arm_sd": 0.15, "venue_sd": 0.3, "interaction_sd": 0.05,
                                                      "size_length": 2.0, "draw_sd": 0.03, "draw_length": 1.5,
                                                      "shift_sd": 1.0}
    theta |= {h: float(rng.uniform(0.01, 0.12)) for h in design.hyperparameters if h.startswith("pair_sd")}
    theta |= {o: float(rng.normal(0.0, 0.5)) for o in design.offsets}
    noise_theta = {"floor": 0.01, "peak": 0.03}
    observed = np.arange(history)
    level = rng.uniform(0.0, 0.8, history)
    noise = VarianceFunction(hyperparameters=("floor", "peak"), covariates={"level": level}, function=_variance,
                             jacobian=_jacobian)
    latent = design.covariance(theta)[np.ix_(observed, observed)]
    y = rng.multivariate_normal(np.full(history, 0.4), latent + np.diag(_variance(noise_theta, {"level": level})))
    exact = ExactGaussian.of(design=design, observed=observed, y=y, noise=noise, folding=FoldCheapest(),
                             hyperpriors=())
    return exact, theta | noise_theta, np.arange(history, len(rows))


def _moved(theta: Mapping[str, float], name: str, d: float, log_scale: frozenset[str]) -> dict[str, float]:
    return {**theta, name: theta[name] * math.exp(d) if name in log_scale else theta[name] + d}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("axes", "arms", "venues", "sizes", "seeds", "targets", "seed"):
        ap.add_argument(f"--{name}", type=int, required=True)
    ap.add_argument("--keep", type=float, required=True, help="the share of arm-venue-size-seed runs observed")
    ap.add_argument("--step", type=float, required=True, help="the central differences' step, search coordinates")
    a = ap.parse_args()
    exact, theta, targets = model(axes=a.axes, arms=a.arms, venues=a.venues, sizes=a.sizes, seeds=a.seeds,
                                  keep=a.keep, targets=a.targets, seed=a.seed)
    names = exact.hyperparameters
    log_scale = frozenset(h for h in names if theta[h] > 0 and h not in exact.design.offsets)
    print(f"{len(exact.observed)} observations, {len(exact.representative)} latent cells, folded "
          f"{sorted(exact.folded)} in {len(exact.blocks)} blocks, {len(names)} hyperparameters, {len(targets)} targets")

    t0 = time.perf_counter()
    exact.restricted_gradient(theta)
    one = time.perf_counter() - t0
    t0 = time.perf_counter()
    got = exact.restricted_curvature(theta, names=names, log_scale=log_scale)
    analytic = time.perf_counter() - t0
    t0 = time.perf_counter()
    numeric = np.zeros((len(names), len(names)))
    for j, h in enumerate(names):
        sides = []
        for d in (a.step, -a.step):
            at = _moved(theta, h, d, log_scale)
            g = exact.restricted_gradient(at).gradient
            sides.append(np.array([g[n] * (at[n] if n in log_scale else 1.0) for n in names]))
        numeric[:, j] = (sides[0] - sides[1]) / (2 * a.step)
    differenced = time.perf_counter() - t0
    numeric = (numeric + numeric.T) / 2
    gap = float(np.abs(got.hessian - numeric).max() / np.abs(numeric).max())
    print(f"Hessian: exact {analytic:.1f} s, central differences {differenced:.1f} s ({2 * len(names)} gradients, "
          f"one {one:.2f} s): {differenced / analytic:.1f}x; largest gap {gap:.1e} of the largest entry")

    beta = exact.gls(theta)
    t0 = time.perf_counter()
    tangents = exact.posterior_tangents(theta, beta=beta, targets=targets, names=names, log_scale=log_scale)
    analytic = time.perf_counter() - t0
    t0 = time.perf_counter()
    means, covs = [], []
    for h in names:
        (mu, cu), (md, cd) = (exact.posterior(_moved(theta, h, d, log_scale), beta=beta, targets=targets)
                              for d in (a.step, -a.step))
        means.append((mu - md) / (2 * a.step))
        covs.append((cu - cd) / (2 * a.step))
    differenced = time.perf_counter() - t0
    mean_gap = float(np.abs(tangents.mean_jacobian - np.array(means).T).max() / np.abs(np.array(means)).max())
    cov_gap = float(np.abs(tangents.cov_jacobian - np.array(covs)).max() / np.abs(np.array(covs)).max())
    print(f"Jacobian: exact {analytic:.1f} s, central differences {differenced:.1f} s ({2 * len(names)} posteriors): "
          f"{differenced / analytic:.1f}x; largest gaps {mean_gap:.1e} (mean), {cov_gap:.1e} (covariance)")

    offsets = set(exact.design.offsets)
    lower = {h: theta[h] - 3.0 if h in offsets else theta[h] / 20 for h in names}
    upper = {h: theta[h] + 3.0 if h in offsets else theta[h] * 20 for h in names}
    coordinates = Coordinates.of(exact, lower=lower, upper=upper, log_scale=log_scale)
    linear = coordinates.names[:coordinates.linearized]
    on_log = coordinates.log_scale & frozenset(linear)
    base = coordinates.theta(coordinates.x_of(theta), additive_zero=True)
    t0 = time.perf_counter()
    exact.posterior_tangents(base, beta=beta, targets=targets, names=(), log_scale=frozenset())
    plain = time.perf_counter() - t0
    t0 = time.perf_counter()
    exact.posterior_tangents(base, beta=beta, targets=targets, names=linear, log_scale=on_log)
    carried = time.perf_counter() - t0
    print(f"Per node: value and posterior {plain:.2f} s, with its Jacobians in {len(linear)} coordinates "
          f"{carried:.2f} s ({carried / plain:.1f}x), no further solve")
    posterior = LaplaceHyperposterior(exact, coordinates=coordinates, targets=targets, point=theta,
                                      trust=TrustRegion(drift_sd=3.0, max_refits=5, tolerance=1e-6, max_steps=30,
                                                        max_step=1.0), precision_floor=1e-6)
    mean, cov = posterior.expansion.targets(posterior.expansion.x)
    rng = np.random.default_rng(a.seed)
    results = Results(rows=np.eye(len(targets)), noise=np.eye(len(targets)) * 0.02 ** 2,
                      values=rng.multivariate_normal(mean, cov + np.eye(len(targets)) * 0.02 ** 2))
    mode = posterior.update(rows=results.rows, noise=results.noise, values=results.values)
    subspace = DecisionSubspace.of(posterior, mode, results=results, functionals=np.eye(len(targets)))
    split = subspace.split(subspace.directions[:, :2], outer_share=0.0)
    t0 = time.perf_counter()
    integral = SubspaceIntegral.made(posterior, mode, split=split, outer_points=3, inner_points=1)
    made = time.perf_counter() - t0
    moved = mode._replace(x=mode.x + 0.1 * subspace.directions[:, 2])
    t0 = time.perf_counter()
    integral.integrate(posterior, moved, results=results)
    kept = time.perf_counter() - t0
    print(f"Integral over 2 directions, {len(integral.outer)} nodes: made {made:.1f} s, a kept round {kept * 1e3:.0f} ms "
          f"(mode {'trusted' if mode.trusted else 'untrusted'})")


if __name__ == "__main__":
    main()
