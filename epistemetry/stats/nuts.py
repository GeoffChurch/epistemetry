"""The no-U-turn sampler (NUTS), in numpy, for a log density written in Python.

Multinomial NUTS (Betancourt, 2017) with the generalized U-turn criterion (Hoffman & Gelman,
2014), checked at every merged subtree; a diagonal mass matrix adapted in Stan's doubling
windows; and the step size by dual averaging. It knows nothing of the pairwise model: it takes
a function returning a log density and its gradient.

WHY NUMPY. epistemetry has numpy, scipy and threadpoolctl and no other dependency. On
a consumer's store (several thousand effects) this took 47 to 64 s for 4 chains of 1000 + 1000
warmup and draws, against 85 to 88 s for the same model in JAX/NumPyro, whose gather and scatter
are slower on CPU than a sparse matrix-vector product; and it mixed as well (minimum effective
sample size 154 to 183 over 89 spreads, against 86 to 195). Measured 2026-09-28.

`models.jax_nuts` is the same algorithm compiled whole in JAX, for a density JAX traces: panel_fit's posterior, where
this sampler's Python cost ~20 us a gradient over a density that cost less (2026-11-07). The pairwise model stays
here: on a consumer's store (several thousand comparisons, several thousand coordinates, a design of many nonzeros) its numpy
density cost 472 us a gradient, against 880 us for the same density in JAX called from here and 1,875 us inside a
compiled loop, XLA's gather and segment sum on CPU slower than scipy's sparse product (and 1,085 us with the
product's gradient a second sorted segment sum over the transpose); the sampler's own ~20 us is noise there
(2026-11-07, one idle core). NumPyro's NUTS lost there likewise on 2026-09-28.

The criterion is symmetric in the two ends of a trajectory, so a backward extension needs no
special case: the momenta are the physical ones, and a leapfrog step of negative size is the
time-reversed flow.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple, Protocol

import numpy as np

LogpGrad = Callable[[np.ndarray], tuple[float, np.ndarray]]

#: A transition is divergent when its energy error exceeds this (Stan's value).
MAX_ENERGY_ERROR = 1000.0
#: Dual averaging's constants (Hoffman & Gelman 2014, section 3.2; Stan's defaults).
_GAMMA, _T0, _KAPPA = 0.05, 10.0, 0.75


class ChainResult(NamedTuple):
    draws: np.ndarray            #: (draws, dim): the positions after warmup
    step_size: float
    inv_mass: np.ndarray         #: the adapted diagonal of the inverse mass matrix
    divergences: int             #: post-warmup transitions that diverged
    mean_depth: float
    mean_leapfrogs: float
    grad_evals: int


class _Point(NamedTuple):
    """A position with its log density and gradient, which a transition carries together so
    the gradient is never recomputed."""
    q: np.ndarray
    logp: float
    grad: np.ndarray


class _Transition(NamedTuple):
    point: _Point                #: the state selected
    accept: float                #: the mean acceptance statistic over the trajectory
    depth: int                   #: the tree depth reached
    leapfrogs: int               #: the leapfrog steps taken
    divergent: bool


@dataclass(slots=True, kw_only=True)
class _Tree:
    q: np.ndarray                #: the far edge, in the direction built
    p: np.ndarray
    g: np.ndarray
    sample: _Point
    log_w: float
    rho: np.ndarray              #: the sum of the momenta along the trajectory
    p_first: np.ndarray
    p_last: np.ndarray
    turning: bool
    diverging: bool
    n: int
    acc: float


class _Sampler:
    def __init__(self, logp_grad: LogpGrad, dim: int, rng: np.random.Generator,
                 max_depth: int) -> None:
        self.lg, self.rng, self.max_depth = logp_grad, rng, max_depth
        self.inv_mass = np.ones(dim)
        self.eps = 0.1
        self.grad_evals = 0

    def _grad(self, q: np.ndarray) -> tuple[float, np.ndarray]:
        self.grad_evals += 1
        return self.lg(q)

    def _kinetic(self, p: np.ndarray) -> float:
        return 0.5 * float(p @ (self.inv_mass * p))

    def _leaf(self, q: np.ndarray, p: np.ndarray, g: np.ndarray, direction: int,
              h0: float) -> _Tree:
        e = direction * self.eps
        p = p + (0.5 * e) * g
        q = q + (e * self.inv_mass) * p
        lp, g = self._grad(q)
        p = p + (0.5 * e) * g
        h = -lp + self._kinetic(p)
        dh = h - h0 if math.isfinite(h) else math.inf
        return _Tree(q=q, p=p, g=g, sample=_Point(q=q, logp=lp, grad=g),
                     log_w=-dh if math.isfinite(dh) else -math.inf,
                     rho=p, p_first=p, p_last=p, turning=False,
                     diverging=dh > MAX_ENERGY_ERROR, n=1,
                     acc=1.0 if dh <= 0.0 else math.exp(-dh))

    def _turned(self, rho: np.ndarray, p_a: np.ndarray, p_b: np.ndarray) -> bool:
        return (float(p_a @ (self.inv_mass * rho)) <= 0.0
                or float(p_b @ (self.inv_mass * rho)) <= 0.0)

    def _build(self, q: np.ndarray, p: np.ndarray, g: np.ndarray, direction: int, depth: int,
               h0: float) -> _Tree:
        if depth == 0:
            return self._leaf(q, p, g, direction, h0)
        left = self._build(q, p, g, direction, depth - 1, h0)
        if left.diverging or left.turning:
            return left
        right = self._build(left.q, left.p, left.g, direction, depth - 1, h0)
        log_w = float(np.logaddexp(left.log_w, right.log_w))
        rho = left.rho + right.rho
        return _Tree(
            q=right.q, p=right.p, g=right.g,
            sample=right.sample if math.log(self.rng.random()) < right.log_w - log_w
            else left.sample,
            log_w=log_w, rho=rho, p_first=left.p_first, p_last=right.p_last,
            turning=right.turning or self._turned(rho, left.p_first, right.p_last),
            diverging=right.diverging, n=left.n + right.n, acc=left.acc + right.acc)

    def transition(self, at: _Point) -> _Transition:
        q0, g0 = at.q, at.grad
        p0 = self.rng.standard_normal(len(q0)) / np.sqrt(self.inv_mass)
        h0 = -at.logp + self._kinetic(p0)
        fq, fp, fg = q0, p0, g0
        bq, bp, bg = q0, p0, g0
        sel = at
        log_w, rho = 0.0, p0
        n, acc, depth, div = 0, 0.0, 0, False
        while depth < self.max_depth:
            fwd = bool(self.rng.random() < 0.5)
            start = (fq, fp, fg) if fwd else (bq, bp, bg)
            sub = self._build(*start, 1 if fwd else -1, depth, h0)
            n += sub.n
            acc += sub.acc
            if sub.diverging:
                div = True
                break
            if sub.turning:
                break
            if math.log(self.rng.random()) < sub.log_w - log_w:
                sel = sub.sample
            log_w = float(np.logaddexp(log_w, sub.log_w))
            rho = rho + sub.rho
            if fwd:
                fq, fp, fg = sub.q, sub.p, sub.g
            else:
                bq, bp, bg = sub.q, sub.p, sub.g
            depth += 1
            if self._turned(rho, fp, bp):
                break
        return _Transition(point=sel, accept=acc / max(n, 1), depth=depth, leapfrogs=n,
                           divergent=div)

    def find_step(self, at: _Point) -> float:
        """Stan's heuristic: double or halve the step until one leapfrog step's acceptance
        crosses 0.8."""
        eps = 1.0
        self.eps = eps
        q, g = at.q, at.grad
        p = self.rng.standard_normal(len(q)) / np.sqrt(self.inv_mass)
        h0 = -at.logp + self._kinetic(p)
        direction = 1 if self._leaf(q, p, g, 1, h0).acc > 0.8 else -1
        for _ in range(60):
            eps *= 2.0 ** direction
            self.eps = eps
            a = self._leaf(q, p, g, 1, h0).acc
            if (direction == 1 and a <= 0.8) or (direction == -1 and a >= 0.8):
                break
        self.eps = eps
        return eps


class Frozen(NamedTuple):
    """What a `Freeze` hands back: the density in its new coordinates, and the chain's position and warmup's middle
    draws mapped into them."""
    logp_grad: LogpGrad
    at: np.ndarray               #: the chain's position
    draws: np.ndarray            #: (k, dim): the middle windows' draws, in the order given


class Freeze(Protocol):
    """A change of the target's coordinates, made once in warmup and frozen before the first kept draw.

    `run_chain` calls it at the end of warmup's last slow window, with every draw of the slow ("middle") windows, and
    samples the density it returns from then on. Since the mass matrix and the step size were adapted to the old
    coordinates, they adapt again: the inverse mass from the last slow window's draws mapped into the new coordinates,
    then a final slow window of `window` iterations in them (its draws added to those), then the terminal buffer's
    step-size adaptation. So warmup runs `window` iterations longer than `warmup`. Every kept draw is of the frozen
    density, a fixed kernel whose stationary distribution is the target, so what warmup chose is only which valid
    kernel runs (docs/superpowers/specs/2026-11-09-partial-centring.md §2)."""

    @property
    def window(self) -> int:
        """The final slow window's length, after the change."""
        ...

    def __call__(self, draws: np.ndarray, at: np.ndarray) -> Frozen: ...


def _inverse_mass(var: np.ndarray, cnt: int) -> np.ndarray:
    """Stan's regularised estimate of the diagonal inverse mass from `cnt` draws' variances."""
    return (cnt / (cnt + 5.0)) * var + 1e-3 * (5.0 / (cnt + 5.0))


def run_chain(logp_grad: LogpGrad, start: np.ndarray, *, warmup: int, draws: int,
              seed: int | np.random.SeedSequence, target_accept: float, max_depth: int,
              freeze: Freeze | None) -> ChainResult:
    """One chain: `warmup` iterations adapting the step size and the diagonal mass matrix, then
    `draws` kept. Deterministic given `seed`. With a `freeze`, the coordinates change once at the end of the last slow
    window and warmup runs `freeze.window` iterations more (`Freeze`); without one, the run is as it was before
    `Freeze` existed, draw for draw."""
    if warmup < 20:
        raise ValueError(f"windowed adaptation needs at least 20 warmup iterations, got {warmup}")
    if draws < 1:
        raise ValueError(f"draws must be at least 1, got {draws}")
    if not 0.0 < target_accept < 1.0:
        raise ValueError(f"target_accept must lie in (0, 1), got {target_accept}")
    q = np.array(start, dtype=float)
    s = _Sampler(logp_grad, len(q), np.random.default_rng(seed), max_depth)
    lp, g = s._grad(q)
    if not (math.isfinite(lp) and bool(np.all(np.isfinite(g)))):
        raise ValueError("the starting point has a non-finite log density or gradient")
    at = _Point(q=q, logp=lp, grad=g)
    init_buf, term_buf, base = 75, 50, 25
    if init_buf + base + term_buf > warmup:              # Stan's rule for a short warmup
        init_buf, term_buf = int(0.15 * warmup), int(0.1 * warmup)
        base = warmup - init_buf - term_buf
    if freeze is not None and freeze.window < 1:
        raise ValueError(f"the final window after a freeze needs at least one iteration, got {freeze.window}")
    slow_end = warmup - term_buf                         # where the slow windows end, as without a freeze
    total = warmup + (0 if freeze is None else freeze.window)
    win_size, win_end = base, init_buf + base - 1
    win_start = init_buf
    middle: list[np.ndarray] = []
    mean, m2, cnt = np.zeros(len(q)), np.zeros(len(q)), 0
    mu = math.log(10.0 * s.find_step(at))
    h_bar, log_eps_bar, m = 0.0, 0.0, 0
    kept = np.empty((draws, len(q)))
    depths: list[int] = []
    leaps: list[int] = []
    divergences = 0
    for it in range(total + draws):
        t = s.transition(at)
        at = t.point
        if it >= total:
            kept[it - total] = at.q
            depths.append(t.depth)
            leaps.append(t.leapfrogs)
            divergences += int(t.divergent)
            continue
        m += 1
        w = 1.0 / (m + _T0)
        h_bar = (1.0 - w) * h_bar + w * (target_accept - t.accept)
        log_eps = mu - math.sqrt(m) / _GAMMA * h_bar
        eta = m ** -_KAPPA
        log_eps_bar = eta * log_eps + (1.0 - eta) * log_eps_bar
        s.eps = math.exp(log_eps)
        if init_buf <= it < total - term_buf:
            cnt += 1
            delta = at.q - mean
            mean += delta / cnt
            m2 += delta * (at.q - mean)
            if freeze is not None and it < slow_end:
                middle.append(at.q)
        if freeze is not None and it == slow_end - 1:
            frozen = freeze(np.array(middle), at.q)
            s.lg = frozen.logp_grad
            lp, g = s._grad(np.array(frozen.at, dtype=float))
            if not (math.isfinite(lp) and bool(np.all(np.isfinite(g)))):
                raise ValueError("the frozen coordinates give the chain's position a non-finite log density or "
                                 "gradient")
            at = _Point(q=np.array(frozen.at, dtype=float), logp=lp, grad=g)
            last = frozen.draws[win_start - init_buf:]
            cnt = len(last)
            mean = last.mean(axis=0)
            m2 = ((last - mean) ** 2).sum(axis=0)
            s.inv_mass = _inverse_mass(m2 / (cnt - 1), cnt)
            mu = math.log(10.0 * s.find_step(at))
            h_bar, log_eps_bar, m = 0.0, 0.0, 0
        elif freeze is not None and it == total - term_buf - 1:
            s.inv_mass = _inverse_mass(m2 / (cnt - 1), cnt)
            mean[:], m2[:], cnt = 0.0, 0.0, 0
            mu = math.log(10.0 * s.find_step(at))
            h_bar, log_eps_bar, m = 0.0, 0.0, 0
        elif it == win_end and it < slow_end and cnt > 1:
            var = m2 / (cnt - 1)
            s.inv_mass = _inverse_mass(var, cnt)
            mean[:], m2[:], cnt = 0.0, 0.0, 0
            win_start = it + 1
            win_size *= 2
            win_end = it + win_size
            if (warmup - term_buf - 1) < win_end + 2 * win_size:
                win_end = warmup - term_buf - 1
            mu = math.log(10.0 * s.find_step(at))
            h_bar, log_eps_bar, m = 0.0, 0.0, 0
        if it == total - 1:
            s.eps = math.exp(log_eps_bar)
    return ChainResult(draws=kept, step_size=s.eps, inv_mass=s.inv_mass,
                       divergences=divergences, mean_depth=float(np.mean(depths)),
                       mean_leapfrogs=float(np.mean(leaps)), grad_evals=s.grad_evals)
