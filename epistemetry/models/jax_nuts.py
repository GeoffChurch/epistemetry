"""`stats.nuts`'s sampler in JAX: one chain compiled whole, for a log density JAX traces and differentiates.

The same algorithm: multinomial NUTS (Betancourt, 2017) with the generalized U-turn criterion (Hoffman & Gelman,
2014) checked at every merged subtree, a diagonal mass matrix adapted in Stan's doubling windows, and the step size
by dual averaging. Two things differ, neither in what is sampled:

- **The tree is built by iteration**, not recursion (which `lax` control flow cannot express): leaves in order, each
  completed left subtree held on a stack (one slot a level) until its right sibling completes and merges with it, so
  the merges, their U-turn checks and their multinomial selections are the recursion's, in its order. A subtree that
  diverges or turns stops the build; it still merges into each pending left subtree above it, as the recursion's
  returns do, and only the trajectory's statistics are read from it.
- **The random numbers are JAX's** (threefry, from the seed), so a chain's draws are not `stats.nuts`'s for the same
  seed, and the gradient is JAX's autodiff of the log density.

WHY JAX here. `stats.nuts` calls a Python log density each leapfrog step, which costs ~20 us of interpreter a
gradient on top of the density. On panel_fit's coverage panels (6 instruments, 30 items, 4 chains of 1000 + 2000 at
0.95), this took 16.6 us a gradient, against 144 us for `stats.nuts` with the numpy density and 34 us with a
numba-compiled density under it; XLA vectorizes the cells' exp and log, which pip's numba cannot (no SVML). blackjax's
NUTS took 15.8 us a gradient on the same chains, at the same gradients and divergences (none) and a bulk ESS a second
of 40 to 65 against this sampler's 46 to 48: a tie, so this one, which adds no dependency (2026-11-07, one idle
core).

The log density is `logdensity(x, data)`: `logdensity` hashable (a module-level function, or a frozen dataclass of
the static configuration), since the chain is compiled for it; `data` a pytree of arrays, traced, so targets that
differ only in their data (panels of one shape) share one compiled chain. float64 throughout, set for the chain
alone (`jax.enable_x64`), never process-wide.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Hashable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from epistemetry.stats.nuts import _GAMMA, _KAPPA, _T0, MAX_ENERGY_ERROR, ChainResult

#: A log density JAX can trace: (position, data) -> scalar.
LogDensity = Callable[[jax.Array, Any], jax.Array]


class _Node(NamedTuple):
    """A subtree: its far edge, its multinomial sample, and what the U-turn criterion and the statistics read."""

    q: jax.Array                 #: the far edge, in the direction built
    p: jax.Array
    g: jax.Array
    sample_q: jax.Array          #: the sample selected, with its log density and gradient
    sample_logp: jax.Array
    sample_g: jax.Array
    log_w: jax.Array
    rho: jax.Array               #: the sum of the momenta along the subtree
    p_first: jax.Array
    p_last: jax.Array
    turning: jax.Array
    diverging: jax.Array
    n: jax.Array                 #: leapfrog steps
    acc: jax.Array               #: the acceptance statistics' sum


class _Chain(NamedTuple):
    """A chain's state between iterations."""

    q: jax.Array
    logp: jax.Array
    g: jax.Array
    eps: jax.Array
    inv_mass: jax.Array
    mu: jax.Array                #: dual averaging's shrinkage point, log(10 eps0)
    h_bar: jax.Array
    log_eps_bar: jax.Array
    m: jax.Array                 #: dual averaging's iteration count
    mean: jax.Array              #: the window's running mean and sum of squared deviations (Welford)
    m2: jax.Array
    seen: jax.Array              #: the window's positions so far
    grad_evals: jax.Array
    key: jax.Array


def _schedule(warmup: int) -> tuple[np.ndarray, np.ndarray]:
    """Stan's windows: at each warmup iteration, whether its position joins the window's variance, and whether the
    window ends there (the mass matrix updated, the step size found again). A function of `warmup` alone."""
    init_buf, term_buf, base = 75, 50, 25
    if init_buf + base + term_buf > warmup:              # Stan's rule for a short warmup
        init_buf, term_buf = int(0.15 * warmup), int(0.1 * warmup)
        base = warmup - init_buf - term_buf
    win_size, win_end = base, init_buf + base - 1
    collect, update = np.zeros(warmup, dtype=bool), np.zeros(warmup, dtype=bool)
    count = 0
    for it in range(warmup):
        if init_buf <= it < warmup - term_buf:
            collect[it] = True
            count += 1
        if it == win_end and it < warmup - term_buf and count > 1:
            update[it] = True
            count = 0
            win_size *= 2
            win_end = it + win_size
            if (warmup - term_buf - 1) < win_end + 2 * win_size:
                win_end = warmup - term_buf - 1
    return collect, update


def _kinetic(p: jax.Array, inv_mass: jax.Array) -> jax.Array:
    return 0.5 * p @ (inv_mass * p)


def _turned(rho: jax.Array, p_a: jax.Array, p_b: jax.Array, inv_mass: jax.Array) -> jax.Array:
    return (p_a @ (inv_mass * rho) <= 0.0) | (p_b @ (inv_mass * rho) <= 0.0)


def _leaf(vg: Callable[[jax.Array], tuple[jax.Array, jax.Array]], q: jax.Array, p: jax.Array, g: jax.Array,
          e: jax.Array, inv_mass: jax.Array, h0: jax.Array) -> _Node:
    """One leapfrog step of signed size `e`, as a one-leaf subtree."""
    p = p + (0.5 * e) * g
    q = q + (e * inv_mass) * p
    lp, g = vg(q)
    p = p + (0.5 * e) * g
    h = -lp + _kinetic(p, inv_mass)
    dh = jnp.where(jnp.isfinite(h), h - h0, jnp.inf)
    return _Node(q=q, p=p, g=g, sample_q=q, sample_logp=lp, sample_g=g,
                 log_w=jnp.where(jnp.isfinite(dh), -dh, -jnp.inf), rho=p, p_first=p, p_last=p,
                 turning=jnp.asarray(False), diverging=dh > MAX_ENERGY_ERROR, n=jnp.asarray(1),
                 acc=jnp.where(dh <= 0.0, 1.0, jnp.exp(-dh)))


def _merge(left: _Node, right: _Node, key: jax.Array, inv_mass: jax.Array) -> _Node:
    """Two adjacent subtrees as one: the right's sample taken with its share of the weight."""
    log_w = jnp.logaddexp(left.log_w, right.log_w)
    rho = left.rho + right.rho
    take = jnp.log(jax.random.uniform(key)) < right.log_w - log_w
    return _Node(q=right.q, p=right.p, g=right.g,
                 sample_q=jnp.where(take, right.sample_q, left.sample_q),
                 sample_logp=jnp.where(take, right.sample_logp, left.sample_logp),
                 sample_g=jnp.where(take, right.sample_g, left.sample_g),
                 log_w=log_w, rho=rho, p_first=left.p_first, p_last=right.p_last,
                 turning=right.turning | _turned(rho, left.p_first, right.p_last, inv_mass),
                 diverging=right.diverging, n=left.n + right.n, acc=left.acc + right.acc)


def _where(c: jax.Array, a: _Node, b: _Node) -> _Node:
    return jax.tree.map(lambda x, y: jnp.where(c, x, y), a, b)


def _build(vg: Callable[[jax.Array], tuple[jax.Array, jax.Array]], q: jax.Array, p: jax.Array, g: jax.Array,
           e: jax.Array, depth: jax.Array, h0: jax.Array, key: jax.Array, inv_mass: jax.Array,
           max_depth: int) -> _Node:
    """The subtree of 2^depth leapfrog steps of signed size `e` from (q, p, g), or the part built before a
    divergence or a U-turn stopped it (see the module's docstring)."""
    first = _leaf(vg, q, p, g, e, inv_mass, h0)            # a template of the shapes (the build's first leaf)
    stack = jax.tree.map(lambda a: jnp.zeros((max_depth, *a.shape), a.dtype), first)

    def step(carry: tuple[Any, ...]) -> tuple[Any, ...]:
        k, cq, cp, cg, _, _, stack, key = carry
        node = _leaf(vg, cq, cp, cg, e, inv_mass, h0)

        def is_right(level: jax.Array) -> jax.Array:
            return ((k >> level) & 1) == 1

        def climb(c: tuple[Any, ...]) -> tuple[Any, ...]:
            # A right child merges into its pending left sibling; a stopped left child rises unchanged.
            level, node, stop, key = c
            key, sub = jax.random.split(key)
            merged = _merge(jax.tree.map(lambda s: s[level], stack), node, sub, inv_mass)
            right = is_right(level)
            return (level + 1, _where(right, merged, node),
                    jnp.where(right, stop | merged.turning | merged.diverging, stop), key)

        level, node, stop, key = jax.lax.while_loop(
            lambda c: (c[0] < depth) & (is_right(c[0]) | c[2]), climb, (jnp.asarray(0), node, node.diverging, key))
        # Unless it reached the subtree's root or stopped, the node is a left child: it waits on the stack.
        done = (level >= depth) | stop
        stack = jax.tree.map(lambda s, x: s.at[level].set(jnp.where(done, s[level], x)), stack, node)
        return k + 1, node.q, node.p, node.g, node, done, stack, key

    out = jax.lax.while_loop(lambda c: ~c[5], step,
                             (jnp.asarray(0), q, p, g, first, jnp.asarray(False), stack, key))
    return out[4]


def _transition(vg: Callable[[jax.Array], tuple[jax.Array, jax.Array]], q0: jax.Array, logp0: jax.Array,
                g0: jax.Array, eps: jax.Array, inv_mass: jax.Array, key: jax.Array,
                max_depth: int) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array,
                                         jax.Array]:
    """One NUTS transition from (q0, logp0, g0): the point selected, the mean acceptance statistic, the depth
    reached, the leapfrog steps taken, and whether it diverged."""
    key, k_p = jax.random.split(key)
    p0 = jax.random.normal(k_p, q0.shape) / jnp.sqrt(inv_mass)
    h0 = -logp0 + _kinetic(p0, inv_mass)

    def grow(c: tuple[Any, ...]) -> tuple[Any, ...]:
        (fq, fp, fg, bq, bp, bg, sq, slp, sg, log_w, rho, n, acc, depth, div, _, key) = c
        key, k_dir, k_sub, k_sel = jax.random.split(key, 4)
        fwd = jax.random.uniform(k_dir) < 0.5
        sub = _build(vg, jnp.where(fwd, fq, bq), jnp.where(fwd, fp, bp), jnp.where(fwd, fg, bg),
                     jnp.where(fwd, eps, -eps), depth, h0, k_sub, inv_mass, max_depth)
        n, acc = n + sub.n, acc + sub.acc
        stopped = sub.diverging | sub.turning
        take = jnp.log(jax.random.uniform(k_sel)) < sub.log_w - log_w
        keep = ~stopped
        sq = jnp.where(keep & take, sub.sample_q, sq)
        slp = jnp.where(keep & take, sub.sample_logp, slp)
        sg = jnp.where(keep & take, sub.sample_g, sg)
        log_w = jnp.where(keep, jnp.logaddexp(log_w, sub.log_w), log_w)
        rho = jnp.where(keep, rho + sub.rho, rho)
        fq, fp, fg = (jnp.where(keep & fwd, a, b) for a, b in ((sub.q, fq), (sub.p, fp), (sub.g, fg)))
        bq, bp, bg = (jnp.where(keep & ~fwd, a, b) for a, b in ((sub.q, bq), (sub.p, bp), (sub.g, bg)))
        depth = jnp.where(keep, depth + 1, depth)
        done = stopped | _turned(rho, fp, bp, inv_mass)
        return (fq, fp, fg, bq, bp, bg, sq, slp, sg, log_w, rho, n, acc, depth, div | sub.diverging, done, key)

    start = (q0, p0, g0, q0, p0, g0, q0, logp0, g0, jnp.asarray(0.0), p0, jnp.asarray(0), jnp.asarray(0.0),
             jnp.asarray(0), jnp.asarray(False), jnp.asarray(False), key)
    out = jax.lax.while_loop(lambda c: ~c[15] & (c[13] < max_depth), grow, start)
    _, _, _, _, _, _, sq, slp, sg, _, _, n, acc, depth, div, _, _ = out
    return sq, slp, sg, acc / jnp.maximum(n, 1), depth, n, div


def _find_step(vg: Callable[[jax.Array], tuple[jax.Array, jax.Array]], q: jax.Array, logp: jax.Array, g: jax.Array,
               inv_mass: jax.Array, key: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Stan's heuristic: double or halve the step until one leapfrog step's acceptance crosses 0.8. The step, and the
    leapfrog steps taken."""
    p = jax.random.normal(key, q.shape) / jnp.sqrt(inv_mass)
    h0 = -logp + _kinetic(p, inv_mass)
    up = _leaf(vg, q, p, g, jnp.asarray(1.0), inv_mass, h0).acc > 0.8
    factor = jnp.where(up, 2.0, 0.5)

    def body(c: tuple[Any, ...]) -> tuple[Any, ...]:
        eps, i, _ = c
        eps = eps * factor
        a = _leaf(vg, q, p, g, eps, inv_mass, h0).acc
        return eps, i + 1, jnp.where(up, a <= 0.8, a >= 0.8)

    eps, i, _ = jax.lax.while_loop(lambda c: ~c[2] & (c[1] < 60), body,
                                   (jnp.asarray(1.0), jnp.asarray(0), jnp.asarray(False)))
    return eps, i + 1


def _chain(logdensity: LogDensity, data: Any, start: jax.Array, key: jax.Array, collect: jax.Array,
           update: jax.Array, target_accept: jax.Array, draws: int,
           max_depth: int) -> tuple[jax.Array, ...]:
    vg = jax.value_and_grad(lambda x: logdensity(x, data))
    dim = start.shape[0]
    lp, g = vg(start)
    inv_mass = jnp.ones(dim)
    key, k_find = jax.random.split(key)
    eps, evals = _find_step(vg, start, lp, g, inv_mass, k_find)
    zero = jnp.asarray(0.0)
    state = _Chain(q=start, logp=lp, g=g, eps=eps, inv_mass=inv_mass, mu=jnp.log(10.0 * eps), h_bar=zero,
                   log_eps_bar=zero, m=jnp.asarray(0), mean=jnp.zeros(dim), m2=jnp.zeros(dim), seen=jnp.asarray(0),
                   grad_evals=1 + evals, key=key)
    last = collect.shape[0] - 1

    def adapt(s: _Chain, it_flags: tuple[jax.Array, jax.Array, jax.Array]) -> tuple[_Chain, None]:
        it, gather, ends = it_flags
        key, k_t, k_f = jax.random.split(s.key, 3)
        q, lp, g, accept, _, n, _ = _transition(vg, s.q, s.logp, s.g, s.eps, s.inv_mass, k_t, max_depth)
        m = s.m + 1
        w = 1.0 / (m + _T0)
        h_bar = (1.0 - w) * s.h_bar + w * (target_accept - accept)
        log_eps = s.mu - jnp.sqrt(m) / _GAMMA * h_bar
        eta = m ** -_KAPPA
        log_eps_bar = eta * log_eps + (1.0 - eta) * s.log_eps_bar
        seen = jnp.where(gather, s.seen + 1, s.seen)
        delta = q - s.mean
        mean = jnp.where(gather, s.mean + delta / jnp.maximum(seen, 1), s.mean)
        m2 = jnp.where(gather, s.m2 + delta * (q - mean), s.m2)
        var = m2 / jnp.maximum(seen - 1, 1)
        new_mass = (seen / (seen + 5.0)) * var + 1e-3 * (5.0 / (seen + 5.0))
        inv_mass = jnp.where(ends, new_mass, s.inv_mass)
        found, evals = jax.lax.cond(ends, lambda: _find_step(vg, q, lp, g, inv_mass, k_f),
                                    lambda: (jnp.asarray(1.0), jnp.asarray(0)))
        eps = jnp.where(ends, found, jnp.exp(log_eps))
        eps = jnp.where(it == last, jnp.exp(log_eps_bar), eps)
        return _Chain(q=q, logp=lp, g=g, eps=eps, inv_mass=inv_mass,
                      mu=jnp.where(ends, jnp.log(10.0 * found), s.mu),
                      h_bar=jnp.where(ends, 0.0, h_bar), log_eps_bar=jnp.where(ends, 0.0, log_eps_bar),
                      m=jnp.where(ends, 0, m), mean=jnp.where(ends, 0.0, mean), m2=jnp.where(ends, 0.0, m2),
                      seen=jnp.where(ends, 0, seen), grad_evals=s.grad_evals + n + evals, key=key), None

    state, _ = jax.lax.scan(adapt, state, (jnp.arange(collect.shape[0]), collect, update))

    def keep(s: _Chain, _: None) -> tuple[_Chain, tuple[jax.Array, ...]]:
        key, k_t = jax.random.split(s.key)
        q, lp, g, _accept, depth, n, div = _transition(vg, s.q, s.logp, s.g, s.eps, s.inv_mass, k_t, max_depth)
        return s._replace(q=q, logp=lp, g=g, grad_evals=s.grad_evals + n, key=key), (q, depth, n, div)

    state, (kept, depths, leaps, divs) = jax.lax.scan(keep, state, None, length=draws)
    return kept, state.eps, state.inv_mass, divs.sum(), depths.mean(), leaps.mean(), state.grad_evals


_compiled = jax.jit(_chain, static_argnames=("logdensity", "draws", "max_depth"))


def run_chain(logdensity: LogDensity, data: Any, start: np.ndarray, *, warmup: int, draws: int,
              seed: int | np.random.SeedSequence, target_accept: float, max_depth: int) -> ChainResult:
    """One chain: `warmup` iterations adapting the step size and the diagonal mass matrix, then `draws` kept.
    Deterministic given `seed`."""
    if warmup < 20:
        raise ValueError(f"windowed adaptation needs at least 20 warmup iterations, got {warmup}")
    if draws < 1:
        raise ValueError(f"draws must be at least 1, got {draws}")
    if not 0.0 < target_accept < 1.0:
        raise ValueError(f"target_accept must lie in (0, 1), got {target_accept}")
    if not isinstance(logdensity, Hashable):
        raise TypeError("the log density must be hashable: the chain is compiled for it")
    collect, update = _schedule(warmup)
    word = int(np.random.SeedSequence(seed).generate_state(1)[0]) if isinstance(seed, int) \
        else int(seed.generate_state(1)[0])
    with jax.enable_x64(True):
        x0 = jnp.asarray(start, dtype=jnp.float64)
        lp, g = jax.value_and_grad(lambda x: logdensity(x, data))(x0)
        if not (math.isfinite(float(lp)) and bool(jnp.all(jnp.isfinite(g)))):
            raise ValueError("the starting point has a non-finite log density or gradient")
        kept, eps, inv_mass, divs, depth, leaps, evals = _compiled(
            logdensity, data, x0, jax.random.key(word), jnp.asarray(collect), jnp.asarray(update),
            jnp.asarray(target_accept, dtype=jnp.float64), draws=draws, max_depth=max_depth)
        return ChainResult(draws=np.asarray(kept), step_size=float(eps), inv_mass=np.asarray(inv_mass),
                           divergences=int(divs), mean_depth=float(depth), mean_leapfrogs=float(leaps),
                           grad_evals=int(evals))
