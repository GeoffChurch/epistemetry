"""The jointly fitted first-order panel model, `E-fit` (the panel-evaluation spec, §6).

F instruments score N items. Instrument f's score of item i is

    y_fi = alpha_f + lambda_f q_i + sum_k u_fk e_ki + eps_fi

with q_i the item's latent quality, N(x_i' beta, 1) (x_i the item's covariates, centred, none by default), alpha_f the
instrument's offset and lambda_f its loading on the quality; e_ki ~ N(0, 1), k = 1..K, low-rank residual factors over
the instruments (disagreement with a structure that persists across items: the same instruments on the same side), u_fk
each instrument's loading on them; and eps_fi a two-component mixture: clean, N(0, sigma_f^2 d_i) with d_i the item's
difficulty as a variance (log d_i ~ N(0, s_d^2)), with probability 1 - pi_fi, or contaminated, the instrument's own
marginal N(m_f, v_f) whatever the item (a broken reading carries nothing about q), with probability pi_fi,
logit pi_fi = a_f + b_i + c, a_f ~ N(0, s_a^2) the instrument's propensity to fail and b_i ~ N(0, s_b^2) the item's
propensity to defeat instruments.

**Contested is not hard** (the spec's §6). An item the instruments split on along an axis the panel shows on other
items has a large residual weight e_i: that is its conflict. An item they scatter on with no axis has a large d_i: that
is its difficulty. A model with no residual factor (K = 0) cannot tell the two apart and reports conflict as
`NotIdentified`; one with residual factors says on its own data whether they are supported
(`PanelFit.identification`), and reports `NotIdentified` where they are not. The residual factors and the quality are
rotations of one another under the latents' N(0, I) prior, so the quality is fixed by convention: maximum likelihood
factor analysis's, the common factor that explains the most (`_canonical`).

**It is a latent Gaussian model over declared factors** (`models.declarations`): the quality is a factor over the
items whose spread is a signed `Loading` by instrument (the covariance lambda_f lambda_g between two instruments'
readings of one item), each residual factor is another, alpha_f a flat-prior `PerLevel` fixed effect, and the
noise a `likelihoods.GaussianMixture` (a tied clean component and an untied contaminated one) whose probabilities are
two-way. `tests/test_panel_fit.py` builds it that way and checks this module's numbers against
`lgm.ExactGaussian`'s. What this module adds is the inference the structure allows: given the responsibilities, the
items are independent beside the offsets and covariate effects, so the restricted likelihood, the latent posterior and
the leave-one-instrument-out conditionals are exact through a (1 + K) x (1 + K) Woodbury solve per item, and the mode
is found by EM with closed-form M-steps, not by finite differences over F (2 + K) hyperparameters (minutes per
iteration at WMT's 30 x 10,000 through the general path, against a fraction of a second here).

**Inference** (`fit`): the mode, by variational EM in the restricted likelihood. The offsets and covariate effects
have flat priors and are integrated out exactly (REML: they are treated as missing data with the latents, which is EM
for the restricted likelihood), so the posterior of q_i carries their uncertainty. The loadings and noise variances
are its M-step's closed forms; the difficulties, propensities and their spreads are posterior modes under their
normal priors, the spreads by the Laplace EM update (s^2 the mean of each effect's squared mode plus its posterior
variance). The responsibilities are the mixture's E-step from each cell's latent posterior, as
`likelihoods.GaussianMixture.updated`. `sample` (below) gives the full posterior by NUTS, for panels small enough.

**Readouts** (`PanelFit.verdict`): the item's score (the posterior of q_i, with an interval), its confidence (the
posterior precision of q_i, which counts instruments sharing a residual factor's errors as the evidence they are), its
conflict (its weight on the residual factors) and difficulty, each instrument's reliability (its fitted R^2 against the
quality) and each cell's anomaly (its posterior probability of contamination).

Each instrument's scores are standardised (centred and scaled by its own mean and sd) at the boundary (`Panel.of`) and
every readout is reported on the instrument's own scale; the fit is equivariant to it, and it sets the contaminated
component, the instrument's marginal, at N(0, 1) in standardised units.

**Censored readings** (`ScoreScale`). y_fi above is the instrument's latent reading y*_fi; what it reports is y*_fi
rounded to its resolution h_f and clipped to its bounds, both declared by the caller from the instrument's documented
scale. So a score at a bound means the reading lay at or past it (BLEU's 100 is every reading the metric cannot tell
from a perfect match), an interior score of a binned instrument means the reading lay within h_f / 2 of it (MaTESe's
integer error weights), and only a continuous instrument's interior score is the reading itself. Each component's
likelihood of a censored cell is its probability of the cell's interval, and the E-step reads the cell by its
reading's posterior under the clean component, a normal truncated to the interval (`_readings`). A point mass of
scores at a bound (WMT22's MaTESe scores 74-88% of en-de and en-ru segments at zero errors) then has a likelihood of at
most 1 where its density was without bound, and the clean component cannot collapse onto it.
"""
from __future__ import annotations

import functools
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from typing import NamedTuple, Protocol, runtime_checkable

import numpy as np
from scipy.special import log_ndtr

from epistemetry._shape import Float, Int
from epistemetry.models.likelihoods import RESPONSIBILITY_FLOOR
from epistemetry.stats.pools import SERIAL, Pool
from epistemetry.stats.diagnostics import Diagnostics
from epistemetry.stats.nuts import ChainResult, LogpGrad, run_chain
from epistemetry.stats.priors import pc_rate
from epistemetry.stats.records import Recordable

#: A noise variance is held at least this far from zero in standardised units (an instrument's whole variance is 1):
#: an instrument equal to the latent drives the EM's variance toward 0 without reaching it, and its precision would
#: overflow first. A numerical guard, far below any variance a fit reads.
NOISE_FLOOR = 1e-8

#: A fitted spread (of the propensities, of the log difficulties) is held at least this far from zero: the Laplace
#: EM's update shrinks a spread the data do not support geometrically toward 0, and a log prior at a zero spread is
#: undefined. On the logit and log-variance scales it is negligible.
SPREAD_FLOOR = 1e-4

#: The intercept of the contamination's logit is held in [-LOGIT_BOUND, LOGIT_BOUND]: a panel with no contaminated cell
#: drives it toward -inf, where its log probability underflows. At the bound a cell's prior probability is 1e-13.
LOGIT_BOUND = 30.0

#: A fitted spread is held at most this large: on the logit and log-variance scales a spread of 10 already puts the
#: effects' prior mass at probabilities of 0 and 1 and variances 10^4 apart, so the bound is never what the data
#: choose; it keeps the one-dimensional search for a spread bracketed.
SPREAD_CAP = 10.0

#: Newton steps for the contamination's intercept per M-step (a generalised EM: the next iteration continues from where
#: these stop, so the count changes the path, not its end).
NEWTON_STEPS = 3


#: A score within this of a declared bound, relative to the instrument's largest score in magnitude (at least 1), is at
#: the bound; one further outside it is refused (`Panel.of`). Room for scores stored in single precision (WMT22 releases
#: MEE2's and MEE4's perfect 1 as 1.00000006 and 1.00000009) and for a bound that went through the caller's own
#: arithmetic with them, not for scores that leave the scale.
BOUND_TOLERANCE = 1e-6

#: A binned instrument's score within this many bins of its grid is on it (`Panel.of`).
GRID_TOLERANCE = 1e-6


def _log_phi(x: np.ndarray) -> np.ndarray:
    """The standard normal's log density, -inf at an infinite end."""
    finite = np.isfinite(x)
    return np.where(finite, -0.5 * (math.log(2 * math.pi) + np.where(finite, x, 0.0) ** 2), -np.inf)


def _log_interval(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """log(Phi(b) - Phi(a)) for a < b in standard units, either end possibly infinite: an interval above 0 is mirrored
    below it, where `log_ndtr` keeps its precision, so neither tail underflows."""
    with np.errstate(invalid="ignore"):
        flip = (a + b) > 0
    lo, hi = np.where(flip, -b, a), np.where(flip, -a, b)
    top = log_ndtr(hi)
    with np.errstate(divide="ignore"):
        return np.asarray(top + np.log1p(-np.exp(log_ndtr(lo) - top)))


def _truncated(mean: np.ndarray, variance: np.ndarray, lower: np.ndarray, upper: np.ndarray
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """N(mean, variance) truncated to [lower, upper] (either end possibly infinite): its mean, variance and entropy,
    and the log of the interval's probability under the untruncated normal. The entropy is the closed form, which
    `scipy.stats.truncnorm` loses in a tail (it reads 2.66 nats where the integral is -1.82 for N(-0.01, 0.25) on
    [4.0, 7.2])."""
    sd = np.sqrt(variance)
    a, b = np.asarray((lower - mean) / sd), np.asarray((upper - mean) / sd)
    log_z = _log_interval(a, b)
    pa, pb = np.exp(_log_phi(a) - log_z), np.exp(_log_phi(b) - log_z)
    ta = np.where(np.isfinite(a), np.where(np.isfinite(a), a, 0.0) * pa, 0.0)
    tb = np.where(np.isfinite(b), np.where(np.isfinite(b), b, 0.0) * pb, 0.0)
    m = mean + sd * (pa - pb)
    v = variance * np.maximum(1.0 + ta - tb - (pa - pb) ** 2, 0.0)
    h = 0.5 * np.log(2 * math.pi * math.e * variance) + log_z + 0.5 * (ta - tb)
    return np.asarray(m), np.asarray(v), np.asarray(h), log_z


@dataclass(frozen=True, kw_only=True)
class ScoreScale(Recordable, namespace="epistemetry"):
    """What an instrument's scores can be, declared by the caller from the instrument's documented scale and never read
    off its scores: its bounds (None for a side it has none on) and its resolution, the width of the bins it reports
    its readings in (0 for a continuous score), in the units of the scores given to `Panel.of`. A score at a bound is
    every reading at or past it, less half a bin; an interior score of a binned instrument every reading within half a
    bin of it; a continuous instrument's interior score the reading itself. Declaring no bound and no resolution reads
    every score as exact, the model before censoring."""

    lower: float | None
    upper: float | None
    resolution: float

    def __post_init__(self) -> None:
        for side, value in (("lower", self.lower), ("upper", self.upper)):
            if value is not None and not math.isfinite(value):
                raise ValueError(f"a {side} bound is finite or None (no bound), got {value}")
        if self.lower is not None and self.upper is not None and not self.lower < self.upper:
            raise ValueError(f"the lower bound {self.lower} must be below the upper bound {self.upper}")
        if not (math.isfinite(self.resolution) and self.resolution >= 0):
            raise ValueError(f"the resolution is a bin width, finite and at least 0, got {self.resolution}")


# -- the data -----------------------------------------------------------------------------------------------------------

@dataclass(frozen=True, eq=False, kw_only=True)
class Panel:
    """F instruments' scores of N items, standardised per instrument (`of`). Not comparable with `==`: it holds
    arrays."""

    scores: Float[np.ndarray, "F N"]             #: as given, NaN where an instrument did not score an item
    observed: np.ndarray                         #: (F, N) bool
    centre: Float[np.ndarray, "F"]               #: each instrument's mean over its scores
    scale: Float[np.ndarray, "F"]                #: and its sd
    y: Float[np.ndarray, "F N"]                  #: standardised, 0 where not observed
    covariates: Float[np.ndarray, "N p"]         #: the items' covariates, centred (p = 0 for none)
    scales: tuple[ScoreScale, ...]               #: each instrument's declared scale, as given
    lower: Float[np.ndarray, "F N"]              #: each cell's reading's interval, standardised: y where exact, -inf
    upper: Float[np.ndarray, "F N"]              #: for no lower end, +inf for no upper (0 where not observed)
    censored: np.ndarray                         #: (F, N) bool, an observed cell read as an interval
    log_marginal: Float[np.ndarray, "F N"]       #: each cell's log density under the contaminated component, N(0, 1),
                                                 #: or its interval's log probability where censored (0 if unobserved)

    @property
    def instruments(self) -> int:
        return int(self.y.shape[0])

    @property
    def items(self) -> int:
        return int(self.y.shape[1])

    @classmethod
    def of(cls, *, scores: Float[np.ndarray, "F N"], covariates: Float[np.ndarray, "N p"],
           scales: Sequence[ScoreScale]) -> Panel:
        """Validate and standardise. `covariates` (N, p) enter the quality's mean centred: a constant shift of q is the
        instruments' offsets'. Pass an (N, 0) array for none. `scales` declares each instrument's bounds and resolution
        (`ScoreScale`), and each cell's reading is read as the interval its score stands for: [u - h/2, inf) at an upper
        bound u, (-inf, l + h/2] at a lower bound l, [y - h/2, y + h/2] for an interior score of an instrument binned at
        h > 0, the score itself otherwise. A score outside its instrument's bounds, or off its grid (multiples of h
        from a bound, or from its first score where it has none), is refused: the declaration is wrong."""
        s = np.array(scores, dtype=np.float64)
        if s.ndim != 2:
            raise ValueError(f"the scores are an (instruments, items) array, got shape {s.shape}")
        observed = ~np.isnan(s)
        if not np.all(np.isfinite(s[observed])):
            raise ValueError("every observed score must be finite (NaN marks an unscored cell)")
        declared = tuple(scales)
        if len(declared) != len(s):
            raise ValueError(f"one scale per instrument: {len(s)} instruments, {len(declared)} scales")
        counts = observed.sum(axis=1)
        if np.any(counts < 3):
            raise ValueError(f"every instrument needs at least 3 scored items; instruments "
                             f"{np.flatnonzero(counts < 3).tolist()} have fewer")
        centre = np.array([s[f, observed[f]].mean() for f in range(len(s))])
        scale = np.array([s[f, observed[f]].std() for f in range(len(s))])
        if np.any(scale <= 0):
            raise ValueError(f"instruments {np.flatnonzero(scale <= 0).tolist()} score every item alike")
        y = np.where(observed, (s - centre[:, None]) / scale[:, None], 0.0)
        x = np.array(covariates, dtype=np.float64)
        if x.ndim != 2 or x.shape[0] != s.shape[1]:
            raise ValueError(f"the covariates are an (items, p) array over the {s.shape[1]} items, got {x.shape}")
        if not np.all(np.isfinite(x)):
            raise ValueError("every covariate must be finite")
        x = x - x.mean(axis=0, keepdims=True)
        if x.shape[1] and np.linalg.matrix_rank(x) < x.shape[1]:
            raise ValueError("the covariates, centred, are not linearly independent")
        lo, hi = np.where(observed, s, 0.0), np.where(observed, s, 0.0)
        for f, sc in enumerate(declared):
            row, on = s[f], observed[f]
            tol = BOUND_TOLERANCE * max(1.0, float(np.abs(row[on]).max()))
            h = sc.resolution
            lo[f] = np.where(on, row - h / 2, 0.0)
            hi[f] = np.where(on, row + h / 2, 0.0)
            for bound, beyond in ((sc.lower, row < (sc.lower or 0.0) - tol), (sc.upper, row > (sc.upper or 0.0) + tol)):
                if bound is not None and np.any(on & beyond):
                    raise ValueError(f"instrument {f} scores {int((on & beyond).sum())} items outside its declared "
                                     f"bound {bound}")
            if h > 0:
                anchor = (sc.lower if sc.lower is not None else sc.upper if sc.upper is not None
                          else float(row[on][0]))
                off = (row[on] - anchor) / h
                if np.any(np.abs(off - np.round(off)) > GRID_TOLERANCE):
                    raise ValueError(f"instrument {f}'s scores are not on its declared grid of width {h}")
            if sc.upper is not None:
                top = on & (np.abs(row - sc.upper) <= tol)
                lo[f], hi[f] = np.where(top, sc.upper - h / 2, lo[f]), np.where(top, np.inf, hi[f])
            if sc.lower is not None:
                bottom = on & (np.abs(row - sc.lower) <= tol)
                lo[f], hi[f] = np.where(bottom, -np.inf, lo[f]), np.where(bottom, sc.lower + h / 2, hi[f])
        censored = observed & (lo < hi)
        lower = np.where(censored, (lo - centre[:, None]) / scale[:, None], y)
        upper = np.where(censored, (hi - centre[:, None]) / scale[:, None], y)
        log_marginal = np.where(censored, _log_interval(np.where(censored, lower, -1.0), np.where(censored, upper, 1.0)),
                                np.where(observed, -0.5 * (math.log(2 * math.pi) + y ** 2), 0.0))
        return cls(scores=s, observed=observed, centre=centre, scale=scale, y=y, covariates=x, scales=declared,
                   lower=lower, upper=upper, censored=censored, log_marginal=log_marginal)


# -- the model's choices, each a Strategy resolved where the caller is configured ----------------------------------------

@dataclass(frozen=True, kw_only=True)
class NotIdentified:
    """A readout the fit cannot give on this panel, and why (never 0, never NaN by accident): conflict without a
    residual factor, or with one the panel's disagreement does not support."""

    reason: str


@dataclass(frozen=True, kw_only=True)
class NotCalibrated:
    """An interval the fit does not give, and why: the mode's intervals, which hold the hyperparameters at their mode,
    measured below their nominal coverage at every panel size tried (`PanelFit.verdict`)."""

    reason: str


@dataclass(frozen=True, kw_only=True)
class Families:
    """Declared families of instruments (the caller's: metrics of one family share errors, COMET's variants among
    WMT22's metrics), each with a residual factor of its own that loads on its members only, beside the free residual
    factors over every instrument (`Model.residual`). A family's shared errors then go into its factor rather than into
    conflict, which reads only the free residual factors, and into the confidence's count of independent evidence. A
    family needs three members (two members' shared error cannot be told from their own noise), and no instrument
    belongs to two. `Families(members=())` declares none. Never inferred: which instruments share a family is a fact
    about where they came from, which the panel's scores alone cannot be trusted to say."""

    members: tuple[tuple[int, ...], ...]

    def __post_init__(self) -> None:
        seen: set[int] = set()
        for family in self.members:
            if len(set(family)) != len(family) or len(family) < 3:
                raise ValueError(f"a family needs at least three distinct instruments, got {family}")
            if seen & set(family):
                raise ValueError(f"instruments {sorted(seen & set(family))} are in two families")
            seen |= set(family)


def _canonical(loadings: np.ndarray, noise: np.ndarray, *, free: Sequence[int],
               reference: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """The loadings with their free columns (the quality's and the free residual factors'; a declared family's column
    loads on its members only, so no rotation moves it) rotated so that L_free' Psi^-1 L_free is diagonal and descending
    (Psi = diag noise), each free column's sign the one closer to `reference`'s column (the previous iterate's, so an
    eigenvector's arbitrary sign never flips a column between iterations), or with no reference its largest entry
    positive; and the orthogonal rotation R (D x D) applied, the new loadings L R. The likelihood is the same under any
    rotation of the free latents (their prior is N(0, I)), so the quality is identified only by a convention: this one,
    maximum likelihood factor analysis's, makes it the common factor that explains the most, and each free residual
    factor the next, uncorrelated with it in the noise's metric. Which way the quality points is the `Orientation`'s."""
    idx = np.asarray(free, dtype=np.int64)
    block = loadings[:, idx]
    m = block.T @ (block / noise[:, None])
    vals, vecs = np.linalg.eigh((m + m.T) / 2)
    turn = vecs[:, ::-1].copy()
    out = block @ turn
    for k in range(out.shape[1]):
        flip = (float(out[:, k] @ reference[:, idx[k]]) < 0 if reference is not None
                else out[int(np.argmax(np.abs(out[:, k]))), k] < 0)
        if flip:
            out[:, k], turn[:, k] = -out[:, k], -turn[:, k]
    rotation = np.eye(loadings.shape[1])
    rotation[np.ix_(idx, idx)] = turn
    rotated = loadings.copy()
    rotated[:, idx] = out
    return rotated, rotation


class _Laplace(NamedTuple):
    """A family of independent random effects x_j ~ N(0, s^2) at their modes given s, s at the maximum of their Laplace
    marginal, and that marginal's correction to the data's log likelihood at the modes,
    sum_j [log N(x_j; 0, s^2) + 1/2 log 2 pi - 1/2 log H_j], H_j the posterior precision."""

    x: np.ndarray
    sd: float
    correction: float


#: A random effect's mode is found by Newton's method with each step held to at most MODE_STEP on the effect's own
#: scale (a log difficulty, a logit propensity), iterated until no step exceeds MODE_TOLERANCE or MODE_ITERATIONS are
#: spent. Each effect's log posterior is concave, so the held Newton converges; unheld, one step from above a log
#: difficulty's mode overshoots by e^u - 1 - u from u above it (WMT22 en-de, a 300-group subsample: from 6.84 to -7.27
#: with the mode at 3.50, and the fit's precisions failed). The bound shapes the path only: the mode is the root of the
#: gradient whatever the steps.
MODE_STEP = 1.0
MODE_TOLERANCE = 1e-10
MODE_ITERATIONS = 200


def _modes(curves: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]], *, x: np.ndarray,
           sd: float) -> np.ndarray:
    """Each effect's exact posterior mode at spread `sd`, by held Newton from `x` (`MODE_STEP`): the root of
    ell_j'(x_j) - x_j / sd^2, each effect's log posterior concave."""
    prec = 1.0 / sd ** 2
    m = x.copy()
    for _ in range(MODE_ITERATIONS):
        _, g, h = curves(m)
        step = np.clip(-(g - prec * m) / (np.minimum(h, 0.0) - prec), -MODE_STEP, MODE_STEP)
        m = m + step
        if not float(np.abs(step).max(initial=0.0)) > MODE_TOLERANCE:
            break
    return m


def _laplace(curves: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]], *, x: np.ndarray,
             sd: float) -> _Laplace:
    """Fit a family of random effects: `curves(x)` gives each effect's data log likelihood, its gradient and its second
    derivative (each depending on its own effect alone, every other effect held). The effects are first taken to their
    exact modes at the current spread (`_modes`); expanded to second order there, at each spread s the modes and the
    Laplace marginal sum_j [ell_j(x_j) - x_j^2 / (2 s^2) - log s - 1/2 log H_j], H_j = -ell_j'' + 1 / s^2, are closed
    forms, and s maximises it over [SPREAD_FLOOR, SPREAD_CAP] (log scale); then the effects are taken to their exact
    modes at that spread, where the correction is read. Unlike the joint mode, which climbs without bound as s falls to
    zero with every effect at 0, the Laplace marginal is bounded there, so a spread the data do not support is found at
    the floor in one M-step rather than approached geometrically by EM. The data's log likelihood at the expansion
    point enters only as a constant, so a caller may give zeros for it."""
    from scipy.optimize import minimize_scalar

    here = _modes(curves, x=x, sd=sd)
    ell0, g, h = curves(here)
    h = np.minimum(h, 0.0)
    res = minimize_scalar(lambda v: -_expanded_marginal(v, g=g, h=h, here=here),
                          bounds=(math.log(SPREAD_FLOOR), math.log(SPREAD_CAP)), method="bounded",
                          options={"xatol": 1e-6})
    spread = math.exp(float(res.x))
    m, correction = _laplace_fixed(curves, x=here, sd=spread)
    return _Laplace(x=m, sd=spread, correction=float(correction.sum()))


def _expanded_marginal(log_s: float, *, g: np.ndarray, h: np.ndarray, here: np.ndarray) -> float:
    """`_laplace`'s marginal at spread exp(log_s), the effects' log likelihood expanded to second order at `here` (its
    gradient `g`, its second derivative `h`, at most 0), less the constant ell(here)."""
    prec = math.exp(-2 * log_s)
    m = (g - h * here) / (prec - h)
    dx = m - here
    return float((g * dx + 0.5 * h * dx ** 2 - 0.5 * prec * m ** 2 - log_s - 0.5 * np.log(prec - h)).sum())


def _laplace_fixed(curves: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]], *, x: np.ndarray,
                   sd: float) -> tuple[np.ndarray, np.ndarray]:
    """`_laplace` at a given spread: each effect's exact mode (`_modes`, from `x`), and each effect's Laplace
    correction there, log N(x_j; 0, sd^2) + 1/2 log 2 pi - 1/2 log H_j. What a held-out item's own effects read, the
    spread the training items'."""
    m = _modes(curves, x=x, sd=sd)
    _, _, h = curves(m)
    prec = 1.0 / sd ** 2
    return m, -0.5 * prec * m ** 2 - math.log(sd) - 0.5 * np.log(prec - np.minimum(h, 0.0))


class _Contamination(NamedTuple):
    """The contaminated component's state: the two-way logit's effects and their spreads, and each cell's
    responsibility."""

    a: Float[np.ndarray, "F"]
    b: Float[np.ndarray, "N"]
    c: float
    sd_a: float
    sd_b: float
    r: Float[np.ndarray, "F N"]                  #: each observed cell's posterior probability of contamination
    correction: float                            #: the propensities' Laplace correction (`_Laplace`), 0 for `Clean`


@runtime_checkable
class Noise(Protocol):
    """What becomes of a cell's score beside its clean reading: nothing (`Clean`), or a two-way contamination
    (`TwoWayContamination`)."""

    def start(self, panel: Panel) -> _Contamination: ...

    def responsibilities(self, state: _Contamination, *, panel: Panel, log_clean: np.ndarray) -> np.ndarray:
        """Each observed cell's posterior probability of contamination, from its clean component's expected log
        density (the variational E-step)."""
        ...

    def maximised(self, state: _Contamination, *, panel: Panel, r: np.ndarray) -> _Contamination:
        """The M-step of the contamination's prior, given the responsibilities."""
        ...

    def held_out(self, state: _Contamination, *, panel: Panel, r: np.ndarray) -> tuple[_Contamination, np.ndarray]:
        """Held-out items' own effects b_i, a Newton step toward their modes with the instruments' effects, the
        intercept and the spreads held at the training fit's; and each item's Laplace correction."""
        ...


@dataclass(frozen=True, kw_only=True)
class Clean:
    """No contamination: every cell is a clean reading."""

    def start(self, panel: Panel) -> _Contamination:
        return _Contamination(a=np.zeros(panel.instruments), b=np.zeros(panel.items), c=-math.inf, sd_a=0.0, sd_b=0.0,
                              r=np.zeros((panel.instruments, panel.items)), correction=0.0)

    def responsibilities(self, state: _Contamination, *, panel: Panel, log_clean: np.ndarray) -> np.ndarray:
        return state.r

    def maximised(self, state: _Contamination, *, panel: Panel, r: np.ndarray) -> _Contamination:
        return state

    def held_out(self, state: _Contamination, *, panel: Panel, r: np.ndarray) -> tuple[_Contamination, np.ndarray]:
        return state, np.zeros(panel.items)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return np.asarray(0.5 * (1.0 + np.tanh(0.5 * x)))


@dataclass(frozen=True, kw_only=True)
class TwoWayContamination:
    """logit pi_fi = a_f + b_i + c, a_f ~ N(0, s_a^2) and b_i ~ N(0, s_b^2), the spreads fitted across the panel. The
    EM starts every cell at the prior rate `start_rate` and both spreads at `start_spread` (on the logit scale): starts
    are result-affecting where the objective has several modes, so both are stated."""

    start_rate: float
    start_spread: float

    def __post_init__(self) -> None:
        if not 0.0 < self.start_rate < 1.0:
            raise ValueError(f"the starting contamination rate is a probability in (0, 1), got {self.start_rate}")
        if not (math.isfinite(self.start_spread) and self.start_spread > 0):
            raise ValueError(f"the starting spread must be positive and finite, got {self.start_spread}")

    def start(self, panel: Panel) -> _Contamination:
        c = math.log(self.start_rate / (1 - self.start_rate))
        return _Contamination(a=np.zeros(panel.instruments), b=np.zeros(panel.items), c=c, sd_a=self.start_spread,
                              sd_b=self.start_spread, r=np.where(panel.observed, self.start_rate, 0.0), correction=0.0)

    def responsibilities(self, state: _Contamination, *, panel: Panel, log_clean: np.ndarray) -> np.ndarray:
        logit = state.a[:, None] + state.b[None, :] + state.c
        # log pi - log(1 - pi) = logit; r = sigmoid(logit + log N_contaminated - E log N_clean)
        r = _sigmoid(logit + panel.log_marginal - log_clean)
        r = np.minimum(r, 1.0 - RESPONSIBILITY_FLOOR)
        return np.where(panel.observed, r, 0.0)

    def maximised(self, state: _Contamination, *, panel: Panel, r: np.ndarray) -> _Contamination:
        """The instruments' effects and their spread given the items', then the items' given the instruments', then the
        intercept by Newton (no prior), each family's spread by its Laplace marginal (`_laplace`)."""
        o = panel.observed
        rr = np.where(o, r, 0.0)
        b, c = state.b, state.c
        fa = _laplace(functools.partial(_contamination_by_instrument, b=b, c=c, observed=o, r=rr), x=state.a,
                      sd=state.sd_a)
        a = fa.x
        fb = _laplace(functools.partial(_contamination_by_item, a=a, c=c, observed=o, r=rr), x=b, sd=state.sd_b)
        b = fb.x
        for _ in range(NEWTON_STEPS):
            g, h = _cell_logistic(a[:, None] + b[None, :] + c, observed=o, r=rr)
            if not h.sum() < 0:
                break
            c = float(np.clip(c - g.sum() / h.sum(), -LOGIT_BOUND, LOGIT_BOUND))
        return _Contamination(a=a, b=b, c=c, sd_a=fa.sd, sd_b=fb.sd, r=r, correction=fa.correction + fb.correction)

    def held_out(self, state: _Contamination, *, panel: Panel, r: np.ndarray) -> tuple[_Contamination, np.ndarray]:
        rr = np.where(panel.observed, r, 0.0)
        b, correction = _laplace_fixed(functools.partial(_contamination_by_item, a=state.a, c=state.c,
                                                         observed=panel.observed, r=rr), x=state.b, sd=state.sd_b)
        return state._replace(b=b, r=r), correction


def _cell_logistic(eta: np.ndarray, *, observed: np.ndarray, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The cells' gradient and second derivative in their logit, `r` each observed cell's responsibility (0 where
    unobserved). Their log likelihood at the expansion point is not computed: `_laplace` reads it only as a constant,
    which shifts what it maximises over the spread and cancels in its correction (and it took two logs of every cell,
    five times a step)."""
    p = _sigmoid(eta)
    return np.where(observed, r - p, 0.0), np.where(observed, -p * (1 - p), 0.0)


def _contamination_by_instrument(a: np.ndarray, *, b: np.ndarray, c: float, observed: np.ndarray, r: np.ndarray
                                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`_laplace`'s curves for the instruments' propensities, the items' held."""
    g, h = _cell_logistic(a[:, None] + b[None, :] + c, observed=observed, r=r)
    return np.zeros(len(a)), g.sum(axis=1), h.sum(axis=1)


def _contamination_by_item(b: np.ndarray, *, a: np.ndarray, c: float, observed: np.ndarray, r: np.ndarray
                           ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`_laplace`'s curves for the items' propensities, the instruments' held."""
    g, h = _cell_logistic(a[:, None] + b[None, :] + c, observed=observed, r=r)
    return np.zeros(len(b)), g.sum(axis=0), h.sum(axis=0)


class _Difficulty(NamedTuple):
    log_d: Float[np.ndarray, "N"]
    sd: float
    correction: float                            #: the log difficulties' Laplace correction, 0 for `Homogeneous`


@runtime_checkable
class Difficulty(Protocol):
    """How an item's clean noise varies: not at all (`Homogeneous`), or by an item difficulty (`ItemDifficulty`)."""

    def start(self, panel: Panel) -> _Difficulty: ...

    def maximised(self, state: _Difficulty, *, weight: np.ndarray, residual: np.ndarray) -> _Difficulty:
        """The M-step: `weight` (N,) each item's clean cells' count (sum of 1 - r), `residual` (N,) the sum of their
        expected squared residuals over sigma_f^2."""
        ...

    def held_out(self, state: _Difficulty, *, weight: np.ndarray, residual: np.ndarray
                 ) -> tuple[_Difficulty, np.ndarray]:
        """Held-out items' log difficulties, a Newton step toward their modes at the training fit's spread, and each
        item's Laplace correction."""
        ...


@dataclass(frozen=True, kw_only=True)
class Homogeneous:
    """d_i = 1 for every item."""

    def start(self, panel: Panel) -> _Difficulty:
        return _Difficulty(log_d=np.zeros(panel.items), sd=0.0, correction=0.0)

    def maximised(self, state: _Difficulty, *, weight: np.ndarray, residual: np.ndarray) -> _Difficulty:
        return state

    def held_out(self, state: _Difficulty, *, weight: np.ndarray, residual: np.ndarray
                 ) -> tuple[_Difficulty, np.ndarray]:
        return state, np.zeros(len(weight))


def _difficulty_curves(t: np.ndarray, *, weight: np.ndarray, residual: np.ndarray
                       ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each item's expected log likelihood in t = log d, -n t / 2 - R e^-t / 2, and its first two derivatives
    (`ItemDifficulty.maximised`)."""
    e = residual * np.exp(-t)
    return -0.5 * weight * t - 0.5 * e, -0.5 * weight + 0.5 * e, -0.5 * e


@dataclass(frozen=True, kw_only=True)
class ItemDifficulty:
    """log d_i ~ N(0, s_d^2), each d_i its posterior mode and s_d fitted across the panel (GLAD's item term, as a
    variance). The EM starts s_d at `start_spread`."""

    start_spread: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.start_spread) and self.start_spread > 0):
            raise ValueError(f"the starting spread must be positive and finite, got {self.start_spread}")

    def start(self, panel: Panel) -> _Difficulty:
        return _Difficulty(log_d=np.zeros(panel.items), sd=self.start_spread, correction=0.0)

    def maximised(self, state: _Difficulty, *, weight: np.ndarray, residual: np.ndarray) -> _Difficulty:
        """Each item's expected log likelihood in t = log d is -n t / 2 - R e^-t / 2 (n its clean cells, R their
        expected squared residuals over sigma_f^2): concave, so Newton finds each mode."""
        f = _laplace(functools.partial(_difficulty_curves, weight=weight, residual=residual), x=state.log_d,
                     sd=state.sd)
        return _Difficulty(log_d=f.x, sd=f.sd, correction=f.correction)

    def held_out(self, state: _Difficulty, *, weight: np.ndarray, residual: np.ndarray
                 ) -> tuple[_Difficulty, np.ndarray]:
        log_d, correction = _laplace_fixed(functools.partial(_difficulty_curves, weight=weight, residual=residual),
                                           x=state.log_d, sd=state.sd)
        return state._replace(log_d=log_d), correction


@runtime_checkable
class Orientation(Protocol):
    """Which of the two mirror-image modes (q, lambda) and (-q, -lambda) is reported: the model cannot tell them
    apart, so the caller says."""

    def flipped(self, loadings: Float[np.ndarray, "F"]) -> bool:
        """Whether a fit with these quality loadings is to be reported mirrored."""
        ...


@dataclass(frozen=True, kw_only=True)
class LoadingsSumPositive:
    """The quality is the direction most instruments' scores rise with: the loadings sum to a positive number."""

    def flipped(self, loadings: Float[np.ndarray, "F"]) -> bool:
        return bool(loadings.sum() < 0)


@dataclass(frozen=True, kw_only=True)
class PositiveOn:
    """The quality is the direction `instrument`'s scores rise with."""

    instrument: int

    def flipped(self, loadings: Float[np.ndarray, "F"]) -> bool:
        return bool(loadings[self.instrument] < 0)


@dataclass(frozen=True, kw_only=True)
class Model:
    """The model's structure: its residual rank K (the free residual factors over every instrument; 0 for none), its
    declared families (each a residual factor on its members only), its noise and its difficulty, each resolved here
    once. Conflict is the item's weight on the free residual factors, so a model of rank 0 cannot report it (the spec's
    "Contested is not hard"), whatever families it declares."""

    residual: int
    families: Families
    noise: Clean | TwoWayContamination
    difficulty: Homogeneous | ItemDifficulty

    def __post_init__(self) -> None:
        if self.residual < 0:
            raise ValueError(f"the residual rank is a number of factors, at least 0; got {self.residual}")

    @property
    def latents(self) -> int:
        """D: the quality, each family's factor, then the free residual factors."""
        return 1 + len(self.families.members) + self.residual

    @property
    def free(self) -> tuple[int, ...]:
        """The latents' columns no declared pattern fixes: the quality's and the free residual factors'."""
        return (0, *range(1 + len(self.families.members), self.latents))

    @property
    def conflicting(self) -> tuple[int, ...]:
        """The free residual factors' columns, the ones conflict reads."""
        return tuple(range(1 + len(self.families.members), self.latents))

    def pattern(self, instruments: int) -> np.ndarray:
        """(F, D) bool: which latents each instrument loads on (every free one; its family's, if it has one)."""
        out = np.zeros((instruments, self.latents), dtype=bool)
        out[:, list(self.free)] = True
        for k, family in enumerate(self.families.members):
            if min(family) < 0 or max(family) >= instruments:
                raise ValueError(f"family {family} names an instrument outside 0..{instruments - 1}")
            out[list(family), 1 + k] = True
        return out


# -- the exact posterior given the responsibilities ---------------------------------------------------------------------

class _Posterior(NamedTuple):
    """The joint posterior of the fixed effects theta = (alpha over the active instruments, beta) and each item's
    latent z_i = (q_i, e_1i, ...), given each cell's clean precision w_fi: Gaussian, the fixed effects under flat
    priors."""

    active: Int[np.ndarray, "a"]                 #: the instruments with an offset (any clean weight)
    theta: Float[np.ndarray, "t"]                #: the fixed effects' posterior mean (GLS), alpha then beta
    theta_cov: Float[np.ndarray, "t t"]
    mean: Float[np.ndarray, "N D"]               #: E z_i
    cov: Float[np.ndarray, "N D D"]              #: Var z_i, the fixed effects' uncertainty included
    cross: Float[np.ndarray, "N D t"]            #: Cov(z_i, theta)
    restricted: float                            #: the restricted log-likelihood at w (Gaussian part)


def _posterior(panel: Panel, *, y: Float[np.ndarray, "F N"], loadings: Float[np.ndarray, "F D"],
               w: Float[np.ndarray, "F N"]) -> _Posterior:
    """y_i = A_i theta + L delta_i + eps_i, eps_i ~ N(0, W_i^-1), delta_i ~ N(0, I), z_i = C_i theta + delta_i, with
    A_i's row for instrument f the indicator of alpha_f beside lambda_f x_i, and C_i theta = (x_i' beta, 0, ...).
    Given theta, delta_i's posterior is N(Lambda_i^-1 L' W_i (y_i - A_i theta), Lambda_i^-1), Lambda_i = I + L' W_i L;
    over delta, y_i ~ N(A_i theta, Sigma_i) with Sigma_i^-1 = W_i - W_i L Lambda_i^-1 L' W_i (Woodbury); theta's
    posterior under a flat prior has precision S = sum_i A_i' Sigma_i^-1 A_i. A cell with w = 0 is not observed. `y` is
    each cell's reading: its score, or the mean of its reading's posterior where it is censored (`_readings`)."""
    x = panel.covariates
    f_count, n = y.shape
    d = loadings.shape[1]
    p = x.shape[1]
    lam = loadings[:, 0]
    active = np.flatnonzero(w.sum(axis=1) > 0)
    k = len(active)
    t = k + p
    wa = w[active]
    # Lambda_i, and G_i = L' W_i A_i (D x t): the alpha part L' diag(w_i) over the active instruments, the beta part
    # (L' (w_i * lambda)) x_i'.
    lam_mat = np.eye(d)[None] + np.einsum("fd,fn,fe->nde", loadings, w, loadings, optimize=True)
    g = np.empty((n, d, t))
    g[:, :, :k] = np.einsum("fd,fn->ndf", loadings[active], wa)
    wl = np.einsum("fd,fn,f->nd", loadings, w, lam, optimize=True)                  # L' W_i lambda
    g[:, :, k:] = wl[:, :, None] * x[:, None, :]
    chol = np.linalg.cholesky(lam_mat)
    # Lambda_i^-1 once per item (D is 1 + families + K, a handful), then products: two batched triangular-blind solves
    # per use cost 18% of an EM step on WMT22 en-de.
    lam_inv = _cho_inverse(chol)
    h = lam_inv @ g                                                  # Lambda_i^-1 G_i
    # A' W A summed over items, then less G' Lambda^-1 G.
    s = np.zeros((t, t))
    s[np.arange(k), np.arange(k)] = wa.sum(axis=1)
    s[:k, k:] = (wa * lam[active, None]) @ x
    s[k:, :k] = s[:k, k:].T
    s[k:, k:] = (x * (w * lam[:, None] ** 2).sum(axis=0)[:, None]).T @ x
    s -= np.einsum("nda,ndb->ab", g, h)
    wy = w * y
    rhs = np.concatenate([wy[active].sum(axis=1), x.T @ (wy * lam[:, None]).sum(axis=0)])
    ly = np.einsum("fd,fn->nd", loadings, wy)                        # L' W_i y_i
    rhs -= np.einsum("nda,nd->a", h, ly)
    chol_s = np.linalg.cholesky((s + s.T) / 2)
    theta = _cho_solve(chol_s[None], rhs[None, :, None])[0, :, 0]
    theta_cov = _cho_solve(chol_s[None], np.eye(t)[None])[0]
    alpha = np.zeros(f_count)
    alpha[active] = theta[:k]
    beta = theta[k:]
    resid = np.where(w > 0, y - alpha[:, None] - lam[:, None] * (x @ beta)[None, :], 0.0)
    lr = np.einsum("fd,fn->nd", loadings, w * resid)                 # L' W_i r_i
    m = np.einsum("nde,ne->nd", lam_inv, lr)
    c = np.zeros((n, d, t))
    c[:, 0, k:] = x
    j = c - h
    cross = j @ theta_cov
    cov = lam_inv + cross @ np.swapaxes(j, 1, 2)
    mean = m.copy()
    mean[:, 0] += x @ beta
    on = w > 0
    quad = float((w * resid ** 2).sum()) - float(np.einsum("nd,nd->", lr, m))
    logdet = (-float(np.log(w[on]).sum()) + 2.0 * float(np.log(np.diagonal(chol, axis1=1, axis2=2)).sum())
              + 2.0 * float(np.log(np.diag(chol_s)).sum()))
    restricted = -0.5 * ((int(on.sum()) - t) * math.log(2 * math.pi) + logdet + quad)
    return _Posterior(active=active, theta=theta, theta_cov=(theta_cov + theta_cov.T) / 2, mean=mean,
                      cov=(cov + np.swapaxes(cov, 1, 2)) / 2, cross=cross, restricted=restricted)


def _cho_inverse(chol: np.ndarray) -> np.ndarray:
    """(L L')^-1 for a batch of lower Cholesky factors (..., D, D): the inverse of L, once, then its Gram."""
    inv = np.linalg.inv(chol)
    return np.asarray(np.swapaxes(inv, -1, -2) @ inv)


def _cho_solve(chol: np.ndarray, b: np.ndarray) -> np.ndarray:
    """L L' x = b for a batch of lower Cholesky factors (..., D, D) and right-hand sides (..., D, k)."""
    z = np.linalg.solve(chol, b)
    return np.asarray(np.linalg.solve(np.swapaxes(chol, -1, -2), z))


class _Moments(NamedTuple):
    """Each cell's clean predictor eta_fi = alpha_f + L_f' z_i under the posterior: its mean and variance."""

    mean: Float[np.ndarray, "F N"]
    variance: Float[np.ndarray, "F N"]


def _alpha(post: _Posterior, instruments: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each instrument's offset mean and variance (0 for an inactive one) and its column in theta (-1 if none)."""
    k = len(post.active)
    mean, var = np.zeros(instruments), np.zeros(instruments)
    col = np.full(instruments, -1, dtype=np.int64)
    mean[post.active] = post.theta[:k]
    var[post.active] = np.diag(post.theta_cov)[:k]
    col[post.active] = np.arange(k)
    return mean, var, col


def _cross_alpha(post: _Posterior, instruments: int) -> np.ndarray:
    """Cov(z_i, alpha_f), (F, N, D), zero for an inactive instrument."""
    n, d, _ = post.cross.shape
    out = np.zeros((instruments, n, d))
    out[post.active] = np.moveaxis(post.cross[:, :, :len(post.active)], 2, 0)
    return out


def _moments(post: _Posterior, *, loadings: np.ndarray) -> _Moments:
    f = loadings.shape[0]
    a_mean, a_var, _ = _alpha(post, f)
    ca = _cross_alpha(post, f)
    mean = a_mean[:, None] + loadings @ post.mean.T
    var = (a_var[:, None] + np.einsum("fd,nde,fe->fn", loadings, post.cov, loadings, optimize=True)
           + 2 * np.einsum("fd,fnd->fn", loadings, ca))
    return _Moments(mean=mean, variance=np.maximum(var, 0.0))


# -- the fit ------------------------------------------------------------------------------------------------------------

class _Readings(NamedTuple):
    """Each cell's latent reading y*_fi under the variational posterior (`_readings`): its score where the cell is
    exact, a normal truncated to the cell's interval where it is censored."""

    mean: Float[np.ndarray, "F N"]               #: E y*, the score where exact (0 where not observed)
    variance: Float[np.ndarray, "F N"]           #: Var y*, 0 where exact
    entropy: Float[np.ndarray, "F N"]            #: the entropy of q(y*) where censored, 0 elsewhere


def _readings(panel: Panel, *, mean: np.ndarray, variance: np.ndarray) -> tuple[_Readings, np.ndarray]:
    """The mean-field E-step of each censored cell's reading: the clean reading's normal, at the predictor's posterior
    mean and the cell's clean variance, truncated to the cell's interval; and the log of the interval's probability
    under that normal, log Z (0 where the cell is not censored), the cell's clean term at that reading (`_log_clean`).
    Each exact cell's reading is its score."""
    c = panel.censored
    m, v, h, log_z = _truncated(np.where(c, mean, 0.0), np.where(c, variance, 1.0), np.where(c, panel.lower, -1.0),
                                np.where(c, panel.upper, 1.0))
    return (_Readings(mean=np.where(c, m, panel.y), variance=np.where(c, v, 0.0), entropy=np.where(c, h, 0.0)),
            np.where(c, log_z, 0.0))


def _log_clean(panel: Panel, *, log_z: np.ndarray, mean: np.ndarray, spread: np.ndarray, variance: np.ndarray
               ) -> np.ndarray:
    """Each observed cell's clean term in the bound the responsibilities climb, at the predictor's posterior mean and
    variance and the cell's clean variance: E log N(y; eta, v) where exact; where censored, the same at its reading's
    optimal posterior, log Z - Var eta / (2 v) (the entropy of q(y*) included, so a censored cell's term is the log
    probability of its interval, as an exact cell's is the log density of its score)."""
    exact = -0.5 * (np.log(2 * math.pi * variance) + ((panel.y - mean) ** 2 + spread) / variance)
    return np.asarray(np.where(panel.censored, log_z - spread / (2 * variance), np.where(panel.observed, exact, 0.0)))


class _State(NamedTuple):
    loadings: Float[np.ndarray, "F D"]           #: standardised: the quality's, then each family's (0 off-pattern)
    noise: Float[np.ndarray, "F"]                #: sigma_f^2, standardised
    difficulty: _Difficulty
    contamination: _Contamination
    readings: _Readings


def _cell_variance(state: _State, panel: Panel) -> np.ndarray:
    """Each cell's clean variance sigma_f^2 d_i."""
    return np.asarray(state.noise[:, None] * np.exp(state.difficulty.log_d)[None, :])


def _precision(state: _State, panel: Panel) -> np.ndarray:
    """Each cell's clean effective precision (1 - r_fi) / (sigma_f^2 d_i), 0 where not observed."""
    r = state.contamination.r
    v = _cell_variance(state, panel)
    return np.where(panel.observed, (1.0 - r) / v, 0.0)


def _bound_cells(state: _State, panel: Panel, *, noise: Noise) -> np.ndarray:
    """Each cell's share of what the mixture adds to the Gaussian likelihood at the effective precisions (the evidence
    lower bound's remainder, `likelihoods.GaussianMixture.bound`, with the clean component tied and the contaminated
    one untied), and each censored cell's reading's (`_reading_terms`): (F, N), 0 where not scored, and for `Clean` 0
    wherever the cell is exact."""
    o = panel.observed
    con = state.contamination
    v = _cell_variance(state, panel)
    if not isinstance(noise, TwoWayContamination):
        return _reading_terms(state, panel)
    r = con.r
    r0 = 1.0 - r
    p = _sigmoid(con.a[:, None] + con.b[None, :] + con.c)
    with np.errstate(divide="ignore"):
        terms = (0.5 * np.log(2 * math.pi * v / r0) - 0.5 * r0 * np.log(2 * math.pi * v)
                 + r0 * (np.log(1 - p) - np.log(r0))
                 + np.where(r > 0, r * (np.log(p) - np.log(np.where(r > 0, r, 1.0))), 0.0)
                 + r * panel.log_marginal)
    return np.asarray(np.where(o, terms, 0.0) + _reading_terms(state, panel))


def _reading_terms(state: _State, panel: Panel) -> np.ndarray:
    """What each censored cell's reading adds to the Gaussian likelihood at its mean (the restricted likelihood reads
    y* at E y*): its clean share of E (y* - E y*)^2 / (2 v) taken away and of the entropy of q(y*) added, (F, N), 0
    where the cell is exact."""
    rd = state.readings
    v = _cell_variance(state, panel)
    r0 = 1.0 - state.contamination.r
    return np.asarray(np.where(panel.censored, r0 * (rd.entropy - rd.variance / (2 * v)), 0.0))


def _bound(state: _State, panel: Panel, *, noise: Noise) -> float:
    """What the mixture adds to the Gaussian restricted likelihood at the effective precisions (`_bound_cells`), plus
    the propensities' and the difficulties' Laplace corrections, which integrate them out at their spreads: the
    objective the EM climbs (approximately, where a Laplace marginal is in it)."""
    return (float(_bound_cells(state, panel, noise=noise).sum()) + state.contamination.correction
            + state.difficulty.correction)


def _start(panel: Panel, model: Model) -> _State:
    """Deterministic starts from the data: the free loadings the first 1 + K principal directions of the standardised
    scores' covariance (an unscored cell read as 0, the instrument's mean), each scaled by the root of its eigenvalue;
    each family's the first principal direction of what is left within the family; and the noise what is left of each
    instrument's variance (at least a tenth of it); each censored cell's reading the instrument's marginal, N(0, 1),
    truncated to the cell's interval."""
    y = panel.y
    d = 1 + model.residual
    if d > panel.instruments:
        raise ValueError(f"{model.residual} residual factors and the quality need at least {d} instruments, "
                         f"the panel has {panel.instruments}")
    pattern = model.pattern(panel.instruments)
    counts = np.maximum(panel.observed.astype(float) @ panel.observed.T.astype(float), 1.0)
    r = (y @ y.T) / counts
    vals, vecs = np.linalg.eigh(r)
    loadings = np.zeros(pattern.shape)
    loadings[:, list(model.free)] = vecs[:, ::-1][:, :d] * np.sqrt(np.maximum(vals[::-1][:d], 1e-6))[None, :]
    rest = r - loadings @ loadings.T
    for k, family in enumerate(model.families.members):
        idx = list(family)
        v, u = np.linalg.eigh(rest[np.ix_(idx, idx)])
        loadings[idx, 1 + k] = u[:, -1] * math.sqrt(max(float(v[-1]), 1e-6))
    noise = np.maximum(np.diag(r) - (loadings ** 2).sum(axis=1), 0.1)
    return _State(loadings=_canonical(loadings, noise, free=model.free, reference=None)[0], noise=noise,
                  difficulty=model.difficulty.start(panel), contamination=model.noise.start(panel),
                  readings=_readings(panel, mean=np.zeros(y.shape), variance=np.ones(y.shape))[0])


def _expected_square(panel: Panel, readings: _Readings, mom: _Moments) -> np.ndarray:
    """E (y*_fi - eta_fi)^2 under the posterior, 0 where not observed."""
    return np.where(panel.observed, (readings.mean - mom.mean) ** 2 + mom.variance + readings.variance, 0.0)


def _maximise_structure(state: _State, panel: Panel, post: _Posterior, *, model: Model
                        ) -> tuple[_State, np.ndarray]:
    """The loadings and noise variances: for each instrument, the regression of its scores on the latents, with its
    offset and the latents both integrated (the joint posterior's moments, the offset's covariance with each latent
    included), weighted by each cell's clean share over its difficulty, each censored cell read at its reading's
    posterior (its mean, and its variance in the residual's square). Also the rotation R the convention applied
    (the regression's loadings times R are the new ones)."""
    f_count = panel.instruments
    a_mean, a_var, _ = _alpha(post, f_count)
    ca = _cross_alpha(post, f_count)
    r = state.contamination.r
    dinv = np.exp(-state.difficulty.log_d)
    omega = np.where(panel.observed, (1.0 - r) * dinv[None, :], 0.0)
    second = post.cov + post.mean[:, :, None] * post.mean[:, None, :]          # E z z'
    mm = np.einsum("fn,nde->fde", omega, second)
    y = state.readings.mean
    bb = (np.einsum("fn,nd->fd", omega * (y - a_mean[:, None]), post.mean)
          - np.einsum("fn,fnd->fd", omega, ca))
    # Each instrument regresses on the latents its pattern lets it load on: off the pattern its row and column are the
    # identity's and its right-hand side 0, so the solve leaves the loading there exactly 0.
    pattern = model.pattern(f_count)
    both = pattern[:, :, None] & pattern[:, None, :]
    mm = np.where(both, mm, np.eye(mm.shape[1])[None])
    loadings = np.linalg.solve(mm, np.where(pattern, bb, 0.0)[:, :, None])[:, :, 0]
    res = y - a_mean[:, None] - loadings @ post.mean.T
    e2 = (res ** 2 + a_var[:, None] + np.einsum("fd,nde,fe->fn", loadings, post.cov, loadings, optimize=True)
          + 2 * np.einsum("fnd,fd->fn", ca, loadings) + state.readings.variance)
    clean = np.where(panel.observed, 1.0 - r, 0.0).sum(axis=1)
    noise = np.maximum(NOISE_FLOOR, (omega * e2).sum(axis=1) / clean)
    rotation = np.eye(loadings.shape[1])
    if panel.covariates.shape[1] == 0:
        # Without covariates every rotation of the latents is the same model: fix the conventional one. With them, the
        # covariates' effects on the quality's mean are what tell it from the residual factors.
        loadings, rotation = _canonical(loadings, noise, free=model.free, reference=state.loadings)
    return state._replace(loadings=loadings, noise=noise), rotation


@dataclass(frozen=True, kw_only=True)
class CleanSupport(Recordable, namespace="epistemetry"):
    """When an instrument's clean component is identified: where it explains at least `clean_share` of the instrument's
    interior cells (the observed cells whose interval is bounded on both sides: every exact score, and every binned
    score off a declared bound), counted as their mean clean responsibility 1 - r_fi. Below it the instrument is not
    identified (`flagged`): its clean component sits where its interior scores are not, and those are all read as
    contamination, so its loading, noise and propensity describe the roles of its two components swapped, not the
    instrument. The state it names is a ridge, not a point (spec §8, decision 15): on a declared bound the clean offset
    drifts past it without limit, the top marks' interval probability tending to 1, and the EM ran to its step cap on
    11 of 63 WMT22 panels. It also names an instrument all of whose readings are read as junk (REUSE broken on every
    cell, at a share of 0.013): with no clean reading it has no clean parameters to report either. On those panels the
    swapped instruments' shares were 0 to 0.008 and every sound instrument's at least 0.168. An instrument with no
    interior cell is never flagged (its share is undefined, not small); `clean_share=0.0` flags nothing."""

    clean_share: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.clean_share < 1.0:
            raise ValueError(f"the clean share is a proportion in [0, 1), got {self.clean_share}")

    def flagged(self, state: _State, panel: Panel) -> np.ndarray:
        """(F,) bool: the instruments whose clean component explains less than `clean_share` of their interior cells."""
        interior = panel.observed & np.isfinite(panel.lower) & np.isfinite(panel.upper)
        count = interior.sum(axis=1)
        clean = np.where(interior, 1.0 - state.contamination.r, 0.0).sum(axis=1)
        return np.asarray((count > 0) & (clean < self.clean_share * count))


@runtime_checkable
class Start(Protocol):
    """Where the EM starts (`fit`'s `starts`). `fitted` runs the same EM, rule and settings from a state on a panel,
    for a start that is itself the end of a fit."""

    def state(self, panel: Panel, model: Model, *, fitted: Callable[[Panel, _State], _State]) -> _State: ...


@dataclass(frozen=True, kw_only=True)
class DataStart(Recordable, namespace="epistemetry"):
    """The data's deterministic start (`_start`): principal directions, every cell clean at the prior rate."""

    def state(self, panel: Panel, model: Model, *, fitted: Callable[[Panel, _State], _State]) -> _State:
        return _start(panel, model)


@dataclass(frozen=True, kw_only=True)
class UndeclaredStart(Recordable, namespace="epistemetry"):
    """The end of the fit of the same scores read as exact, every declared bound and resolution dropped, from the data's
    start; each censored cell's reading then its E-step under that fit's clean predictor. Read as exact, a bound's
    ties are a cluster of equal scores a finite normal must hold (or contamination), so the clean component cannot
    leave the scale there; declaring the bound then lets it reach past it from inside. A continuation from the model
    without censoring, not a random restart. On a panel with nothing censored it is the data's start (`fit` runs
    identical starts once). What it finds on WMT22 (spec §8, decision 15) is mostly not the data's start's mode with
    a swap undone but a different one, contamination absorbing more of the neural metrics' cells: at a higher
    objective on 43 of 63 panels, and a worse held-out score on 4 of the 7 checked where the two ends differ."""

    def state(self, panel: Panel, model: Model, *, fitted: Callable[[Panel, _State], _State]) -> _State:
        if not panel.censored.any():
            return _start(panel, model)
        exact = Panel.of(scores=panel.scores, covariates=panel.covariates,
                         scales=(ScoreScale(lower=None, upper=None, resolution=0.0),) * panel.instruments)
        end = fitted(exact, _start(exact, model))
        post = _posterior(exact, y=end.readings.mean, loadings=end.loadings, w=_precision(end, exact))
        readings, _ = _readings(panel, mean=_moments(post, loadings=end.loadings).mean,
                                variance=_cell_variance(end, panel))
        return end._replace(readings=readings)


class FitRecord(NamedTuple):
    """How the EM went: its EM steps, whether it met the tolerance, and its objective after each accepted update (the
    restricted log-likelihood at the effective precisions plus the mixture's bound and the random effects' log
    priors, standardised units). The tolerance is met on what is identified: an instrument `CleanSupport` flags is
    left out of the change while the flagged set holds still (`_em`). For a fit from several starts, the chosen
    start's, and each start's end."""

    iterations: int
    converged: bool
    objective: tuple[float, ...]
    jumps_tried: int                             #: SQUAREM extrapolations attempted
    jumps_kept: int                              #: and kept
    not_identified: tuple[int, ...]              #: the instruments `CleanSupport` flagged at the end
    start: int                                   #: which of `fit`'s starts this is
    start_objectives: tuple[float, ...]          #: each start's final objective, in the order given
    start_iterations: tuple[int, ...]            #: and its EM steps (an identical start's shared, counted again)


def _objective(state: _State, panel: Panel, model: Model) -> float:
    post = _posterior(panel, y=state.readings.mean, loadings=state.loadings, w=_precision(state, panel))
    return post.restricted + _bound(state, panel, noise=model.noise)


def _step(state: _State, panel: Panel, model: Model) -> _State:
    """One iteration of the variational EM: the latent posterior given the responsibilities (exact), the
    censored cells' readings and the responsibilities from it, then the loadings and noise, the difficulties and the
    propensities."""
    post = _posterior(panel, y=state.readings.mean, loadings=state.loadings, w=_precision(state, panel))
    mom = _moments(post, loadings=state.loadings)
    v = _cell_variance(state, panel)
    readings, log_z = _readings(panel, mean=mom.mean, variance=v)
    log_clean = _log_clean(panel, log_z=log_z, mean=mom.mean, spread=mom.variance, variance=v)
    r = model.noise.responsibilities(state.contamination, panel=panel, log_clean=log_clean)
    new = state._replace(contamination=state.contamination._replace(r=r), readings=readings)
    new, rotation = _maximise_structure(new, panel, post, model=model)
    # The difficulties' residuals at the new loadings: the posterior's moments are the E-step's, rotated with them.
    mom = _moments(_rotated(post, rotation), loadings=new.loadings)
    e2 = _expected_square(panel, readings, mom)
    clean = np.where(panel.observed, 1.0 - r, 0.0)
    new = new._replace(difficulty=model.difficulty.maximised(
        new.difficulty, weight=clean.sum(axis=0), residual=(clean * e2 / new.noise[:, None]).sum(axis=0)))
    # The noise variances and the difficulties meet only in their product sigma_f^2 d_i: every sigma_f^2 times c and
    # every d_i over c is the same model, a ridge only the difficulties' prior (log d centred at 0) pins, and on WMT22
    # en-ru the EM drifted along it for 1,000 steps (noise variances to 335, the instrument's whole variance being 1,
    # log difficulties to -15). The log difficulties are centred at their prior's mean, the shift moved into the
    # noise: the same cells, the ridge's one point the prior prefers.
    shift = float(new.difficulty.log_d.mean()) if isinstance(model.difficulty, ItemDifficulty) else 0.0
    new = new._replace(noise=np.maximum(new.noise * math.exp(shift), NOISE_FLOOR),
                       difficulty=new.difficulty._replace(log_d=new.difficulty.log_d - shift))
    return new._replace(contamination=model.noise.maximised(new.contamination, panel=panel, r=r))


def _change(a: _State, b: _State, *, held: np.ndarray) -> float:
    """The largest move of a loading, a noise variance, a log difficulty, a responsibility or a censored cell's mean
    reading between two states, over the instruments `held` (F bool) and every item."""
    return max(float(np.abs(a.loadings - b.loadings)[held].max(initial=0.0)),
               float(np.abs(a.noise - b.noise)[held].max(initial=0.0)),
               float(np.abs(a.difficulty.log_d - b.difficulty.log_d).max(initial=0.0)),
               float(np.abs(a.contamination.r - b.contamination.r)[held].max(initial=0.0)),
               float(np.abs(a.readings.mean - b.readings.mean)[held].max(initial=0.0)))


#: SQUAREM's step length starts bounded at this many (in |alpha|), is multiplied by it after each extrapolation kept and
#: divided by it (to at least 1) after one refused. It changes the path the EM takes, not the fixed point it stops at.
#: Unlike Varadhan and Roland's own bound (their `mstep`), it does not grow when it holds a cycle to the plain double
#: step, so once a jump is refused at the bound of 1 no more are tried: measured on WMT22 en-de, growing it as theirs
#: does reaches the same fit in more EM steps (891 against 724 at rank 0: 180 jumps tried, 7 kept, each refused one
#: an EM step spent), since the iteration's slow part there is bursts of a few items' difficulties and
#: responsibilities tipping, which no extrapolation of the whole state follows.
STEP_GROWTH = 4.0

#: An extrapolated log noise variance or log difficulty is held within +-EXTRAPOLATION_BOUND: a jump past it is a jump
#: the EM step that follows refuses anyway, and exp of it would overflow first.
EXTRAPOLATION_BOUND = 50.0


def _pack(state: _State, model: Model) -> np.ndarray:
    """The state's parameters as one vector, each on the scale it is extrapolated on (`_em`): the loadings, the log
    noise variances, and where the model has them the log difficulties and their log spread, the propensities, the
    intercept and their log spreads. The responsibilities are not extrapolated: the EM step after a jump computes
    them afresh from where it lands."""
    parts = [state.loadings.ravel(), np.log(state.noise)]
    if isinstance(model.difficulty, ItemDifficulty):
        parts += [state.difficulty.log_d, np.array([math.log(state.difficulty.sd)])]
    if isinstance(model.noise, TwoWayContamination):
        con = state.contamination
        parts += [con.a, con.b, np.array([con.c, math.log(con.sd_a), math.log(con.sd_b)])]
    return np.concatenate(parts)


def _unpacked_spread(v: float) -> float:
    """A spread from its packed log, held in its bounds."""
    b_ = EXTRAPOLATION_BOUND
    return float(np.clip(math.exp(min(max(v, -b_), b_)), SPREAD_FLOOR, SPREAD_CAP))


def _unpack(x: np.ndarray, template: _State, panel: Panel, model: Model) -> _State:
    """`_pack`'s inverse, each coordinate held in its bounds; the responsibilities, the readings and the Laplace
    corrections are the template's (the next EM step recomputes them)."""
    f, n = panel.instruments, panel.items
    b_ = EXTRAPOLATION_BOUND
    k = template.loadings.size
    loadings, x = x[:k].reshape(template.loadings.shape), x[k:]
    noise, x = np.maximum(np.exp(np.clip(x[:f], -b_, b_)), NOISE_FLOOR), x[f:]
    dif, con = template.difficulty, template.contamination
    if isinstance(model.difficulty, ItemDifficulty):
        dif = dif._replace(log_d=np.clip(x[:n], -b_, b_), sd=_unpacked_spread(float(x[n])))
        x = x[n + 1:]
    if isinstance(model.noise, TwoWayContamination):
        con = con._replace(a=x[:f], b=x[f:f + n], c=float(np.clip(x[f + n], -LOGIT_BOUND, LOGIT_BOUND)),
                           sd_a=_unpacked_spread(float(x[f + n + 1])), sd_b=_unpacked_spread(float(x[f + n + 2])))
    return _State(loadings=loadings, noise=noise, difficulty=dif, contamination=con, readings=template.readings)


def _em(panel: Panel, *, model: Model, start: _State, support: CleanSupport, max_iterations: int, tolerance: float
        ) -> tuple[_State, FitRecord]:
    """The EM from `start`, accelerated by SQUAREM (Varadhan and Roland 2008, the S3 step length): from a state, two EM
    steps give the residual r and its change v, the extrapolated state x0 - 2 alpha r + alpha^2 v (alpha = -|r| / |v|,
    at most -1) is stabilised by one more EM step, and it is kept by the rule below; otherwise the two plain steps are.
    Where the EM is exact the objective so never falls. `max_iterations` counts EM steps; the fit stops when one EM step
    moves nothing identified by more than `tolerance` (`_change`) and leaves the instruments `support` flags as they
    were. A flagged instrument's own parameters are left out of the change: they lie on a ridge whose supremum is at
    infinity (`CleanSupport`), where they move every step without end, while everything else, which no longer reads
    them (its loading is 0), settles; the fit stops once it has, and reports the instrument (`FitRecord`)."""
    state = start
    flags = support.flagged(state, panel)
    trace: list[float] = []
    steps = 0
    converged = False
    longest = STEP_GROWTH
    # Where the EM is exact (no mixture, no difficulty) its objective never falls, and a jump is kept only if it does
    # not lower it. Elsewhere the objective holds Laplace and variational terms the steps do not climb exactly (on
    # WMT22 en-de it falls along the plain EM path), and judged by it nearly every jump was refused (540 EM steps for
    # 263 updates): there a jump is kept when one EM step from it moves the state less than the last plain step did,
    # SQUAREM's fixed-point residual rule.
    exact = isinstance(model.noise, Clean) and isinstance(model.difficulty, Homogeneous)
    tried = kept = 0
    while steps < max_iterations:
        one = _step(state, panel, model)
        steps += 1
        now = support.flagged(one, panel)
        held = ~now
        done = bool(np.array_equal(now, flags)) and _change(one, state, held=held) < tolerance
        flags = now
        if done or steps >= max_iterations:
            converged = done
            state = one
            trace.append(_objective(state, panel, model))
            break
        two = _step(one, panel, model)
        steps += 1
        x0, x1, x2 = (_pack(t, model) for t in (state, one, two))
        r, v = x1 - x0, x2 - 2 * x1 + x0
        nv = float(np.linalg.norm(v))
        best, best_obj = two, _objective(two, panel, model)
        if nv > 0 and steps < max_iterations:
            alpha = max(min(-float(np.linalg.norm(r)) / nv, -1.0), -longest)
            if alpha < -1.0:
                steps += 1
                tried += 1
                try:
                    with np.errstate(all="ignore"):
                        landed = _unpack(x0 - 2 * alpha * r + alpha ** 2 * v, two, panel, model)
                        jumped = _step(landed, panel, model)
                        obj = _objective(jumped, panel, model)
                        settled = _change(jumped, landed, held=held) <= _change(two, one, held=held)
                except (np.linalg.LinAlgError, ValueError, FloatingPointError):
                    obj, settled = -math.inf, False
                if math.isfinite(obj) and (obj >= best_obj if exact else settled):
                    best, best_obj = jumped, obj
                    kept += 1
                    longest *= STEP_GROWTH
                else:
                    longest = max(1.0, longest / STEP_GROWTH)
        state = best
        flags = support.flagged(state, panel)
        trace.append(best_obj)
    return state, FitRecord(iterations=steps, converged=converged, objective=tuple(trace), jumps_tried=tried,
                            jumps_kept=kept, not_identified=tuple(int(f) for f in np.flatnonzero(flags)), start=0,
                            start_objectives=(trace[-1],), start_iterations=(steps,))


def _rotated(post: _Posterior, rotation: np.ndarray) -> _Posterior:
    """The posterior's latent moments in a basis the loadings were rotated into: L_new = L_old R, so z_new holds
    L_old z_old = L_new z_new at z_new = R^-1 z_old. The identity when the M-step did not rotate."""
    inv = np.linalg.inv(rotation)
    return post._replace(mean=post.mean @ inv.T, cov=inv @ post.cov @ inv.T, cross=inv @ post.cross)


# -- whether the panel identifies conflict: held-out items, or an information criterion -----------------------------------

def _items(panel: Panel, idx: np.ndarray) -> Panel:
    """The panel's items `idx`, standardised as the whole panel was: a fold of the held-out check."""
    return replace(panel, scores=panel.scores[:, idx], observed=panel.observed[:, idx], y=panel.y[:, idx],
                   covariates=panel.covariates[idx], lower=panel.lower[:, idx], upper=panel.upper[:, idx],
                   censored=panel.censored[:, idx], log_marginal=panel.log_marginal[:, idx])


#: The held-out items' own E-steps (their responsibilities, difficulties and propensities, the training fit's every
#: parameter held) stop when nothing moves by more than this, or after HELD_OUT_STEPS. Exact for a clean,
#: homogeneous model in one step; a numerical tolerance otherwise.
HELD_OUT_TOLERANCE = 1e-8
HELD_OUT_STEPS = 200


def _held_out_marginal(st: _State, *, test: Panel, lmat: np.ndarray, alpha: np.ndarray, shift: np.ndarray
                       ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each held-out item's log marginal density of its scored cells under `st`'s precision and readings (its latents
    integrated, at the training fit's loadings `lmat`), and the cells' latent-predicted mean and variance
    (`_held_out_scores`)."""
    d = lmat.shape[1]
    w = _precision(st, test)
    lam_mat = np.eye(d)[None] + np.einsum("fd,fn,fe->nde", lmat, w, lmat, optimize=True)
    resid = np.where(test.observed, st.readings.mean - alpha[:, None] - shift, 0.0)
    b = np.einsum("fd,fn->nd", lmat, w * resid)
    chol = np.linalg.cholesky(lam_mat)
    cov = _cho_inverse(chol)
    m = np.einsum("nde,ne->nd", cov, b)
    on = w > 0
    log_w = np.where(on, np.log(np.where(on, w, 1.0)), 0.0)
    score = -0.5 * (on.sum(axis=0) * math.log(2 * math.pi) - log_w.sum(axis=0)
                    + 2 * np.log(np.diagonal(chol, axis1=1, axis2=2)).sum(axis=1)
                    + (w * resid ** 2).sum(axis=0) - (b * m).sum(axis=1))
    mean = alpha[:, None] + shift + lmat @ m.T
    var = np.einsum("fd,nde,fe->fn", lmat, cov, lmat, optimize=True)
    return score, mean, var


def _held_out_scores(train: Panel, state: _State, test: Panel, model: Model) -> np.ndarray:
    """Each of `test`'s items' log predictive density of its whole score vector under the fit `state` of `train`: the
    latents integrated exactly (Gaussian given the cells' clean precisions), at the training fit's offsets, covariate
    effects, loadings and noise; the item's own responsibilities, difficulty and propensity found by its E-steps with
    every training parameter held, and integrated by the variational bound and the Laplace corrections the fit's
    objective reads; a censored cell's reading by its truncated normal, so its score is its interval's probability.
    Exact for a clean, homogeneous model of exact scores; the same approximation for every rank otherwise, so two
    ranks' scores compare."""
    post = _posterior(train, y=state.readings.mean, loadings=state.loadings, w=_precision(state, train))
    f, n = test.instruments, test.items
    alpha = _alpha(post, f)[0]
    beta = post.theta[len(post.active):]
    lmat = state.loadings
    con = state.contamination
    con = con._replace(b=np.zeros(n), r=np.where(test.observed, _sigmoid(con.a[:, None] + con.c), 0.0)
                       if isinstance(model.noise, TwoWayContamination) else np.zeros((f, n)), correction=0.0)
    dif = state.difficulty._replace(log_d=np.zeros(n), correction=0.0)
    st = _State(loadings=lmat, noise=state.noise, difficulty=dif, contamination=con,
                readings=_readings(test, mean=np.zeros((f, n)), variance=np.ones((f, n)))[0])
    shift = lmat[:, 0][:, None] * (test.covariates @ beta)[None, :]
    corr_d, corr_b = np.zeros(n), np.zeros(n)
    marginal = functools.partial(_held_out_marginal, test=test, lmat=lmat, alpha=alpha, shift=shift)

    for _ in range(HELD_OUT_STEPS):
        _, mean, var = marginal(st)
        v = _cell_variance(st, test)
        readings, log_z = _readings(test, mean=mean, variance=v)
        e2 = _expected_square(test, readings, _Moments(mean=mean, variance=var))
        log_clean = _log_clean(test, log_z=log_z, mean=mean, spread=var, variance=v)
        r = model.noise.responsibilities(st.contamination, panel=test, log_clean=log_clean)
        clean = np.where(test.observed, 1.0 - r, 0.0)
        new_d, corr_d = model.difficulty.held_out(st.difficulty, weight=clean.sum(axis=0),
                                                  residual=(clean * e2 / st.noise[:, None]).sum(axis=0))
        new_c, corr_b = model.noise.held_out(st.contamination._replace(r=r), panel=test, r=r)
        new = st._replace(difficulty=new_d, contamination=new_c, readings=readings)
        change = max(float(np.abs(new.contamination.r - st.contamination.r).max(initial=0.0)),
                     float(np.abs(new.difficulty.log_d - st.difficulty.log_d).max(initial=0.0)),
                     float(np.abs(new.contamination.b - st.contamination.b).max(initial=0.0)),
                     float(np.abs(new.readings.mean - st.readings.mean).max(initial=0.0)))
        st = new
        if change < HELD_OUT_TOLERANCE:
            break
    score, _, _ = marginal(st)
    return np.asarray(score + _bound_cells(st, test, noise=model.noise).sum(axis=0) + corr_d + corr_b)


class Identification(NamedTuple):
    """How far this panel tells conflict from difficulty (the spec's "Contested is not hard"): conflict is identified
    only where the instruments' disagreement has structure that persists across items, a residual factor.

    `rule` names the rule that decided; `gain` is what the residual factors add (the held-out items' summed log
    predictive density over the rank-0 fit's, or the objective's gain), `threshold` what it must exceed, and
    `standard_error` the gain's (over held-out items; None for a rule without one). `correlation` is the correlation
    across items of the posterior mean of |e_i|^2 (conflict) with the difficulty d_i: near 1, the two are one readout on
    this panel; NaN where the model has no difficulty."""

    rule: str
    gain: float
    threshold: float
    standard_error: float | None
    identified: bool
    correlation: float


class _Fitted(NamedTuple):
    """What an identification rule is given: the panel, the model, the rank-K fit and the rank-0 fit of it, and how to
    fit a panel of items again (the same model and settings)."""

    panel: Panel
    model: Model
    state: _State
    record: FitRecord
    nested: FitRecord
    refit: Callable[[Panel, Model], tuple[_State, FitRecord]]


@runtime_checkable
class IdentificationRule(Protocol):
    """Whether a fit's residual factors are supported by its panel (`fit`'s `identification`)."""

    def identify(self, fitted: _Fitted) -> tuple[str, float, float, float | None]:
        """The rule's name, the gain, the threshold and the gain's standard error (None if it has none)."""
        ...


@dataclass(frozen=True, kw_only=True)
class HeldOutItems(Recordable, namespace="epistemetry"):
    """Identified when the rank-K fit predicts held-out items' scores better than the rank-0 fit: the items split at
    random (from `seed`) into `folds` folds, each fold's items scored (`_held_out_scores`) under both ranks fitted to
    the other folds, and the summed gain in log predictive density positive. Its standard error is over the items.
    Costs `folds` fits of each rank beyond the panel's own."""

    folds: int
    seed: int

    def __post_init__(self) -> None:
        if self.folds < 2:
            raise ValueError(f"a held-out check needs at least 2 folds, got {self.folds}")

    def identify(self, fitted: _Fitted) -> tuple[str, float, float, float | None]:
        n = fitted.panel.items
        if n < self.folds:
            raise ValueError(f"{self.folds} folds of {n} items")
        order = np.random.default_rng(self.seed).permutation(n)
        gains = np.empty(n)
        rank0 = replace(fitted.model, residual=0)
        for fold in np.array_split(order, self.folds):
            train_idx = np.setdiff1d(np.arange(n), fold)
            train, test = _items(fitted.panel, train_idx), _items(fitted.panel, np.sort(fold))
            full, _ = fitted.refit(train, fitted.model)
            none, _ = fitted.refit(train, rank0)
            gains[np.sort(fold)] = (_held_out_scores(train, full, test, fitted.model)
                                    - _held_out_scores(train, none, test, rank0))
        return "held-out items", float(gains.sum()), 0.0, float(math.sqrt(n) * gains.std(ddof=1))


@dataclass(frozen=True, kw_only=True)
class InformationCriterion(Recordable, namespace="epistemetry"):
    """Identified when the rank-K fit's objective exceeds the rank-0 fit's by more than the Bayesian information
    criterion's charge for the residual loadings, (F K - K (K + 1) / 2) / 2 log N. No refit: the two fits `fit` makes
    anyway."""

    def identify(self, fitted: _Fitted) -> tuple[str, float, float, float | None]:
        f, n, k = fitted.panel.instruments, fitted.panel.items, fitted.model.residual
        return ("information criterion", fitted.record.objective[-1] - fitted.nested.objective[-1],
                0.5 * (f * k - k * (k + 1) / 2) * math.log(n), None)


def _same_start(a: _State, b: _State, model: Model) -> bool:
    """Whether two starting states are one: every parameter, responsibility and reading equal."""
    return (np.array_equal(_pack(a, model), _pack(b, model)) and np.array_equal(a.contamination.r, b.contamination.r)
            and np.array_equal(a.readings.mean, b.readings.mean))


def _em_end(panel: Panel, start: _State, *, model: Model, support: CleanSupport, max_iterations: int,
            tolerance: float) -> _State:
    """`_em`'s end state alone: what a start's own fits read (`_from_starts`)."""
    return _em(panel, model=model, start=start, support=support, max_iterations=max_iterations, tolerance=tolerance)[0]


def _from_starts(panel: Panel, model: Model, *, starts: Sequence[Start], support: CleanSupport, max_iterations: int,
                 tolerance: float) -> tuple[_State, FitRecord]:
    """The EM from each of `starts`, the end with the highest objective kept (the first on a tie); a start identical to
    an earlier one shares its run. Each start's own fits (`UndeclaredStart`'s) run from the data's start alone."""
    fitted = functools.partial(_em_end, model=model, support=support, max_iterations=max_iterations,
                               tolerance=tolerance)
    runs: list[tuple[_State, _State, FitRecord]] = []
    for start in starts:
        begin = start.state(panel, model, fitted=fitted)
        same = next((run for run in runs if _same_start(run[0], begin, model)), None)
        runs.append((begin, *same[1:]) if same is not None else
                    (begin, *_em(panel, model=model, start=begin, support=support, max_iterations=max_iterations,
                                 tolerance=tolerance)))
    objectives = tuple(rec.objective[-1] for _, _, rec in runs)
    best = int(np.argmax(objectives))
    _, state, record = runs[best]
    return state, record._replace(start=best, start_objectives=objectives,
                                  start_iterations=tuple(rec.iterations for _, _, rec in runs))


def fit(panel: Panel, *, model: Model, orientation: Orientation, identification: HeldOutItems | InformationCriterion,
        starts: Sequence[Start], support: CleanSupport, max_iterations: int, tolerance: float) -> PanelFit:
    """The mode, by variational EM: each iteration the latent posterior given the responsibilities (exact), the
    responsibilities from it (the E-step), then the loadings and noise, the difficulties and the propensities (their
    M-steps). It stops when no identified loading, noise variance, log difficulty or responsibility moves by more than
    `tolerance` in an iteration (standardised units) and the instruments `support` finds not identified hold still
    (`_em`), or after `max_iterations`. It runs from each of `starts` and keeps the end with the highest objective
    (`FitRecord.start`); the likelihood has more than one mode where a bound is declared (spec §8, decision 15), and
    which is higher varies by panel.

    A model with residual factors is also fitted without them (rank 0, the same noise and difficulty, starts and
    support), and the `identification` rule says whether the panel's disagreement has the persistent structure
    conflict needs (`PanelFit.identification`); where it has not, the verdict reads the rank-0 fit: a residual factor
    the panel does not support is fitted anyway, to whatever it can absorb (one instrument's own noise, a Heywood
    case), and the scores read through it are worse. The rule is unused at rank 0; its refits run every start too."""
    if not max_iterations > 0:
        raise ValueError(f"max_iterations must be positive, got {max_iterations}")
    if not (math.isfinite(tolerance) and tolerance > 0):
        raise ValueError(f"the tolerance must be positive and finite, got {tolerance}")
    starts = tuple(starts)
    if not starts:
        raise ValueError("a fit needs at least one start")

    refit = functools.partial(_from_starts, starts=starts, support=support, max_iterations=max_iterations,
                              tolerance=tolerance)
    state, record = refit(panel, model)
    nested = (fit(panel, model=replace(model, residual=0), orientation=orientation, identification=identification,
                  starts=starts, support=support, max_iterations=max_iterations, tolerance=tolerance)
              if model.residual else None)
    decided = (identification.identify(_Fitted(panel=panel, model=model, state=state, record=record,
                                               nested=nested.record, refit=refit))
               if nested is not None else None)
    if orientation.flipped(state.loadings[:, 0]):
        flip = state.loadings.copy()
        flip[:, 0] = -flip[:, 0]
        state = state._replace(loadings=flip)
    return PanelFit(panel=panel, model=model, state=state, record=record, nested=nested, decided=decided)


# -- the readouts -------------------------------------------------------------------------------------------------------

#: Why the mode gives no interval (measured 2026-11-02 on panels drawn from the prior: 6, 12 and 30 instruments by 30
#: to 3000 items, 6 to 12 panels a cell). Its 90% intervals covered 0.58 to 0.89 and its 95% ones 0.62 to 0.93, never
#: nominal: they hold the loadings at their mode, whose scale is known only to about 1/sqrt(2N), which moves every
#: score by about |q| / sqrt(2N), and on some panels the mode is a degenerate one (an instrument's noise at its floor,
#: the cells disagreeing with it charged to contamination) with intervals a tenth the width they need.
MODE_INTERVALS = NotCalibrated(reason="the mode's intervals hold its hyperparameters fixed and covered below nominal "
                                      "at every panel size measured (90%: 0.58-0.89); read intervals from a posterior "
                                      "that passed its MixingGate (sample, sample_gated)")


@dataclass(frozen=True, eq=False, kw_only=True)
class PanelVerdict:
    """The panel's verdict on each item, and what it says of each instrument and cell: the arm `panel.Consensus` is
    compared against (the panel-evaluation spec, §3). Per item, `score` is the posterior mean of its quality q_i (the
    unit prior variance's scale), `lower` and `upper` its central interval at `level`, `confidence` its posterior
    precision, `conflict` its weight on the residual factors, the posterior mean of |e_i|^2 (the instruments split
    along an axis the panel shows on other items; 1 per factor on a typical item), or `NotIdentified` where the model
    has no residual factor or the panel's disagreement does not support one, and `difficulty` d_i (the instruments
    scatter with no axis). Per
    instrument, `reliability` is its R^2 against the quality on its clean readings (how good it is when it works),
    `expected_reliability` the reliability of one of its scores with its junk counted, (1 - pi_bar_f) times that
    (`_junk_share`), and `propensity` its prior probability of failing on a typical item, sigmoid(a_f + c). Per cell,
    `anomaly` is its posterior probability of contamination (NaN where not scored). `not_identified` names each
    instrument the fit's `CleanSupport` found not identified, and why: its reliability, expected reliability and
    propensity are NaN, and its cells' anomaly too, since each reads its two components with their roles swapped (the
    items' scores do not read it: its loading is 0). Not comparable with `==`: it holds arrays."""

    score: Float[np.ndarray, "N"]
    lower: Float[np.ndarray, "N"] | NotCalibrated
    upper: Float[np.ndarray, "N"] | NotCalibrated
    level: float
    confidence: Float[np.ndarray, "N"]
    conflict: Float[np.ndarray, "N"] | NotIdentified
    difficulty: Float[np.ndarray, "N"]
    item_propensity: Float[np.ndarray, "N"]      #: b_i, the item's logit shift toward defeating instruments
    reliability: Float[np.ndarray, "F"]
    expected_reliability: Float[np.ndarray, "F"]
    propensity: Float[np.ndarray, "F"]
    anomaly: Float[np.ndarray, "F N"]
    not_identified: Mapping[int, NotIdentified]


def _junk_share(logit: Float[np.ndarray, "F N"], observed: np.ndarray) -> Float[np.ndarray, "F"]:
    """pi_bar_f: each instrument's prior contamination probability sigmoid(a_f + b_i + c) averaged over the items it
    scored, its item effects at theirs: the share of its scores on this panel the model expects to be junk. The
    empirical average over the items it scored rather than over the items' prior N(0, s_b^2), since the readout is of
    this panel's scores; the prior rather than the cells' posterior responsibilities, which it tracks (the propensities'
    M-step matches the two up to the a_f prior's shrinkage), since it is the instrument's parameter rather than a
    count of its cells. 0 for an instrument with no scored item."""
    p = np.where(observed, _sigmoid(logit), 0.0)
    return np.asarray(p.sum(axis=1) / np.maximum(observed.sum(axis=1), 1))


class LooPrediction(NamedTuple):
    """Instrument g's scores predicted from the other instruments alone (its own parameters from the fit), on its own
    scale: each item's predictive mean and variance under its clean component, and the quality's posterior mean and
    variance from the others."""

    mean: Float[np.ndarray, "N"]
    variance: Float[np.ndarray, "N"]
    quality: Float[np.ndarray, "N"]
    quality_variance: Float[np.ndarray, "N"]


@dataclass(frozen=True, eq=False, kw_only=True)
class PanelFit:
    """A fitted panel model (`fit`): its parameters on each instrument's own scale, its verdict, and its
    leave-one-instrument-out predictions. Not comparable with `==`: it holds arrays."""

    panel: Panel
    model: Model
    state: _State
    record: FitRecord
    nested: PanelFit | None                      #: the rank-0 fit of the same panel, for a model with residual factors
    decided: tuple[str, float, float, float | None] | None   #: the identification rule's reading, with `nested`

    @property
    def _post(self) -> _Posterior:
        return _posterior(self.panel, y=self.state.readings.mean, loadings=self.state.loadings,
                          w=_precision(self.state, self.panel))

    @property
    def loadings(self) -> Float[np.ndarray, "F D"]:
        """Each instrument's loading on the quality, then on each family's residual factor, on its own scale."""
        return np.asarray(self.state.loadings * self.panel.scale[:, None])

    @property
    def noise_sd(self) -> Float[np.ndarray, "F"]:
        """sigma_f on its own scale: its clean noise sd on an item of difficulty 1."""
        return np.asarray(np.sqrt(self.state.noise) * self.panel.scale)

    @property
    def offsets(self) -> Float[np.ndarray, "F"]:
        """alpha_f on its own scale: its score of an item at quality 0 (the posterior mean)."""
        a_mean, _, _ = _alpha(self._post, self.panel.instruments)
        return np.asarray(self.panel.centre + self.panel.scale * a_mean)

    @property
    def covariate_effects(self) -> Float[np.ndarray, "p"]:
        """beta, on the quality's scale (the covariates centred)."""
        post = self._post
        return np.asarray(post.theta[len(post.active):])

    @property
    def restricted(self) -> float:
        """The restricted log-likelihood at the effective precisions (the Gaussian part of the objective), on the
        instruments' own scales: the standardised one less the Jacobian of the standardisation."""
        post = self._post
        jac = float((self.panel.observed.sum(axis=1) * np.log(self.panel.scale)).sum())
        # The flat columns are reparameterised too: alpha_f's scale multiplies |X' Sigma^-1 X| by 1/scale_f^2 each.
        jac -= float(np.log(self.panel.scale[post.active]).sum())
        return post.restricted - jac

    @property
    def selected(self) -> PanelFit:
        """The fit the readouts read: this one, unless it has residual factors the panel does not support
        (`identification`), when it is the rank-0 fit."""
        ident = self.identification()
        if ident is None or ident.identified or self.nested is None:
            return self
        return self.nested

    def verdict(self, *, level: float) -> PanelVerdict:
        """Every readout at the mode of the selected fit (`selected`). No interval (`MODE_INTERVALS`, `NotCalibrated`):
        the mode's measured coverage is below nominal at every panel size tried; `confidence`, the posterior precision
        of q_i at the mode, is a ranking of the items' certainty, not a calibrated variance. `level` is recorded with
        the verdict and checked, so a caller states it for the verdict a posterior gives. Conflict is
        `NotIdentified` for a model with no residual factor, and for one whose residual factors the panel does not
        support (the scores then the rank-0 fit's)."""
        if not 0 < level < 1:
            raise ValueError(f"the interval's level is a probability in (0, 1), got {level}")
        ident = self.identification()
        if ident is not None and not ident.identified and self.nested is not None:
            return self.nested._verdict(level=level, conflict=NotIdentified(
                reason=f"by {ident.rule}, the residual factors gain {ident.gain:.3g}, not more than "
                       f"{ident.threshold:.3g}:"
                       " the disagreement has no persistent structure, so the rank-0 fit is read"))
        if ident is None:
            return self._verdict(level=level, conflict=NotIdentified(
                reason="the model has no residual factor, so every disagreement is difficulty"))
        post = self._post
        cols = list(self.model.conflicting)
        return self._verdict(level=level, conflict=(post.mean[:, cols] ** 2
                                                    + np.diagonal(post.cov, axis1=1, axis2=2)[:, cols]).sum(axis=1))

    def _verdict(self, *, level: float, conflict: Float[np.ndarray, "N"] | NotIdentified) -> PanelVerdict:
        panel, st = self.panel, self.state
        post = self._post
        sd = np.sqrt(post.cov[:, 0, 0])
        score = post.mean[:, 0]
        con = st.contamination
        d = np.exp(st.difficulty.log_d)
        lam = st.loadings[:, 0]
        beta = post.theta[len(post.active):]
        var_q = 1.0 + float(np.var(panel.covariates @ beta)) if len(beta) else 1.0
        shared = lam ** 2 * var_q
        reliability = shared / (shared + (st.loadings[:, 1:] ** 2).sum(axis=1) + st.noise * float(d.mean()))
        contaminated = isinstance(self.model.noise, TwoWayContamination)
        propensity = _sigmoid(con.a + con.c) if contaminated else np.zeros(panel.instruments)
        junk = (_junk_share(con.a[:, None] + con.b[None, :] + con.c, panel.observed) if contaminated
                else np.zeros(panel.instruments))
        swapped = np.zeros(panel.instruments, dtype=bool)
        swapped[list(self.record.not_identified)] = True
        reason = NotIdentified(reason="its clean component explains almost none of its scores off its declared bounds "
                                      "(CleanSupport): its components' roles are swapped")
        return PanelVerdict(
            score=score, lower=MODE_INTERVALS, upper=MODE_INTERVALS, level=level, confidence=1.0 / sd ** 2,
            conflict=conflict, difficulty=d, item_propensity=con.b.copy(),
            reliability=np.where(swapped, np.nan, reliability),
            expected_reliability=np.where(swapped, np.nan, (1.0 - junk) * reliability),
            propensity=np.where(swapped, np.nan, propensity),
            anomaly=np.where(panel.observed & ~swapped[:, None], con.r, np.nan),
            not_identified={f: reason for f in self.record.not_identified})

    def identification(self) -> Identification | None:
        """Whether this panel identifies conflict apart from difficulty (`Identification`), as the fit's rule decided;
        None for a model with no residual factor, which cannot."""
        if self.decided is None:
            return None
        rule, gain, threshold, se = self.decided
        post = self._post
        cols = list(self.model.conflicting)
        e2 = (post.mean[:, cols] ** 2 + np.diagonal(post.cov, axis1=1, axis2=2)[:, cols]).sum(axis=1)
        log_d = self.state.difficulty.log_d
        corr = (float(np.corrcoef(e2, np.exp(log_d))[0, 1]) if isinstance(self.model.difficulty, ItemDifficulty)
                and np.std(log_d) > 0 and np.std(e2) > 0 else math.nan)
        return Identification(rule=rule, gain=gain, threshold=threshold, standard_error=se, identified=gain > threshold,
                              correlation=corr)

    def loo(self, instrument: int) -> LooPrediction:
        """Instrument `instrument`'s scores predicted from the others: the latent posterior with its cells removed,
        every other cell at its fitted responsibility and every parameter at the fit's (a Gaussian conditional of the
        one fit, exact: no refit)."""
        panel, st = self.panel, self.state
        if not 0 <= instrument < panel.instruments:
            raise ValueError(f"instrument {instrument} is not one of 0..{panel.instruments - 1}")
        w = _precision(st, panel)
        w[instrument] = 0.0
        post = _posterior(panel, y=st.readings.mean, loadings=st.loadings, w=w)
        a_mean, _, _ = _alpha(self._post, panel.instruments)
        lf = st.loadings[instrument]
        mean = a_mean[instrument] + post.mean @ lf
        var = np.einsum("d,nde,e->n", lf, post.cov, lf,
                        optimize=True) + st.noise[instrument] * np.exp(st.difficulty.log_d)
        s = panel.scale[instrument]
        return LooPrediction(mean=panel.centre[instrument] + s * mean, variance=s ** 2 * var,
                             quality=post.mean[:, 0], quality_variance=post.cov[:, 0, 0])


def without(panel: Panel, instruments: Sequence[int]) -> Panel:
    """The panel with `instruments` removed, standardised as `panel` was (each kept instrument's centre and scale):
    what a refit without them reads, for checking a leave-one-out conditional against one."""
    keep = np.setdiff1d(np.arange(panel.instruments), np.asarray(instruments, dtype=np.int64))
    return replace(panel, scores=panel.scores[keep], observed=panel.observed[keep], centre=panel.centre[keep],
                   scale=panel.scale[keep], y=panel.y[keep], scales=tuple(panel.scales[k] for k in keep),
                   lower=panel.lower[keep], upper=panel.upper[keep], censored=panel.censored[keep],
                   log_marginal=panel.log_marginal[keep])


# -- the full posterior, by NUTS ----------------------------------------------------------------------------------------

@dataclass(frozen=True, kw_only=True)
class SpreadPrior(Recordable, namespace="epistemetry"):
    """A spread's penalised-complexity prior (Simpson et al. 2017; `stats.priors.pc_rate`, as `models.spread_priors`
    uses it): exponential, its rate set by one statement a reader can check, P(spread > upper) = tail. It shrinks
    toward the simpler model, the term absent, unless the data demand otherwise."""

    upper: float
    tail: float

    def __post_init__(self) -> None:
        pc_rate(self.upper, self.tail)

    @property
    def rate(self) -> float:
        return pc_rate(self.upper, self.tail)


@dataclass(frozen=True, kw_only=True)
class PanelPrior(Recordable, namespace="epistemetry"):
    """The priors the full posterior needs (the mode's offsets and covariate effects are flat, and its loadings and
    noise have none), in standardised units, every value stated by the caller and recorded with each posterior
    (`PanelPosterior.record`):
    - offsets alpha_f ~ N(0, offset_sd^2); every loading, on the quality and on the residual factors,
      N(0, loading_sd^2) independently (a prior the latents' rotations leave alone, so each draw is canonicalised as
      the mode is); covariate effects N(0, covariate_sd^2); log sigma_f ~ N(log_noise_mean, log_noise_sd^2);
    - the random effects' spreads penalised-complexity (`SpreadPrior`): the log difficulties' (`difficulty`),
      the instruments' propensities' (`instrument_propensity`) and the items' (`item_propensity`), each shrunk toward
      the model without the term; the propensities' intercept c ~ N(intercept_mean, intercept_sd^2).
    The noise sds keep a log-normal prior rather than a penalised-complexity one: a noise sd of zero is not a simpler
    model the panel could be, but an instrument equal to the latent."""

    offset_sd: float
    loading_sd: float
    covariate_sd: float
    log_noise_mean: float
    log_noise_sd: float
    difficulty: SpreadPrior
    instrument_propensity: SpreadPrior
    item_propensity: SpreadPrior
    intercept_mean: float
    intercept_sd: float

    def __post_init__(self) -> None:
        positive = {"offset_sd": self.offset_sd, "loading_sd": self.loading_sd, "covariate_sd": self.covariate_sd,
                    "log_noise_sd": self.log_noise_sd, "intercept_sd": self.intercept_sd}
        for name, v in positive.items():
            if not (math.isfinite(v) and v > 0):
                raise ValueError(f"the prior's {name} must be positive and finite, got {v}")
        for name, v in {"log_noise_mean": self.log_noise_mean, "intercept_mean": self.intercept_mean}.items():
            if not math.isfinite(v):
                raise ValueError(f"the prior's {name} must be finite, got {v}")


@dataclass(frozen=True, kw_only=True)
class PanelSampling(Recordable, namespace="epistemetry"):
    """NUTS's run: `chains` chains of `warmup` adapting iterations and `draws` kept ones, at `target_accept` and a tree
    depth of at most `max_depth` (`stats.nuts.run_chain`)."""

    chains: int
    warmup: int
    draws: int
    target_accept: float
    max_depth: int


@dataclass(frozen=True, kw_only=True)
class MixingGate(Recordable, namespace="epistemetry"):
    """What a posterior must pass before any interval is read from it (`PanelPosterior.verdict`): on every reported
    quantity, split R-hat at most `r_hat_max` and bulk effective sample size at least `bulk_ess_min`
    (`stats.diagnostics`), and at most `max_divergences` divergent transitions. Each bound decides whether a verdict
    is given, so each is stated where the caller is configured (the owner's, 2026-11-02: 1.05 and 100)."""

    r_hat_max: float
    bulk_ess_min: float
    max_divergences: int


class NotMixed(ValueError):
    """A posterior that failed its `MixingGate`: no interval is read from it. `failing` names each quantity that
    failed and how."""

    def __init__(self, failing: tuple[str, ...]) -> None:
        self.failing = failing
        super().__init__("the chains did not mix, so no interval is reported: " + "; ".join(failing))


class _Layout(NamedTuple):
    """Where each parameter sits in NUTS's flat vector, resolved once from the model (the parts it has)."""

    instruments: int
    items: int
    latents: int                                 #: D = 1 + families + K
    free: tuple[int, ...]                        #: the quality's and the free residual factors' columns
    conflicting: tuple[int, ...]                 #: the free residual factors' columns
    pattern: np.ndarray                          #: (F, D) bool, which latents each instrument loads on
    covariates: int
    difficulty: bool
    contamination: bool

    def size(self) -> int:
        f, n, d, p = self.instruments, self.items, self.latents, self.covariates
        return (n * d + f + p + f * d + f + ((n + 1) if self.difficulty else 0)
                + ((f + n + 3) if self.contamination else 0))

    def slices(self) -> dict[str, slice]:
        """Each part's place in the flat vector, in order."""
        f, n, d, p = self.instruments, self.items, self.latents, self.covariates
        sizes = [("delta", n * d), ("alpha", f), ("beta", p), ("loadings", f * d), ("log_sigma", f)]
        if self.difficulty:
            sizes += [("t", n), ("log_sd_d", 1)]
        if self.contamination:
            sizes += [("a", f), ("b", n), ("c", 1), ("log_sd_a", 1), ("log_sd_b", 1)]
        out, k = {}, 0
        for name, m in sizes:
            out[name] = slice(k, k + m)
            k += m
        return out

    def split(self, x: np.ndarray) -> dict[str, np.ndarray]:
        return {name: x[..., at] for name, at in self.slices().items()}


class _Cells(NamedTuple):
    """The model's derived quantities at one point of the flat vector (`_cells`)."""

    z: np.ndarray                                #: (N, D) each item's latents, the covariates' effect on the first
    alpha: np.ndarray                            #: (F,) the offsets, unsheared
    loadings: np.ndarray                         #: (F, D) the loadings, unscaled
    centred: np.ndarray                          #: (N, D) the latents, centred
    spread: np.ndarray                           #: (D,) each latent's root mean square, centred
    d_eta: np.ndarray                            #: (F, N) each cell's clean log density's derivative in its predictor
    d_logv: np.ndarray                           #: (F, N) and in its log noise variance
    logit: np.ndarray                            #: (F, N) its contamination logit
    total: np.ndarray                            #: (F, N) its log density, the contamination marginalised
    share: np.ndarray                            #: (F, N) its clean share


def _cells(layout: _Layout, panel: Panel, v: Mapping[str, np.ndarray]) -> _Cells:
    """The model's derived quantities at the flat vector's parts `v` (`_Layout.split`): each item's latents, each
    cell's contamination logit, and each cell's log density (its interval's log probability where censored), its
    derivatives in the predictor and the log variance, and its clean share."""
    f, n, d = layout.instruments, layout.items, layout.latents
    delta = v["delta"].reshape(n, d)
    z = delta.copy()
    z[:, 0] += panel.covariates @ v["beta"]
    # The rescaled loadings and sheared offsets (`_Density`): L = L~ / s(delta), alpha = alpha~ - L mean(delta).
    centred = delta - delta.mean(axis=0)
    spread = np.sqrt((centred ** 2).mean(axis=0))
    lmat = np.where(layout.pattern, v["loadings"].reshape(f, d) / spread[None, :], 0.0)
    alpha = v["alpha"] - lmat @ delta.mean(axis=0)
    eta = alpha[:, None] + lmat @ z.T
    log_v = 2 * v["log_sigma"][:, None] + np.zeros((1, n))
    if layout.difficulty:
        log_v = log_v + math.exp(float(v["log_sd_d"][0])) * v["t"][None, :]
    var = np.exp(log_v)
    res = panel.y - eta
    clean = -0.5 * (math.log(2 * math.pi) + log_v + res ** 2 / var)
    # d clean / d eta and d clean / d log v: for a censored cell, of the log probability of its interval.
    d_eta, d_logv = res / var, -0.5 + 0.5 * res ** 2 / var
    c_ = panel.censored
    if c_.any():
        sd = np.sqrt(np.where(c_, var, 1.0))
        a = (np.where(c_, panel.lower, -1.0) - np.where(c_, eta, 0.0)) / sd
        b = (np.where(c_, panel.upper, 1.0) - np.where(c_, eta, 0.0)) / sd
        log_z = _log_interval(a, b)
        pa, pb = np.exp(_log_phi(a) - log_z), np.exp(_log_phi(b) - log_z)
        ta = np.where(np.isfinite(a), np.where(np.isfinite(a), a, 0.0) * pa, 0.0)
        tb = np.where(np.isfinite(b), np.where(np.isfinite(b), b, 0.0) * pb, 0.0)
        clean = np.where(c_, log_z, clean)
        d_eta = np.where(c_, (pa - pb) / sd, d_eta)
        d_logv = np.where(c_, 0.5 * (ta - tb), d_logv)
    if layout.contamination:
        logit = (math.exp(float(v["log_sd_a"][0])) * v["a"][:,
                                                            None] + math.exp(float(v["log_sd_b"][0])) * v["b"][None, :]
                 + float(v["c"][0]))
        log_p, log_q = -np.logaddexp(0.0, -logit), -np.logaddexp(0.0, logit)
        a_ = log_q + clean
        b_ = log_p + panel.log_marginal
        total = np.logaddexp(a_, b_)
        share = np.exp(a_ - total)
    else:
        logit = np.zeros_like(eta)
        total, share = clean, np.ones_like(eta)
    return _Cells(z=z, alpha=alpha, loadings=lmat, centred=centred, spread=spread, d_eta=d_eta, d_logv=d_logv,
                  logit=logit, total=total, share=share)


@dataclass(frozen=True, eq=False, kw_only=True)
class _Density:
    """NUTS's target: the log posterior density (up to a constant) on the flat vector and its gradient, for one panel,
    model layout and prior. The contamination is marginalised cell by cell, every spread on the log scale with its Jacobian, the difficulties and propensities
    non-centred, and the offsets sheared (below). A leapfrog step far into a tail can overflow a variance; the density
    there is -inf or NaN, which the sampler counts as a divergence, so the overflow is not warned of.

    **The shear.** The likelihood is unchanged when every item's latents move by m and every offset by -L m: only the
    priors (delta ~ N(0, I), alpha ~ N(0, offset_sd^2)) pin that direction, so it is a long ridge in (alpha, delta)
    that NUTS with a diagonal mass matrix crosses slowly (measured: the clean one-factor model's latents and offsets at
    effective sample sizes of 38 to 72 from 800 draws, every spread above 90). The sampled offsets are
    alpha~ = alpha + L mean(delta), a shear with unit Jacobian: the likelihood reads alpha~ and the centred latents, and
    the ridge's direction enters only the priors.

    **The rescaling.** Likewise L_fk delta_ik is unchanged when latent k's scores grow by s and its loadings shrink by
    s: a curved ridge (a hyperbola in each loading and the scores' scale). The sampled loadings are L~ = L s(delta),
    s_k the root mean square of latent k's centred scores, with log Jacobian -F sum_k log s_k: the likelihood reads
    L~ and the scores' direction, and their scale enters only the priors.

    **The priors on the vector's own coordinates** (the latents, covariate effects, log noise sds, the non-centred
    difficulties and propensities, the intercept, the off-pattern loadings, and each spread's log) are arrays over it,
    built once (`of`): a diagonal normal, and the spreads' penalised-complexity priors. The offsets' and on-pattern
    loadings' priors are on what the shear and rescaling derive, so they are written out."""

    layout: _Layout
    prior: PanelPrior
    panel: Panel
    mean: np.ndarray                             #: each coordinate's normal prior's mean
    precision: np.ndarray                        #: and its precision, 0 where it has none
    spreads: np.ndarray                          #: the log spreads' coordinates
    rates: np.ndarray                            #: their penalised-complexity priors' rates

    @classmethod
    def of(cls, *, layout: _Layout, prior: PanelPrior, panel: Panel) -> _Density:
        at = layout.slices()
        mean, precision = np.zeros(layout.size()), np.zeros(layout.size())
        normal = [("delta", 0.0, 1.0), ("beta", 0.0, prior.covariate_sd),
                  ("log_sigma", prior.log_noise_mean, prior.log_noise_sd)]
        spread = []
        if layout.difficulty:
            normal.append(("t", 0.0, 1.0))
            spread.append(("log_sd_d", prior.difficulty))
        if layout.contamination:
            normal += [("a", 0.0, 1.0), ("b", 0.0, 1.0), ("c", prior.intercept_mean, prior.intercept_sd)]
            spread += [("log_sd_a", prior.instrument_propensity), ("log_sd_b", prior.item_propensity)]
        for name, m, sd in normal:
            mean[at[name]], precision[at[name]] = m, sd ** -2.0
        # An off-pattern entry of L~ reaches neither the likelihood nor the loadings' prior: a standard normal keeps the
        # sampler's target proper there (it is drawn from that and read by nothing).
        precision[at["loadings"]] = np.where(layout.pattern.ravel(), 0.0, 1.0)
        return cls(layout=layout, prior=prior, panel=panel, mean=mean, precision=precision,
                   spreads=np.array([at[name].start for name, _ in spread], dtype=np.int64),
                   rates=np.array([p.rate for _, p in spread]))

    def __call__(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        """A leapfrog step far into a tail can overflow a variance; the density there is -inf or NaN, which the sampler
        counts as a divergence, so the overflow is not warned of."""
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            return self._at(x)

    def _at(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        layout, prior, panel = self.layout, self.prior, self.panel
        at = layout.slices()
        v = {name: x[where] for name, where in at.items()}
        c = _cells(layout, panel, v)
        o = panel.observed
        f, n, d = layout.instruments, layout.items, layout.latents
        grad = np.zeros_like(x)
        lp = float(np.where(o, c.total, 0.0).sum())
        share = np.where(o, c.share, 0.0)
        g_eta = share * c.d_eta
        g_logv = share * c.d_logv
        lmat, z, alpha, centred, spread = c.loadings, c.z, c.alpha, c.centred, c.spread
        # The gradient in the actual offsets and loadings, the likelihood's and their priors'; the shear and the
        # rescaling carry it to alpha~, L~ and delta, with the rescaling's log Jacobian, -F sum_k log s_k.
        g_alpha = g_eta.sum(axis=1) - alpha / prior.offset_sd ** 2
        lp += float(-0.5 * ((alpha / prior.offset_sd) ** 2).sum())
        lp += float(-0.5 * ((lmat / prior.loading_sd) ** 2).sum()) - f * float(np.log(spread).sum())
        mean_delta = v["delta"].reshape(n, d).mean(axis=0)
        g_l = g_eta @ z - np.outer(g_alpha, mean_delta) - lmat / prior.loading_sd ** 2
        g_z = g_eta.T @ lmat
        through_spread = -(g_l * lmat).sum(axis=0) / spread - f / spread    # d/ds_k of the loadings' and Jacobian's
        grad[at["alpha"]] = g_alpha
        grad[at["loadings"]] = np.where(layout.pattern, g_l / spread[None, :], 0.0).ravel()
        grad[at["delta"]] = (g_z - (lmat.T @ g_alpha)[None, :] / n
                             + centred * (through_spread / (n * spread))[None, :]).ravel()
        grad[at["beta"]] = panel.covariates.T @ g_z[:, 0]
        grad[at["log_sigma"]] = 2 * g_logv.sum(axis=1)
        if layout.difficulty:
            sd = math.exp(float(v["log_sd_d"][0]))
            g_t = g_logv.sum(axis=0)
            grad[at["t"]] = sd * g_t
            grad[at["log_sd_d"]] = sd * float(v["t"] @ g_t)
        if layout.contamination:
            g_logit = np.where(o, (1 - c.share) - _sigmoid(c.logit), 0.0)
            sa, sb = math.exp(float(v["log_sd_a"][0])), math.exp(float(v["log_sd_b"][0]))
            ga, gb = g_logit.sum(axis=1), g_logit.sum(axis=0)
            grad[at["a"]], grad[at["b"]] = sa * ga, sb * gb
            grad[at["c"]] = g_logit.sum()
            grad[at["log_sd_a"]] = sa * float(v["a"] @ ga)
            grad[at["log_sd_b"]] = sb * float(v["b"] @ gb)
        dx = x - self.mean
        lp += -0.5 * float(self.precision @ dx ** 2)
        grad -= self.precision * dx
        # Each spread's exponential prior on its log, the Jacobian included.
        s = np.exp(x[self.spreads])
        lp += float((x[self.spreads] - self.rates * s).sum())
        grad[self.spreads] += 1.0 - self.rates * s
        return lp, grad


def _layout(panel: Panel, model: Model) -> _Layout:
    return _Layout(instruments=panel.instruments, items=panel.items, latents=model.latents, free=model.free,
                   conflicting=model.conflicting, pattern=model.pattern(panel.instruments),
                   covariates=panel.covariates.shape[1], difficulty=isinstance(model.difficulty, ItemDifficulty),
                   contamination=isinstance(model.noise, TwoWayContamination))


def _start_vector(layout: _Layout, fit_: PanelFit) -> np.ndarray:
    """NUTS's start: the mode's parameters and latent means (the spreads at least a tenth, so the non-centred effects
    start finite)."""
    st, post = fit_.state, fit_._post
    f, n = layout.instruments, layout.items
    z = post.mean.copy()
    z[:, 0] -= fit_.panel.covariates @ fit_.covariate_effects
    sheared = _alpha(post, f)[0] + st.loadings @ z.mean(axis=0)
    spread = np.sqrt(((z - z.mean(axis=0)) ** 2).mean(axis=0))
    parts = [z.ravel(), sheared, fit_.covariate_effects, (st.loadings * spread[None, :]).ravel(),
             0.5 * np.log(st.noise)]
    if layout.difficulty:
        sd = max(st.difficulty.sd, 0.1)
        parts += [st.difficulty.log_d / sd, np.array([math.log(sd)])]
    if layout.contamination:
        con = st.contamination
        sa, sb = max(con.sd_a, 0.1), max(con.sd_b, 0.1)
        parts += [con.a / sa, con.b / sb, np.array([max(con.c, -10.0), math.log(sa), math.log(sb)])]
    return np.concatenate(parts)


def _by_chain(draws_: list[np.ndarray], *, chains: int, draws: int) -> np.ndarray:
    """A quantity's draws, stacked in chain order, as (chains, draws, ...)."""
    a = np.stack(draws_)
    return a.reshape(chains, draws, *a.shape[1:])


def _pooled(a: np.ndarray) -> np.ndarray:
    """(chains, draws, ...) as one run of draws: (chains * draws, ...)."""
    return a.reshape(-1, *a.shape[2:])


def _chain(seed: np.random.SeedSequence, *, logp_grad: LogpGrad, start: np.ndarray, sampling: PanelSampling
           ) -> ChainResult:
    """One of `sample`'s chains, from its own seed: a module-level function, so a process pool can run it."""
    return run_chain(logp_grad, start, warmup=sampling.warmup, draws=sampling.draws, seed=seed,
                     target_accept=sampling.target_accept, max_depth=sampling.max_depth)


def sample(panel: Panel, *, model: Model, prior: PanelPrior, sampling: PanelSampling, orientation: Orientation,
           seed: int, start: PanelFit, pool: Pool = SERIAL) -> PanelPosterior:
    """The full posterior by NUTS (`stats.nuts`), for panels small enough (a few dozen instruments, a few thousand
    items): every parameter and latent at once, the contamination marginalised per cell, every chain started at the
    mode `start` (a fit of the same panel and model). Each draw is canonicalised as the mode is (`_canonical`, then the
    orientation), which the likelihood and the prior both leave invariant. Deterministic given `seed`, wherever `pool` runs the chains (each from its own child of
    `seed`)."""
    if start.panel is not panel or start.model != model:
        raise ValueError("the start must be a fit of this panel and model")
    layout = _layout(panel, model)
    x0 = _start_vector(layout, start)
    logp_grad = _Density.of(layout=layout, prior=prior, panel=panel)
    seeds = np.random.SeedSequence(seed).spawn(sampling.chains)
    chains = pool.map(functools.partial(_chain, logp_grad=logp_grad, start=x0, sampling=sampling), seeds)
    return PanelPosterior(panel=panel, model=model, prior=prior, sampling=sampling, layout=layout,
                          orientation=orientation, draws=np.stack([c.draws for c in chains]),
                          divergences=sum(c.divergences for c in chains), seed=seed)


def sample_gated(panel: Panel, *, model: Model, prior: PanelPrior, sampling: PanelSampling, orientation: Orientation,
                 seed: int, start: PanelFit, gate: MixingGate, attempts: int, pool: Pool = SERIAL) -> PanelPosterior:
    """`sample`, and while the posterior fails `gate`, again at twice the warmup and draws (each run's seed its own,
    derived from `seed` and the attempt), up to `attempts` runs: the remedy for chains that mix slowly is longer
    chains. Raises `NotMixed` with the last run's failures when none passes."""
    if attempts < 1:
        raise ValueError(f"attempts is a number of runs, at least 1; got {attempts}")
    failing: tuple[str, ...] = ()
    for attempt in range(attempts):
        run = replace(sampling, warmup=sampling.warmup * 2 ** attempt, draws=sampling.draws * 2 ** attempt)
        run_seed = seed if attempt == 0 else int(np.random.SeedSequence([seed, attempt]).generate_state(1)[0])
        post = sample(panel, model=model, prior=prior, sampling=run, orientation=orientation, seed=run_seed,
                      start=start, pool=pool)
        failing = post.mixing(gate)
        if not failing:
            return post
    raise NotMixed(failing)


class _Drawn(NamedTuple):
    """Each draw's readouts, canonicalised and oriented: (chains, draws, ...)."""

    quality: np.ndarray                          #: (c, s, N)
    conflict: np.ndarray                         #: (c, s, N), |e_i|^2
    log_d: np.ndarray                            #: (c, s, N)
    loadings: np.ndarray                         #: (c, s, F, D)
    log_sigma: np.ndarray                        #: (c, s, F)
    reliability: np.ndarray                      #: (c, s, F)
    expected_reliability: np.ndarray             #: (c, s, F)
    propensity: np.ndarray                       #: (c, s, F)
    item_propensity: np.ndarray                  #: (c, s, N), b_i
    anomaly: np.ndarray                          #: (c, s, F, N)
    spreads: dict[str, np.ndarray]               #: each spread's draws (c, s)


#: How many draws from the prior `PanelPosterior.spread_prior_mass` reads a spread's prior from.
PRIOR_DRAWS = 4000


@dataclass(frozen=True, eq=False, kw_only=True)
class PanelPosterior:
    """The full posterior (`sample`): its draws, their diagnostics, the prior mass of each spread's posterior interval,
    and the verdict read from the draws. Not comparable with `==`: it holds arrays."""

    panel: Panel
    model: Model
    prior: PanelPrior
    sampling: PanelSampling
    layout: _Layout
    orientation: Orientation
    draws: np.ndarray                            #: (chains, draws, dim) on NUTS's flat vector
    divergences: int
    seed: int

    @cached_property
    def _drawn(self) -> _Drawn:
        """Each draw's readouts, computed once (a frozen record's cache: the draws never change)."""
        lay, panel = self.layout, self.panel
        c_, s_, _ = self.draws.shape
        f, n, d = lay.instruments, lay.items, lay.latents
        out: dict[str, list[np.ndarray]] = {k: [] for k in ("q", "e", "t", "l", "ls", "rel", "erel", "prop", "b",
                                                             "anom")}
        spreads: dict[str, list[float]] = {"difficulty": [], "instrument propensity": [], "item propensity": [],
                                           "residual": []}
        for x in self.draws.reshape(c_ * s_, -1):
            v = lay.split(x)
            cells = _cells(lay, panel, v)
            lmat, z = cells.loadings, cells.z
            noise = np.exp(2 * v["log_sigma"])
            if lay.covariates == 0:
                lmat, rotation = _canonical(lmat, noise, free=lay.free, reference=None)
                z = z @ rotation
            if self.orientation.flipped(lmat[:, 0]):
                lmat, z = lmat.copy(), z.copy()
                lmat[:, 0], z[:, 0] = -lmat[:, 0], -z[:, 0]
            t = (math.exp(float(v["log_sd_d"][0])) * v["t"]) if lay.difficulty else np.zeros(n)
            var_q = 1.0 + (float(np.var(panel.covariates @ v["beta"])) if lay.covariates else 0.0)
            shared = lmat[:, 0] ** 2 * var_q
            rel = shared / (shared + (lmat[:, 1:] ** 2).sum(axis=1) + noise * float(np.exp(t).mean()))
            if lay.contamination:
                sa, sb = math.exp(float(v["log_sd_a"][0])), math.exp(float(v["log_sd_b"][0]))
                prop = _sigmoid(sa * v["a"] + float(v["c"][0]))
                item = sb * v["b"]
                junk = _junk_share(sa * v["a"][:, None] + item[None, :] + float(v["c"][0]), panel.observed)
                spreads["instrument propensity"].append(sa)
                spreads["item propensity"].append(sb)
            else:
                prop, item, junk = np.zeros(f), np.zeros(n), np.zeros(f)
            if lay.difficulty:
                spreads["difficulty"].append(math.exp(float(v["log_sd_d"][0])))
            if lay.conflicting:
                spreads["residual"].append(math.sqrt(float(np.mean(lmat[:, list(lay.conflicting)] ** 2))))
            for k, val in (("q", z[:, 0]), ("e", (z[:, list(lay.conflicting)] ** 2).sum(axis=1)), ("t", t), ("l", lmat),
                           ("ls", v["log_sigma"]), ("rel", rel), ("erel", (1.0 - junk) * rel), ("prop", prop),
                           ("b", item),
                           ("anom", np.where(panel.observed, 1 - cells.share, np.nan))):
                out[k].append(val)

        by = {k: _by_chain(val, chains=c_, draws=s_) for k, val in out.items()}
        return _Drawn(quality=by["q"], conflict=by["e"], log_d=by["t"], loadings=by["l"], log_sigma=by["ls"],
                      reliability=by["rel"], expected_reliability=by["erel"], propensity=by["prop"],
                      item_propensity=by["b"], anomaly=by["anom"],
                      spreads={k: np.array(val).reshape(c_, s_) for k, val in spreads.items() if val})

    def record(self) -> dict[str, object]:
        """What this posterior was drawn under, as data: its prior, its sampling and its seed (each prior's every value
        the caller stated)."""
        return {"prior": self.prior.record(), "sampling": self.sampling.record(), "seed": self.seed}

    def reported(self) -> dict[str, np.ndarray]:
        """Every quantity the verdict reports, each (chains, draws, components): the qualities; the conflicts with
        residual factors; the difficulties with them; the reliabilities, clean and expected; with contamination the instruments' and items'
        propensities and every scored cell's anomaly."""
        dr, lay = self._drawn, self.layout
        out = {"quality": dr.quality, "reliability": dr.reliability, "expected reliability": dr.expected_reliability}
        if lay.conflicting:
            out["conflict"] = dr.conflict
        if lay.difficulty:
            out["difficulty"] = dr.log_d
        if lay.contamination:
            out["propensity"] = dr.propensity
            out["item propensity"] = dr.item_propensity
            out["anomaly"] = dr.anomaly[:, :, self.panel.observed]
        return out

    def mixing(self, gate: MixingGate) -> tuple[str, ...]:
        """Each reported quantity's components that fail `gate`, named with their R-hat and bulk effective sample size,
        and the divergences if too many: empty when the posterior passes."""
        from epistemetry.stats.diagnostics import bulk_effective_sample_size, r_hat

        failing = []
        for name, x in self.reported().items():
            rh = np.atleast_1d(r_hat(x)).ravel()
            ess = np.atleast_1d(bulk_effective_sample_size(x)).ravel()
            bad = np.flatnonzero(~((rh <= gate.r_hat_max) & (ess >= gate.bulk_ess_min)))
            if bad.size:
                worst = int(bad[np.argmin(ess[bad])])
                failing.append(f"{name}: {bad.size} of {rh.size} components (worst [{worst}]: R-hat {rh[worst]:.3f}, "
                               f"bulk ESS {ess[worst]:.0f})")
        if self.divergences > gate.max_divergences:
            failing.append(f"{self.divergences} divergent transitions, more than {gate.max_divergences}")
        return tuple(failing)

    def diagnostics(self) -> Diagnostics:
        """R-hat, effective sample size and divergences (`stats.diagnostics.diagnose`) over every reported quantity
        (`reported`) and the canonical loadings, the log noise sds and the spreads."""
        from epistemetry.stats.diagnostics import diagnose

        dr = self._drawn
        quantities = {**self.reported(), "loadings": dr.loadings, "log_sigma": dr.log_sigma,
                      **{f"spread[{k}]": v for k, v in dr.spreads.items()}}
        return diagnose(quantities, self.divergences)

    def _prior_spreads(self) -> dict[str, np.ndarray]:
        """Draws of each spread from its prior: the penalized-complexity exponentials directly, the residual factor's (the
        root mean square of its canonical loadings) by simulating loadings and noise from their priors and canonicalising
        them."""
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, 1]))
        pr, lay = self.prior, self.layout
        out = {"difficulty": rng.exponential(1 / pr.difficulty.rate, PRIOR_DRAWS),
               "instrument propensity": rng.exponential(1 / pr.instrument_propensity.rate, PRIOR_DRAWS),
               "item propensity": rng.exponential(1 / pr.item_propensity.rate, PRIOR_DRAWS)}
        if lay.conflicting:
            rms = np.empty(PRIOR_DRAWS)
            for j in range(PRIOR_DRAWS):
                lmat = np.where(lay.pattern, rng.normal(0, pr.loading_sd, (lay.instruments, lay.latents)), 0.0)
                noise = np.exp(2 * rng.normal(pr.log_noise_mean, pr.log_noise_sd, lay.instruments))
                rotated = _canonical(lmat, noise, free=lay.free, reference=None)[0]
                rms[j] = math.sqrt(float(np.mean(rotated[:, list(lay.conflicting)] ** 2)))
            out["residual"] = rms
        return out

    def spread_prior_mass(self) -> dict[str, float]:
        """For each spread the model has, the prior probability of its posterior's central 95% interval (as
        `ratings.posterior.Posterior.spread_prior_mass`): near 0.95 the data did not move it; small, they did. The
        residual factor's spread is the root mean square of its canonical loadings."""
        posterior = self._drawn.spreads
        prior = self._prior_spreads()
        out = {}
        for k, draws in posterior.items():
            lo, hi = np.percentile(draws, [2.5, 97.5])
            out[k] = float(np.mean((prior[k] >= lo) & (prior[k] <= hi)))
        return out

    def verdict(self, *, level: float, gate: MixingGate) -> PanelVerdict:
        """Every readout from the draws: the score the posterior mean of q_i, its interval the central `level` one of
        the draws, its confidence 1 / the posterior variance, and the rest posterior means. Conflict is the posterior
        mean of |e_i|^2 for a model with residual factors (whether the panel supports them is the mode fit's
        `identification`), `NotIdentified` without. Refused (`NotMixed`, naming the failing quantities) unless every
        reported quantity passes `gate`: an interval from chains that did not mix means nothing."""
        if not 0 < level < 1:
            raise ValueError(f"the interval's level is a probability in (0, 1), got {level}")
        failing = self.mixing(gate)
        if failing:
            raise NotMixed(failing)
        dr = self._drawn

        q = _pooled(dr.quality)
        lo, hi = np.quantile(q, [0.5 - level / 2, 0.5 + level / 2], axis=0)
        conflict: Float[np.ndarray, "N"] | NotIdentified = (
            _pooled(dr.conflict).mean(axis=0) if self.layout.conflicting
            else NotIdentified(reason="the model has no residual factor, so every disagreement is difficulty"))
        return PanelVerdict(score=q.mean(axis=0), lower=lo, upper=hi, level=level, confidence=1 / q.var(axis=0),
                            conflict=conflict, difficulty=np.exp(_pooled(dr.log_d)).mean(axis=0),
                            item_propensity=_pooled(dr.item_propensity).mean(axis=0),
                            reliability=_pooled(dr.reliability).mean(axis=0),
                            expected_reliability=_pooled(dr.expected_reliability).mean(axis=0),
                            propensity=_pooled(dr.propensity).mean(axis=0), anomaly=_pooled(dr.anomaly).mean(axis=0),
                            # The posterior averages over both roles of a swapped instrument's components, each draw
                            # a state of the model; the flag is the mode's (`CleanSupport`), and its chains' mixing
                            # gate is what says whether they found more than one.
                            not_identified={})

    def conflict_difficulty_correlation(self) -> float:
        """The posterior correlation of |e_i|^2 with d_i, averaged over items (the spec's check of how far this panel
        tells conflict from difficulty: near 1, one readout); NaN for a model without both."""
        if not self.layout.conflicting or not self.layout.difficulty:
            return math.nan
        dr = self._drawn
        e = dr.conflict.reshape(-1, self.layout.items)
        d = np.exp(dr.log_d.reshape(-1, self.layout.items))
        ec, dc = e - e.mean(axis=0), d - d.mean(axis=0)
        denom = np.sqrt((ec ** 2).sum(axis=0) * (dc ** 2).sum(axis=0))
        ok = denom > 0
        return float(np.mean((ec * dc).sum(axis=0)[ok] / denom[ok]))
