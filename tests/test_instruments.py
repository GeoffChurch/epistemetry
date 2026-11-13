"""The instrument decomposition and a new instrument's forecast: `independent` is the model as it was first declared;
`pooled_by` lets a judge's instruments borrow from each other where they agree and keeps them apart where they do not;
a crossed structure reads each term by name; a declared new instrument is drawn from its prior, term by term, at the
posterior and integrated at the mode; and an instrument nobody declared is refused."""
from __future__ import annotations

import functools
import math
from collections.abc import Mapping
from typing import NamedTuple

import numpy as np
import pytest
from scipy import stats
from scipy.special import expit

from epistemetry.models.declarations import (
    AbsentLevel, ByCovariate, Categorical, Composed, Constant, Declarations, Factor, FixedEffect, GroupedSpread, Implied,
    Itself, Normal, NotApplicable, Otherwise, Part, PerLevel, PerLevelTimes, Raw, Read,
)
from epistemetry.models.declarations import Spread as SpreadName
from epistemetry.models.kernels import Identity
from epistemetry.models.lgm import Design
from epistemetry.models.posterior import NonCentered, Sampling
from epistemetry.models.spread_priors import Pooled
from epistemetry.ratings import pairwise
from epistemetry.ratings.candidate import Candidate
from epistemetry.ratings.pairwise import (
    FIRST, INSTRUMENT, SECOND, TERMS, BradleyTerry, Comparison, ComparisonData, Coordinates, Decomposition, Fixed,
    InstrumentDecomposition, InstrumentTerm, Learned, PairwiseFit, PooledSpreads, fit, refit_parameters,
)
from epistemetry.ratings.posterior import Posterior, PosteriorDraws, rebuilt, sample
from epistemetry.ratings.selection import predict as plug_in
from epistemetry.stats.retention import Sample
from tests.bradley_terry_toy import toy
from tests.pairwise_sim import (
    BIAS_SD, FITTING, INSTRUMENTS, PENALIZED_COMPLEXITY, POOLED, PRIORS, data_of, priors_with, sampled, simulate,
    simulate_judged_from_prior,
)

#: For a claim that holds for any draws (an identity, a lookup, a refusal): the sampler only has to run.
TINY = Sampling(chains=1, warmup=20, draws=8, target_accept=0.9, max_depth=10, parametrization=NonCentered())
FEW = Sampling(chains=1, warmup=50, draws=20, target_accept=0.9, max_depth=10, parametrization=NonCentered())
SMALL = Sampling(chains=2, warmup=300, draws=300, target_accept=0.9, max_depth=10, parametrization=NonCentered())
#: Three judges with three slots each.
JUDGES = ("j0", "j0", "j0", "j1", "j1", "j1", "j2", "j2", "j2")


def _cand(instrument: str, a: str, b: str, *, first_affine: float = 0.0,
          second_affine: float = 0.0) -> Candidate[str, str]:
    return Candidate(instrument=instrument, first=a, second=b, first_affine=first_affine, second_affine=second_affine)


# ---- `independent` is the model as first declared ---------------------------------------------------------------------

def _old_declarations(decomposition: Decomposition, n_inst: int, *, bias_sd: float) -> Declarations:
    """The model's declarations as `ratings.pairwise.declarations` stated them before the instrument decomposition,
    word for word: what `independent` must compile to."""
    item = Part(attribute="item", kernel=Identity())
    instrument = Part(attribute="instrument", kernel=Identity())
    pair = Part(attribute="pair", kernel=Identity())
    contrast = (Read(of=FIRST, weight=Constant(value=1.0)), Read(of=SECOND, weight=Constant(value=-1.0)))

    def per_instrument(term: int) -> GroupedSpread:
        return GroupedSpread(by="instrument", names=tuple((str(s), pairwise.instrument_spread(term, s))
                                                          for s in range(n_inst)))

    return Declarations(
        attributes=(Categorical(name="item", absent=NotApplicable()), *decomposition.attributes,
                    Categorical(name="instrument", absent=NotApplicable()),
                    Categorical(name="pair", absent=NotApplicable())),
        implications=decomposition.implications, nestings=decomposition.nestings,
        factors=(
            Composed(factor=Factor(name="epsilon", parts=(item,), spread=SpreadName(name=pairwise.RESIDUAL),
                                   centering=Raw()), reads=contrast),
            *(f.declared() for f in decomposition.factors),
            Composed(factor=Factor(name="u", parts=(item, instrument), spread=per_instrument(0), centering=Raw()),
                     reads=contrast),
            Composed(factor=Factor(name="v", parts=(item, instrument), spread=per_instrument(1), centering=Raw()),
                     reads=(Read(of=FIRST, weight=Constant(value=1.0)),)),
            Composed(factor=Factor(name="w", parts=(pair, instrument), spread=per_instrument(2), centering=Raw()),
                     reads=(Read(of=Itself(), weight=ByCovariate(name="orientation")),)),
            Factor(name="z", parts=(pair, instrument), spread=per_instrument(3), centering=Raw()),
        ),
        fixed=(FixedEffect(name="alpha", columns=PerLevel(attribute="instrument"), prior=Normal(sd=bias_sd)),
               FixedEffect(name="gamma", columns=PerLevelTimes(attribute="instrument", covariate="affinity"),
                           prior=Normal(sd=bias_sd))),
        covariates=("orientation", "affinity"))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_independent_compiles_to_the_old_declarations_design_label_for_label(seed: int) -> None:
    """The declarations themselves are equal, and so is everything compiled from them: the fixed columns and their
    labels (`alpha[instrument=s]`, `gamma[instrument=s*affinity]`), every factor's levels and readings, and the latent
    model's spreads, coordinates, start and design matrix."""
    data = toy(seed)
    n_inst = len(data.instruments)
    old = _old_declarations(data.decomposition, n_inst, bias_sd=PRIORS.instruments.bias_sd)
    new = pairwise.declarations(data.decomposition, InstrumentDecomposition.independent(n_inst),
                                bias_sd=PRIORS.instruments.bias_sd)
    assert new == old
    obs = pairwise.observations(data)
    a, b = Design.of(old, obs), Design.of(new, obs)
    assert a.fixed.labels == b.fixed.labels
    assert b.fixed.labels == (*(f"alpha[instrument={s}]" for s in range(n_inst)),
                              *(f"gamma[instrument={s}*affinity]" for s in range(n_inst)))
    np.testing.assert_array_equal(a.fixed.x, b.fixed.x)
    assert a.structure == b.structure and a.hyperparameters == b.hyperparameters
    theta = {h: 1.0 for h in a.hyperparameters}
    for fa, fb in zip(a.factors, b.factors, strict=True):
        assert fa.levels == fb.levels
        np.testing.assert_array_equal(fa.observed(theta).toarray(), fb.observed(theta).toarray())
    m = BradleyTerry.of(data, PRIORS)
    assert m.latent.treatments.coordinates == (*PRIORS.quality.treatment(m.factors).coordinates,
                                               *(f"log {pairwise.instrument_spread(g, s)}" for g in range(len(TERMS))
                                                 for s in range(n_inst)))
    assert m.alpha == tuple((s,) for s in range(n_inst))
    assert m.gamma == tuple((n_inst + s,) for s in range(n_inst))
    assert m.term_spreads == {}


# ---- `pooled_by` ---------------------------------------------------------------------------------------------------

def _judged(seed: int, advantage: Mapping[str, float], n: int) -> tuple[ComparisonData[str, str], ComparisonData[str, str]]:
    """Ten items judged `n` times by JUDGES' nine instruments, each slot at its judge's order advantage: the store
    under `independent` and under `pooled_by("judge", ...)`."""
    cs, _ = simulate(np.random.default_rng(seed), 10, tuple((advantage[j], 0.0, 9) for j in JUDGES), n)
    return (data_of(cs, 10, len(JUDGES)),
            data_of(cs, 10, len(JUDGES), instruments=InstrumentDecomposition.pooled_by("judge", JUDGES)))


def test_pooled_slots_that_agree_borrow_from_each_other() -> None:
    """Slots sharing their judge's order advantage: the deviations' spread sits near zero, and the slots' intervals
    narrow against `independent`'s (here from about 1.1 to about 0.7 logits wide). On 900 judgments and 2 chains of
    300, over 25 redrawn stores the spread's median read 0.07 to 0.23 and the mean ratio of widths 0.62 to 0.84; the
    widest slot's ratio reached 1.04 once, so the claim is the slots' mean (2026-11-08)."""
    indep, pooled = _judged(1, {"j0": 1.0, "j1": -0.8, "j2": 0.2}, 900)
    a, b = sampled(indep, SMALL), sampled(pooled, SMALL)
    tau = b.term_spread_draws("alpha_instrument")
    assert float(np.median(tau)) < 0.3, np.percentile(tau, [2.5, 50, 97.5])
    ratio = float(np.mean([(b.terms(s).order_advantage.hi - b.terms(s).order_advantage.lo)
                           / (a.terms(s).order_advantage.hi - a.terms(s).order_advantage.lo) for s in range(len(JUDGES))]))
    assert ratio < 0.9, ratio


def test_pooled_slots_that_differ_in_sign_stay_apart() -> None:
    """One judge's slots at +1.2 and -1.2: the deviations' spread is learned large, so neither is pulled to the
    judge's mean of zero. On 900 judgments and 2 chains of 300, over 25 redrawn stores the interval nearest zero kept
    0.44 to 0.90 from it, and the spread's median read 0.97 to 1.25 (2026-11-08)."""
    cs, _ = simulate(np.random.default_rng(2), 10, ((1.2, 0.0, 9), (-1.2, 0.0, 9), (1.2, 0.0, 9), (-1.2, 0.0, 9)), 900)
    post = sampled(data_of(cs, 10, 4, instruments=InstrumentDecomposition.pooled_by("judge", ("j0",) * 4)), SMALL)
    for s, sign in enumerate((1.0, -1.0, 1.0, -1.0)):
        e = post.terms(s).order_advantage
        assert sign * e.lo > 0.3, (s, e)
    assert float(np.median(post.term_spread_draws("alpha_instrument"))) > 0.5


class Calibration(NamedTuple):
    """What simulation-based calibration under `pooled_by` read over a stream of stores."""

    hits: int                              #: order advantages inside their 95% intervals
    ranks: np.ndarray                      #: each order advantage's rank among its draws, in [0, 1]
    tau_hits: int                          #: stores whose deviations' spread fell inside its 95% interval
    stores: int


def calibration(seed: int, stores: int) -> Calibration:
    """`stores` stores drawn from the pooled model's own prior (`simulate_judged_from_prior`: each judge's terms, the
    deviations' spreads, the deviations, the instruments' spreads; two judges of two slots, 8 items, 160 judgments),
    each sampled, and each truth read against its posterior."""
    rng = np.random.default_rng(seed)
    hits, tau_hits, ranks = 0, 0, []
    for _ in range(stores):
        judged = simulate_judged_from_prior(rng, 8, ("j0", "j0", "j1", "j1"), 160, spreads=PENALIZED_COMPLEXITY)
        post = sampled(judged.data, SMALL)
        for s in range(len(judged.judge)):
            x = post._sum(post.model.alpha[s])
            lo, hi = np.percentile(x, [2.5, 97.5])
            hits += int(lo <= judged.advantage[s] <= hi)
            ranks.append(float(np.mean(x < judged.advantage[s])))
        lo, hi = np.percentile(post.term_spread_draws("alpha_instrument"), [2.5, 97.5])
        tau_hits += int(lo <= judged.tau[0] <= hi)
    return Calibration(hits=hits, ranks=np.array(ranks), tau_hits=tau_hits, stores=stores)


def calibrated(c: Calibration) -> list[str]:
    """What `c` gets wrong: the order advantages' coverage outside (0.88, 0.995), the spread's below five sixths of the
    stores, or a quarter of the ranks' histogram outside (0.55, 1.45) of its share."""
    n = len(c.ranks)
    share = np.histogram(c.ranks, bins=4, range=(0.0, 1.0))[0] / n * 4
    return ([f"coverage {c.hits}/{n}"] * (not 0.88 < c.hits / n < 0.995)
            + [f"tau coverage {c.tau_hits}/{c.stores}"] * (c.tau_hits < 25 * c.stores / 30)
            + [f"rank shares {share.round(2).tolist()}"] * (not bool(np.all((share > 0.55) & (share < 1.45)))))


@pytest.mark.slow
def test_simulation_based_calibration_under_pooled_by() -> None:
    """Each instrument's order advantage and the deviations' spread fall in their 95% intervals at about the nominal
    rate, and the order advantages' ranks among their draws are uniform, over 60 stores drawn from the prior (about
    three minutes). It held at 25 of 25 seeds of the stores' stream (this one and 1 to 24): coverage 0.948 of 6,000
    order advantages, 0.949 of 1,500 spreads, the ranks' ten-bin histogram 565 to 667 against 600. At 30 stores it held
    at 20 of 25, each failure the ranks' histogram of 120 correlated ranks, never the coverage (2026-11-08)."""
    c = calibration(20261108, 60)
    print(f"order advantage coverage {c.hits}/{len(c.ranks)}, tau coverage {c.tau_hits}/{c.stores}")
    assert calibrated(c) == []


# ---- several attributes, read by name ------------------------------------------------------------------------------

def _crossed(n: int, seed: int) -> ComparisonData[str, str]:
    """Six instruments, each a judge on a standard (three judges by two standards): their order advantage a judge's
    fixed term plus a standard's plus its own learned deviation, the affinity bonus a judge's."""
    rows = [{"judge": j, "standard": k} for j in ("j0", "j1", "j2") for k in ("abstract", "concrete")]
    instruments = InstrumentDecomposition(
        attributes=(Categorical(name="judge", absent=AbsentLevel()), Categorical(name="standard", absent=AbsentLevel())),
        implications=(), nestings=(),
        order=(InstrumentTerm(name="judge", parts=("judge",), effect=Fixed()),
               InstrumentTerm(name="standard", parts=("standard",), effect=Fixed()),
               InstrumentTerm(name="slot", parts=(INSTRUMENT,), effect=Learned())),
        affinity=(InstrumentTerm(name="judge_bonus", parts=("judge",), effect=Fixed()),), levels=tuple(rows), slopes=())
    adv = {"j0": 0.8, "j1": -0.5, "j2": 0.0}
    std = {"abstract": 0.4, "concrete": -0.4}
    cs, _ = simulate(np.random.default_rng(seed), 10, tuple((adv[r["judge"]] + std[r["standard"]], 0.5, s % 2)
                                                            for s, r in enumerate(rows)), n)
    return data_of(cs, 10, len(rows), instruments=instruments)


def test_a_crossed_structure_compiles_fits_and_reads_each_term_by_name() -> None:
    data = _crossed(1200, 3)
    f = fit(data, priors=PRIORS, fitting=FITTING)
    m = f.model
    assert set(m.term_levels) == {"judge", "standard", "slot", "judge_bonus"}
    assert set(f.term_effects("judge")) == {"j0", "j1", "j2"}
    assert set(f.term_effects("standard")) == {"abstract", "concrete"}
    assert set(f.term_effects("slot")) == {str(s) for s in range(6)}
    assert set(m.term_spreads) == {"slot"} and f.term_spread("slot") > 0.0
    with pytest.raises(ValueError, match="no learned instrument term 'judge'"):
        f.term_spread("judge")
    with pytest.raises(ValueError, match="no instrument term 'nobody'"):
        f.term_effects("nobody")
    for s, r in enumerate(data.instrument_decomposition.levels):
        parts = (f.term_effects("judge")[r["judge"]], f.term_effects("standard")[r["standard"]],
                 f.term_effects("slot")[str(s)])
        assert f.order_advantage(s) == pytest.approx(sum(parts), abs=1e-12)
        assert f.affinity_bonus(s) == pytest.approx(f.term_effects("judge_bonus")[r["judge"]], abs=1e-12)
    judge = f.term_effects("judge")
    # a true 1.3: read 0.89, 1.38 and 1.43 on the stores of seeds 3 to 5 (2026-11-08)
    assert judge["j0"] - judge["j1"] == pytest.approx(1.3, abs=0.5)
    post = sampled(data, TINY)
    labels, draws = post.term_effect_draws("standard")
    assert labels == ("abstract", "concrete") and draws.shape == (post.n_draws, 2)
    assert post.term_spread_draws("slot").shape == (post.n_draws,)


def test_a_term_the_drop_rule_leaves_out_or_merges_is_read_through_the_kept_term() -> None:
    """One instrument: its deviation from its judge separates nothing, so the design leaves it out, and a new slot of
    that judge reads the judge's term with no deviation to draw. And a judge's learned term over judges that hold one
    instrument each splits the comparisons as the instruments' deviation does, so the two merge: the merged name reads
    its kept term's columns and spread, and an instrument's sum reads each column once."""
    cs, _ = simulate(np.random.default_rng(4), 6, ((0.5, 0.0, 9),), 200)
    one = data_of(cs, 6, 1, instruments=InstrumentDecomposition.pooled_by("judge", ("j0",)))
    f = fit(one, priors=PRIORS, fitting=FITTING)
    assert "alpha_instrument" not in f.model.term_levels and "alpha_instrument" in f.model.structure.left_out
    assert [k.term.name for k in f.model.order_terms] == ["alpha_judge"]
    assert f.model.alpha == ((f.model.term_columns("alpha_judge")["j0"],),)
    alpha = f._new_side(f.model.order_terms, one.instrument_decomposition.resolve_new([{"judge": "j0"}])[0])
    assert alpha.mean == pytest.approx(f.order_advantage(0)) and alpha.variance == 0.0

    cs, _ = simulate(np.random.default_rng(5), 8, ((0.5, 0.0, 9), (-0.5, 0.0, 9), (0.0, 0.0, 9)), 300)
    merged = InstrumentDecomposition(
        attributes=(Categorical(name="judge", absent=AbsentLevel()),), implications=(), nestings=(),
        order=(InstrumentTerm(name="by_judge", parts=("judge",), effect=Learned()),
               InstrumentTerm(name="by_slot", parts=(INSTRUMENT,), effect=Learned())),
        affinity=(InstrumentTerm(name="gamma", parts=(INSTRUMENT,), effect=Fixed()),),
        levels=({"judge": "a"}, {"judge": "b"}, {"judge": "c"}), slopes=())
    f = fit(data_of(cs, 8, 3, instruments=merged), priors=PRIORS, fitting=FITTING)
    m = f.model
    assert ("by_judge", "by_slot") in m.structure.factors
    assert m.term_spread("by_slot") == m.term_spread("by_judge") == "tau[by_judge]"
    assert [k.term.name for k in m.order_terms] == ["by_judge"]
    judge = m.term_columns("by_judge")
    assert {m.term_columns("by_slot")[str(s)] for s in range(3)} == set(judge.values())
    assert m.alpha == tuple((judge[j],) for j in ("a", "b", "c"))
    assert f.term_spread("by_slot") == f.term_spread("by_judge")


def test_an_instrument_decomposition_checks_itself() -> None:
    with pytest.raises(ValueError, match="named twice"):
        InstrumentDecomposition(attributes=(), implications=(), nestings=(),
                                order=(InstrumentTerm(name="a", parts=(INSTRUMENT,), effect=Fixed()),),
                                affinity=(InstrumentTerm(name="a", parts=(INSTRUMENT,), effect=Fixed()),), levels=({},), slopes=())
    with pytest.raises(ValueError, match="the model's own"):
        InstrumentDecomposition.pooled_by("item", ("x",))
    with pytest.raises(ValueError, match="the model's own"):
        InstrumentDecomposition(attributes=(), implications=(), nestings=(),
                                order=(InstrumentTerm(name="u", parts=(INSTRUMENT,), effect=Learned()),), affinity=(),
                                levels=({},), slopes=())
    with pytest.raises(ValueError, match="one attribute"):
        InstrumentTerm(name="a", parts=(INSTRUMENT, "judge"), effect=Fixed())
    with pytest.raises(ValueError, match="not a declared attribute"):
        InstrumentDecomposition(attributes=(), implications=(), nestings=(),
                                order=(InstrumentTerm(name="a", parts=("judge",), effect=Fixed()),), affinity=(),
                                levels=({},), slopes=())
    with pytest.raises(ValueError, match="not declared attributes"):
        InstrumentDecomposition.pooled_by("judge", ("x",)).__class__(
            attributes=(), implications=(), nestings=(), order=(), affinity=(), slopes=(), levels=({"judge": "x"},))
    cs = [Comparison(instrument=0, first=0, second=1, first_won=1.0, first_affine=0.0, second_affine=0.0)]
    with pytest.raises(ValueError, match="levels for 2 instruments, not the 1"):
        ComparisonData.of(("i0", "i1"), ("s",), cs, Decomposition.none(2),
                          instrument_decomposition=InstrumentDecomposition.independent(2))
    with pytest.raises(ValueError, match="both of the items and of the instruments"):
        ComparisonData.of(("i0", "i1"), ("s",), cs, Decomposition.categorical(("judge",), [{"judge": "x"}] * 2),
                          instrument_decomposition=InstrumentDecomposition.pooled_by("judge", ("x",)))
    with pytest.raises(ValueError, match="both a quality factor and an instrument term"):
        ComparisonData.of(("i0", "i1"), ("s",), cs, Decomposition.categorical(("alpha",), [{"alpha": "x"}] * 2),
                          instrument_decomposition=InstrumentDecomposition.independent(1))


def test_restricting_the_data_carries_the_instruments_levels() -> None:
    cs = [Comparison(instrument=0, first=0, second=1, first_won=1.0, first_affine=0.0, second_affine=0.0),
          Comparison(instrument=1, first=1, second=2, first_won=0.0, first_affine=1.0, second_affine=0.0),
          Comparison(instrument=2, first=0, second=2, first_won=1.0, first_affine=0.0, second_affine=0.0)]
    data = ComparisonData.of(("i0", "i1", "i2"), ("s0", "s1", "s2"), cs, Decomposition.none(3),
                             instrument_decomposition=InstrumentDecomposition.pooled_by("judge", ("a", "b", "c")))
    held = data.restricted(cs[1:])
    assert held.instruments == ("s1", "s2")
    assert held.instrument_decomposition.levels == ({"judge": "b"}, {"judge": "c"})
    assert held.instrument_decomposition.declared == data.instrument_decomposition.declared


def test_refitting_holds_a_learned_term_s_spread() -> None:
    data = _crossed(600, 6)
    f = fit(data, priors=PRIORS, fitting=FITTING)
    again = refit_parameters(data, f, fitting=FITTING)
    assert again.term_spread("slot") == f.term_spread("slot")
    np.testing.assert_allclose(again.theta, f.theta, atol=1e-6)
    other = ComparisonData.of(data.items, data.instruments, data.comparisons, data.decomposition,
                              instrument_decomposition=InstrumentDecomposition.independent(len(data.instruments)))
    with pytest.raises(ValueError, match="instrument decomposition must be declared as the held fit's"):
        refit_parameters(other, f, fitting=FITTING)


# ---- a new instrument at the posterior -----------------------------------------------------------------------------

@pytest.fixture(scope="module")
def independent() -> Posterior[str, str]:
    """Two instruments under `independent` and penalized-complexity spreads, every term in play."""
    grp = np.array([0] * 4 + [1] * 4)
    cs, _ = simulate(np.random.default_rng(11), 8, ((0.6, 1.0, 0), (-0.4, 0.0, 9)), 300,
                     su=0.5, sv=0.5, sw=0.5, sz=0.5, group=grp)
    return sampled(data_of(cs, 8, 2), FEW)


@pytest.fixture(scope="module")
def judged() -> Posterior[str, str]:
    """JUDGES' nine instruments under `pooled_by("judge", ...)` and penalized-complexity spreads."""
    _, pooled = _judged(7, {"j0": 1.5, "j1": -1.5, "j2": 0.0}, 600)
    return sampled(pooled, FEW)


def _pooled_draws(post: Posterior[str, str], new: Mapping[str, Mapping[str, str]], reps: int
                  ) -> dict[str, list[np.ndarray]]:
    """`new_instrument_draws` under `reps` streams: each new instrument's order advantage, affinity bonus and spreads,
    every stream's draws together."""
    out: dict[str, list[np.ndarray]] = {}
    for r in range(reps):
        for k, d in post.new_instrument_draws(new, np.random.default_rng(r)).items():
            for name, x in d._asdict().items():
                out.setdefault(f"{k}.{name}", []).append(x)
    return out


def test_a_new_instrument_s_terms_and_spreads_are_drawn_from_their_priors(independent: Posterior[str, str]) -> None:
    """Under `independent` a new instrument's order advantage and affinity bonus are each N(0, bias_sd^2), and its
    spreads each exponential at the rate: by their moments and a Kolmogorov-Smirnov test, over 500 streams."""
    got = _pooled_draws(independent, {"new": {}}, 500)
    for name in ("new.order_advantage", "new.affinity_bonus"):
        x = np.concatenate(got[name])
        assert abs(float(x.mean())) < 0.1 and float(x.std()) == pytest.approx(BIAS_SD, rel=0.05)
        assert stats.kstest(x, stats.norm(scale=BIAS_SD).cdf).pvalue > 1e-3
    sig = np.concatenate(got["new.spreads"])
    assert sig.shape[1] == len(TERMS)
    for g in range(len(TERMS)):
        assert float(sig[:, g].mean()) == pytest.approx(1.0 / PENALIZED_COMPLEXITY.rate, rel=0.08)
        assert stats.kstest(sig[:, g], stats.expon(scale=1.0 / PENALIZED_COMPLEXITY.rate).cdf).pvalue > 1e-3


def test_a_new_instrument_is_drawn_once_and_shared_by_the_candidates_naming_it(
        independent: Posterior[str, str]) -> None:
    """The same pair under the new instrument with and without the affinity: every effect is shared, so their logits
    differ by the new instrument's affinity bonus, the one `new_instrument_draws` draws from the same stream."""
    post = independent
    cs = [_cand("new", "item000", "item001", first_affine=1.0), _cand("new", "item000", "item001")]
    w = post.win_draws(cs, np.random.default_rng(3), new={"new": {}}, covariates={})
    bonus = post.new_instrument_draws({"new": {}}, np.random.default_rng(3))["new"].affinity_bonus
    logit = np.log(w) - np.log1p(-w)
    np.testing.assert_allclose(logit[:, 0] - logit[:, 1], bonus, atol=1e-8)


def test_a_known_instrument_s_forecast_is_unchanged_by_a_new_one(independent: Posterior[str, str]) -> None:
    post = independent
    m = post.model
    seen = [(a, b, s) for (a, b, s) in sorted(m.w) if (a, s) in m.v][:4]
    known = [_cand(post.data.instruments[s], post.data.items[a], post.data.items[b]) for a, b, s in seen]
    alone = post.predict(known, new={}, covariates={})
    beside = post.predict([*known, _cand("new", "item000", "item001"), _cand("other", "item002", "item999")],
                          new={"new": {}, "other": {}}, covariates={})
    np.testing.assert_array_equal(beside[:len(known)], alone)


def test_a_new_slot_reads_its_judge_and_draws_its_deviation(judged: Posterior[str, str]) -> None:
    """A new slot of a known judge: its order advantage is the judge's fitted term plus a deviation N(0, tau^2) at each
    draw's tau, so (advantage - judge's term) / tau is N(0, 1) over 300 streams. A new judge's is N(0, bias_sd^2 +
    tau^2), around zero."""
    post = judged
    labels, judge = post.term_effect_draws("alpha_judge")
    j0 = judge[:, labels.index("j0")]
    tau = post.term_spread_draws("alpha_instrument")
    got = _pooled_draws(post, {"slot": {"judge": "j0"}, "stranger": {"judge": "j9"}}, 300)
    z = np.concatenate([(x - j0) / tau for x in got["slot.order_advantage"]])
    assert stats.kstest(z, stats.norm.cdf).pvalue > 1e-3
    x = np.concatenate(got["stranger.order_advantage"])
    assert abs(float(x.mean())) < 0.15
    assert float(x.var()) == pytest.approx(BIAS_SD ** 2 + float(np.mean(tau ** 2)), rel=0.1)
    slot = np.concatenate(got["slot.order_advantage"])
    assert abs(float(slot.mean()) - float(j0.mean())) < 0.1


def test_two_new_slots_of_a_new_judge_share_its_draw(judged: Posterior[str, str]) -> None:
    """Under `pooled_by` their order advantages share the judge's draw, so they correlate as bias_sd^2 over bias_sd^2
    plus tau^2; with the judge's fixed term alone they are equal."""
    got = _pooled_draws(judged, {"a": {"judge": "j9"}, "b": {"judge": "j9"}}, 300)
    a, b = np.concatenate(got["a.order_advantage"]), np.concatenate(got["b.order_advantage"])
    tau2 = float(np.mean(judged.term_spread_draws("alpha_instrument") ** 2))
    assert float(np.corrcoef(a, b)[0, 1]) == pytest.approx(BIAS_SD ** 2 / (BIAS_SD ** 2 + tau2), abs=0.05)
    alone = InstrumentDecomposition(
        attributes=(Categorical(name="judge", absent=AbsentLevel()),), implications=(), nestings=(),
        order=(InstrumentTerm(name="alpha", parts=("judge",), effect=Fixed()),), affinity=(),
        levels=tuple({"judge": j} for j in JUDGES), slopes=())
    cs, _ = simulate(np.random.default_rng(8), 6, tuple((0.0, 0.0, 9) for _ in JUDGES), 300)
    post = sampled(data_of(cs, 6, len(JUDGES), instruments=alone), TINY)
    d = post.new_instrument_draws({"a": {"judge": "j9"}, "b": {"judge": "j9"}, "c": {"judge": "j1"}},
                                  np.random.default_rng(0))
    np.testing.assert_array_equal(d["a"].order_advantage, d["b"].order_advantage)
    labels, judge = post.term_effect_draws("alpha")
    np.testing.assert_array_equal(d["c"].order_advantage, judge[:, labels.index("j1")])
    assert not d["c"].affinity_bonus.any()                   # no affinity term: no bonus


def _pooled_posterior(by: tuple[str, ...]) -> Posterior[str, str]:
    _, pooled = _judged(9, {"j0": 0.5, "j1": -0.5, "j2": 0.0}, 400)
    spreads = PooledSpreads(by=by, mean=POOLED.mean, mean_sd=POOLED.mean_sd, scale=POOLED.scale,
                            start_spread=POOLED.start_spread, start_scale=POOLED.start_scale)
    return sample(pooled, sampling=TINY, priors=priors_with(spreads), seed=None)


class _Known:
    """N(0, 1) draws at fixed values, one per key, so a new member's spreads can be computed by hand."""

    def __init__(self, n: int) -> None:
        self.n, self.drawn = n, dict[tuple[object, ...], np.ndarray]()

    def __call__(self, key: tuple[object, ...]) -> np.ndarray:
        if key not in self.drawn:
            self.drawn[key] = np.random.default_rng(len(self.drawn)).standard_normal(self.n)
        return self.drawn[key]


@pytest.mark.parametrize("by", [(), ("judge",)])
def test_a_pooled_new_member_s_log_spreads_are_its_group_s_population_at_each_draw(by: tuple[str, ...]) -> None:
    post = _pooled_posterior(by)
    spreads = post.model.priors.spreads
    assert isinstance(spreads, PooledSpreads)
    coords = post.coordinates
    for levels in ({"judge": "j1"}, {"judge": "j9"}):
        normal = _Known(post.n_draws)
        resolved = post.data.instrument_decomposition.resolve_new([levels])[0]
        got = spreads.new_member(resolved, name="new", coordinates=coords, normal=normal)
        for g, t in enumerate(("u", "v", "w", "z")):
            group = t if not by else f"{t}[judge={levels['judge']}]"
            assert spreads.group(t, resolved) == group
            eps = normal.drawn[("spread", "new", t)]
            if coords.holds(Pooled.mean_coordinate(group)):              # every judge's, or a known judge's
                assert not by or levels["judge"] == "j1"
                m, s = coords.column(Pooled.mean_coordinate(group)), np.exp(coords.column(Pooled.scale_coordinate(group)))
            else:                                    # a new judge's population, from the hyperprior
                assert by and levels["judge"] == "j9"
                m = spreads.mean + spreads.mean_sd * normal.drawn[("pooled mean", group)]
                s = spreads.scale * np.abs(normal.drawn[("pooled scale", group)])
            np.testing.assert_allclose(np.log(got[:, g]), m + s * eps, rtol=1e-12, atol=1e-12)
    names = post.coordinates.names
    assert (Pooled.mean_coordinate("u[judge=j0]") in names) == bool(by)
    assert (Pooled.mean_coordinate("u") in names) != bool(by)


def test_a_pooled_new_judge_s_population_is_drawn_once_for_its_slots() -> None:
    """Two slots of one new judge, from one batch's normals: each its own eps, one population (m_g, s_g), so solving
    the two log spreads for m and s gives the population's one hyperprior draw."""
    post = _pooled_posterior(("judge",))
    spreads = post.model.priors.spreads
    assert isinstance(spreads, PooledSpreads)
    normal = _Known(post.n_draws)
    resolved = post.data.instrument_decomposition.resolve_new([{"judge": "j9"}])[0]
    a, b = (np.log(spreads.new_member(resolved, name=k, coordinates=post.coordinates, normal=normal)) for k in "ab")
    for g, t in enumerate(("u", "v", "w", "z")):
        ea, eb = normal.drawn[("spread", "a", t)], normal.drawn[("spread", "b", t)]
        s = (a[:, g] - b[:, g]) / (ea - eb)
        group = f"{t}[judge=j9]"
        np.testing.assert_allclose(s, spreads.scale * np.abs(normal.drawn[("pooled scale", group)]), rtol=1e-8)
        m = spreads.mean + spreads.mean_sd * normal.drawn[("pooled mean", group)]
        np.testing.assert_allclose(a[:, g] - s * ea, m, rtol=1e-8, atol=1e-10)


# ---- refusals ------------------------------------------------------------------------------------------------------

def test_an_instrument_nobody_declared_is_refused(independent: Posterior[str, str]) -> None:
    post = independent
    f = fit(post.data, priors=PRIORS, fitting=FITTING)
    nobody = [_cand("nobody", "item000", "item001")]
    for forecast in (functools.partial(post.win_draws, rng=np.random.default_rng(0)), post.predict, f.predict):
        with pytest.raises(ValueError, match="neither in the data nor declared new"):
            forecast(nobody, new={}, covariates={})
        with pytest.raises(ValueError, match="neither in the data nor declared new"):
            forecast(nobody, new={"somebody": {}}, covariates={})
        with pytest.raises(ValueError, match="declared new, but are in the data"):
            forecast([_cand("instrument0", "item000", "item001")], new={"instrument0": {}}, covariates={})
        with pytest.raises(ValueError, match="not declared attributes"):
            forecast(nobody, new={"nobody": {"judge": "j0"}}, covariates={})
        with pytest.raises(ValueError, match="the model's own"):
            forecast(nobody, new={"nobody": {INSTRUMENT: "0"}}, covariates={})


def test_levels_the_attributes_reject_are_refused() -> None:
    """A level spelled `absent`, and one an implication contradicts."""
    instruments = InstrumentDecomposition(
        attributes=(Categorical(name="judge", absent=AbsentLevel()), Categorical(name="family", absent=AbsentLevel())),
        implications=(Implied(name="family", sources=("judge",), table=((("j0",), "gemma"),),
                              elsewhere=Otherwise(level="other")),),
        nestings=(), order=(InstrumentTerm(name="alpha", parts=("family",), effect=Fixed()),), affinity=(),
        levels=({"judge": "j0"}, {"judge": "j1"}), slopes=())
    cs, _ = simulate(np.random.default_rng(0), 4, ((0.0, 0.0, 9), (0.0, 0.0, 9)), 60)
    data = data_of(cs, 4, 2, instruments=instruments)
    f = fit(data, priors=PRIORS, fitting=FITTING)
    assert set(f.term_effects("alpha")) == {"gemma", "other"}
    with pytest.raises(ValueError, match="'absent'"):
        f.predict([_cand("new", "item000", "item001")], new={"new": {"judge": "absent"}}, covariates={})
    with pytest.raises(ValueError, match="implies family=gemma"):
        f.predict([_cand("new", "item000", "item001")], new={"new": {"judge": "j0", "family": "other"}}, covariates={})
    # an implied level is read, not drawn: a new judge of family `gemma` reads its column
    eta = f._linear(_cand("new", "item000", "item001"),
                    {"new": data.instrument_decomposition.resolve_new([{"judge": "j0"}])[0]}, {})
    assert eta.variance == pytest.approx(5 * PRIORS.spreads.start_spread ** 2)


def test_rebuilding_needs_the_coordinates(independent: Posterior[str, str]) -> None:
    draws = independent.draws()
    assert draws.coordinates.names == independent.model.latent.treatments.coordinates
    again = rebuilt(independent.data, priors=PRIORS, draws=draws)
    np.testing.assert_array_equal(again.coordinates.draws, independent.coordinates.draws)
    stale = PosteriorDraws(sampling=draws.sampling, spreads=draws.spreads, effects=draws.effects,
                           coordinates=Sample.of(("mean[0]",), draws.coordinates.chains[..., :1]),
                           divergences=draws.divergences)
    with pytest.raises(ValueError, match="this model has"):
        rebuilt(independent.data, priors=PRIORS, draws=stale)


# ---- a new instrument at the mode ----------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def mode() -> PairwiseFit[str, str]:
    cs, _ = simulate(np.random.default_rng(12), 8, ((0.6, 1.0, 0), (-0.4, 0.0, 9)), 400, su=0.4, sv=0.4, sw=0.4,
                     sz=0.4, group=np.array([0] * 4 + [1] * 4))
    return fit(data_of(cs, 8, 2), priors=PRIORS, fitting=FITTING)


def test_the_mode_s_forecast_is_the_plug_in_where_every_effect_has_a_column(mode: PairwiseFit[str, str]) -> None:
    m = mode.model
    seen = [(a, b, s) for (a, b, s) in sorted(m.w) if (a, s) in m.v][:6]
    cs = [_cand(mode.data.instruments[s], mode.data.items[a], mode.data.items[b], first_affine=float(a < 4))
          for a, b, s in seen]
    for c in cs:
        assert mode._linear(c, {}, {}).variance == 0.0
    np.testing.assert_allclose(mode.predict(cs, new={}, covariates={}), plug_in(mode, cs), rtol=0.0, atol=1e-13)


def test_the_mode_integrates_a_new_instrument_over_its_prior(mode: PairwiseFit[str, str]) -> None:
    """A new instrument's terms at bias_sd, its four spreads at the start: one Gaussian whose variance is their sum,
    nearer 0.5 than the plug-in (which puts every new effect at zero) and equal to a Monte Carlo average over the same
    Gaussian to its error."""
    c = _cand("new", "item000", "item005", first_affine=1.0)
    eta = mode._linear(c, {"new": {INSTRUMENT: pairwise.new_instrument_level(0)}}, {})
    start = PRIORS.spreads.start_spread
    assert eta.variance == pytest.approx(2 * BIAS_SD ** 2 + 5 * start ** 2)
    assert eta.mean == pytest.approx(mode.quality(0) - mode.quality(5))
    (p,) = mode.predict([c], new={"new": {}}, covariates={})
    (q,) = plug_in(mode, [c])
    assert q == pytest.approx(float(expit(eta.mean)))
    assert abs(p - 0.5) < abs(q - 0.5)
    z = np.random.default_rng(0).standard_normal(1_000_000)
    mc = expit(eta.mean + math.sqrt(eta.variance) * z)
    assert p == pytest.approx(float(mc.mean()), abs=4 * float(mc.std()) / 1000)


def test_the_mode_integrates_an_unseen_item_and_an_uncompared_pair(mode: PairwiseFit[str, str]) -> None:
    """item999 is unseen: its quality at the total spread and its sensitivity u at instrument1's; the first item's u and
    v have columns, the pair's w and z do not."""
    c = _cand("instrument1", "item000", "item999")
    m = mode.model
    assert (0, 1) in m.u and (0, 1) in m.v
    eta = mode._linear(c, {}, {})
    u, _, w, z = mode.spreads[:, 1]
    assert eta.variance == pytest.approx(mode.total ** 2 + u ** 2 + w ** 2 + z ** 2, rel=1e-12)


def test_win_probability_is_predict_s_two_orders_averaged(mode: PairwiseFit[str, str]) -> None:
    for a, b in (("item000", "item001"), ("item002", "item007")):
        p = mode.predict([_cand("instrument1", a, b), _cand("instrument1", b, a)], new={}, covariates={})
        assert mode.win_probability(1, a, b) == pytest.approx(0.5 * (p[0] + 1.0 - p[1]), abs=1e-15)


def test_gauss_hermite_takes_the_logistic_normal_integral() -> None:
    """Against a trapezoid rule on a fine grid, within the error `GAUSS_HERMITE_NODES` states for sd <= 3."""
    z = np.linspace(-40.0, 40.0, 400_001)
    phi = np.exp(-z * z / 2) / math.sqrt(2 * math.pi)
    for mean, sd in ((0.3, 0.5), (-2.0, 2.0), (1.5, 3.0)):
        ref = float(np.sum(expit(mean + sd * z) * phi) * (z[1] - z[0]))
        assert abs(pairwise.expected_win(mean, sd ** 2) - ref) < 2e-10


def test_the_instrument_priors_are_stated_and_checked() -> None:
    with pytest.raises(ValueError, match="bias_sd"):
        pairwise.InstrumentPriors(bias_sd=0.0, rate=1.0, floor=1e-3, cap=10.0, start_spread=0.1)
    with pytest.raises(ValueError, match="start"):
        pairwise.InstrumentPriors(bias_sd=1.0, rate=1.0, floor=1e-3, cap=10.0, start_spread=20.0)
    assert PRIORS.instruments == INSTRUMENTS
    with pytest.raises(TypeError):
        PooledSpreads(mean=0.0, mean_sd=1.0, scale=1.0, start_spread=0.1, start_scale=0.5)   # type: ignore[call-arg]
    with pytest.raises(ValueError, match="do not declare"):
        POOLED.__class__(by=("judge",), mean=0.0, mean_sd=1.0, scale=1.0, start_spread=0.1,
                         start_scale=0.5).treatment(InstrumentDecomposition.independent(2).resolved())


def test_coordinates_are_read_by_name() -> None:
    c = Coordinates(names=("a", "b"), draws=np.arange(6.0).reshape(3, 2))
    assert c.holds("b") and not c.holds("c")
    np.testing.assert_array_equal(c.column("b"), [1.0, 3.0, 5.0])
    with pytest.raises(ValueError, match="no coordinate 'c'"):
        c.column("c")
