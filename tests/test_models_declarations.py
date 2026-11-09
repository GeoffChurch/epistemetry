"""Declarations: attributes, implications, the tree, factors, spreads and fixed effects (the latent-model spec, §2).

Carried over from a consumer's `consumer/tests/test_factors.py` (the store's factors), re-expressed in
the declared grammar: absent as a level, an implied factor computed and checked against what is recorded, a cycle of
implications refused, a contradicted nesting refused, an unknown name refused. The rest of that file stays with
consumer's own layer (reading the store, topics, the shipped `factors.yaml`, contrasts and residual factors).
"""
from __future__ import annotations

import pytest

from epistemetry.models.declarations import (
    ABSENT, AbsentLevel, Categorical, Covariate, Declarations, Factor, FixedEffect, Flat, GroupedSpread, Implied,
    Intercept, Nesting, Normal, NotApplicable, Observation, Ordered, Otherwise, Part, PerLevel, Spread, Tree,
    Raw, Undefined,
)
from epistemetry.models.kernels import FinitePoolNesting, Identity, Log2, SquaredExponential, Table


def cat(name: str) -> Categorical:
    return Categorical(name=name, absent=AbsentLevel())


def obs(**levels: str) -> Observation:
    return Observation(levels=levels, covariates={})


def main(name: str) -> Factor:
    return Factor(name=name, parts=(Part(attribute=name, kernel=Identity()),), spread=Spread(name=f"{name}_sd"), centering=Raw())


def decl(*attributes: Categorical | Ordered, implications: tuple[Implied | Tree, ...] = (),
         nestings: tuple[Nesting, ...] = (), factors: tuple[Factor, ...] = (),
         fixed: tuple[FixedEffect, ...] = (), covariates: tuple[str, ...] = ()) -> Declarations:
    return Declarations(attributes=attributes, implications=implications, nestings=nestings, factors=factors,
                        fixed=fixed, covariates=covariates)


# -- attributes and absent (consumer: every recorded attribute is a factor and absent is a level) --------------------

def test_an_attribute_an_observation_lacks_is_absent() -> None:
    d = decl(cat("model"), cat("prompt"))
    rows = d.resolve([obs(model="m1", prompt="p1"), obs(model="m2")])
    assert rows[1]["prompt"] == ABSENT and rows[0]["prompt"] == "p1"


def test_a_recorded_level_may_not_spell_absent() -> None:
    with pytest.raises(ValueError, match="absent"):
        decl(cat("model")).resolve([obs(model=ABSENT)])


def test_an_undeclared_attribute_in_an_observation_is_refused() -> None:
    with pytest.raises(ValueError, match="seed"):
        decl(cat("model")).resolve([obs(model="m1", seed="7")])


def test_observations_carry_exactly_the_declared_covariates() -> None:
    d = decl(cat("judge"), covariates=("affinity",))
    with pytest.raises(ValueError, match="affinity"):
        d.resolve([obs(judge="j1")])


# -- implications (consumer: an implied factor is computed and must agree with what is recorded) ---------------------

def research() -> Implied:
    return Implied(name="research", sources=("commit",), table=((("c1",), "scripted"),),
                   elsewhere=Otherwise(level="agentic"))


def test_an_implied_attribute_is_computed_and_must_agree_with_what_is_recorded() -> None:
    d = decl(cat("commit"), cat("research"), implications=(research(),))
    rows = d.resolve([obs(commit="c1"), obs(commit="c2")])
    assert [r["research"] for r in rows] == ["scripted", "agentic"]
    with pytest.raises(ValueError, match="research"):
        d.resolve([obs(commit="c1", research="agentic")])


def test_a_partial_mapping_leaves_the_implied_attribute_absent_where_it_is_undefined() -> None:
    d = decl(cat("arm"), Categorical(name="softening", absent=NotApplicable()),
             implications=(Implied(name="softening", sources=("arm",),
                                   table=((("cap90",), "shipped"), (("softmax",), "softmax")),
                                   elsewhere=Undefined()),))
    rows = d.resolve([obs(arm="softmax"), obs(arm="vecmap_ft")])
    assert rows[0]["softening"] == "softmax" and rows[1]["softening"] == ABSENT


def test_a_mapping_may_read_several_sources() -> None:
    code = Implied(name="training_code", sources=("commit", "family"),
                   table=((("c1", "own"), "k1"), (("c2", "own"), "k1"), (("c2", "vecmap"), "h1")),
                   elsewhere=Undefined())
    d = decl(cat("commit"), cat("family"), cat("training_code"), implications=(code,))
    rows = d.resolve([obs(commit="c1", family="own"), obs(commit="c2", family="vecmap"),
                      obs(commit="c1", family="vecmap")])
    assert [r["training_code"] for r in rows] == ["k1", "h1", ABSENT]


def test_implications_in_a_cycle_are_refused() -> None:
    with pytest.raises(ValueError, match="cycle"):
        decl(cat("x"), cat("y"),
             implications=(Implied(name="x", sources=("y",), table=(), elsewhere=Otherwise(level="a")),
                           Implied(name="y", sources=("x",), table=(), elsewhere=Otherwise(level="b"))))


def test_an_attribute_implied_twice_is_refused() -> None:
    with pytest.raises(ValueError, match="research"):
        decl(cat("commit"), cat("research"), implications=(research(), research()))


# -- nesting (consumer: a nesting the records contradict is refused) --------------------------------------------------

def test_a_nesting_the_observations_contradict_is_refused() -> None:
    d = decl(cat("model"), cat("model_digest"), nestings=(Nesting(outer="model", inner="model_digest"),))
    d.resolve([obs(model="m1", model_digest="d1"), obs(model="m2", model_digest="d2"), obs(model="m1")])
    with pytest.raises(ValueError, match="d1"):
        d.resolve([obs(model="m1", model_digest="d1"), obs(model="m2", model_digest="d1")])


# -- names (consumer: an unknown name in the declarations is refused) -------------------------------------------------

@pytest.mark.parametrize("build", [
    lambda: decl(cat("model"), factors=(main("prompt"),)),
    lambda: decl(cat("model"), nestings=(Nesting(outer="model", inner="prompt"),)),
    lambda: decl(cat("model"), implications=(Implied(name="model", sources=("prompt",), table=(),
                                                     elsewhere=Otherwise(level="a")),)),
    lambda: decl(cat("model"), factors=(Factor(name="m", parts=(Part(attribute="model", kernel=Identity()),),
                                                spread=GroupedSpread(by="prompt", names=()), centering=Raw()),)),
    lambda: decl(cat("model"), fixed=(FixedEffect(name="b", columns=PerLevel(attribute="prompt"), prior=Flat()),)),
])
def test_an_unknown_name_in_the_declarations_is_refused(build: object) -> None:
    with pytest.raises(ValueError, match="prompt"):
        build()                                                       # type: ignore[operator]


def test_a_name_declared_twice_is_refused() -> None:
    with pytest.raises(ValueError, match="model"):
        decl(cat("model"), cat("model"))
    with pytest.raises(ValueError, match="model"):
        decl(cat("model"), factors=(main("model"), main("model")))


def test_a_factor_needs_distinct_parts() -> None:
    with pytest.raises(ValueError, match="part"):
        Factor(name="f", parts=(), spread=Spread(name="s"), centering=Raw())
    with pytest.raises(ValueError, match="model"):
        Factor(name="f", parts=(Part(attribute="model", kernel=Identity()),) * 2, spread=Spread(name="s"), centering=Raw())


def test_a_kernel_must_suit_its_attribute() -> None:
    size = Ordered(name="size", coordinate=Log2(), absent=AbsentLevel())
    quantile = Ordered(name="quantile", coordinate=Table(values=(("row_max", 0.0),)), absent=AbsentLevel())
    with pytest.raises(ValueError, match="size"):
        decl(size, factors=(Factor(name="f", parts=(Part(attribute="size", kernel=Identity()),),
                                   spread=Spread(name="s"), centering=Raw()),))
    with pytest.raises(ValueError, match="model"):
        decl(cat("model"), factors=(Factor(name="f", parts=(Part(attribute="model",
                                                                  kernel=SquaredExponential(length="l")),),
                                            spread=Spread(name="s"), centering=Raw()),))
    with pytest.raises(ValueError, match="quantile"):
        decl(quantile, factors=(Factor(name="f", parts=(Part(attribute="quantile",
                                                              kernel=FinitePoolNesting(pool=200.0)),),
                                       spread=Spread(name="s"), centering=Raw()),))


# -- the tree (spec §2.2): child -> parent, compiled to one partial mapping per depth, counted from the root --------

def arms_tree() -> Tree:
    return Tree(name="arm", source="arm",
                parent=(("cap90", "old_kernel"), ("cap99", "cap90"), ("gated", "cap90")))


def test_a_tree_is_counted_from_the_root() -> None:
    d = decl(cat("arm"), implications=(arms_tree(),))
    t = arms_tree()
    assert t.depths == ("arm@0", "arm@1", "arm@2")
    rows = d.resolve([obs(arm="cap99"), obs(arm="cap90"), obs(arm="old_kernel"), obs(arm="vecmap_ft")])
    assert [[r[a] for a in t.depths] for r in rows] == [
        ["old_kernel", "cap90", "cap99"],
        ["old_kernel", "cap90", ABSENT],
        ["old_kernel", ABSENT, ABSENT],
        ["vecmap_ft", ABSENT, ABSENT],                  # an arm the tree does not name is its own root
    ]


def test_a_trees_depths_are_not_applicable_past_an_arms_own() -> None:
    assert all(isinstance(a.absent, NotApplicable) for a in arms_tree().attributes)


def test_a_tree_with_a_cycle_or_two_parents_is_refused() -> None:
    with pytest.raises(ValueError, match="cycle"):
        Tree(name="arm", source="arm", parent=(("a", "b"), ("b", "a")))
    with pytest.raises(ValueError, match="cap99"):
        Tree(name="arm", source="arm", parent=(("cap99", "cap90"), ("cap99", "old_kernel")))


# -- spreads and fixed effects ---------------------------------------------------------------------------------------

def test_a_grouped_spread_names_a_spread_per_group() -> None:
    g = GroupedSpread(by="own", names=(("own", "residual_own_sd"), ("baseline", "residual_sd")))
    assert g.hyperparameters == ("residual_own_sd", "residual_sd")
    with pytest.raises(ValueError, match="own"):
        GroupedSpread(by="own", names=(("own", "a"), ("own", "b")))


def test_a_fixed_effects_prior_is_required_and_a_normal_one_states_its_sd() -> None:
    FixedEffect(name="mean", columns=Intercept(), prior=Flat())
    with pytest.raises(ValueError, match="sd"):
        Normal(sd=0.0)
    d = decl(cat("judge"), covariates=("affinity",),
             fixed=(FixedEffect(name="gamma", columns=Covariate(name="affinity"), prior=Normal(sd=1.0)),))
    assert d.fixed[0].name == "gamma"
    with pytest.raises(ValueError, match="slope"):
        decl(cat("judge"), fixed=(FixedEffect(name="g", columns=Covariate(name="slope"), prior=Flat()),))
