"""The compiled design, its drop rule, covariance and aliasing readout (the latent-model spec, §2.3, §2.4, §2.6).

Carried over from a consumer's `consumer/tests/test_factors.py`, re-expressed in the declared grammar:
a design leaves out what does not vary among its units, factors of one structure merge (a tuple with a constant part
into its other parts' factor), a factor every unit lacks is left out, aliasing is read from the design, a declared
nesting marks its aliases expected (complete and partial), and independent aliases are reported apart. consumer's declarations there (its topic, every recorded
attribute a main factor, each main factor's tuple with the topic) are stated here by `_consumer`, as consumer will
state them in its own declaration file.

consumer's tree covariance and its whole cell covariance (`scheduler/factors.py`, `_tree_cov` and `cell_cov` at
a consumer 88a31ac1) are recomputed here from their formulas, not imported, and reproduced from declarations.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest

from epistemetry.models.declarations import (
    ABSENT, AbsentLevel, Categorical, Covariate, Declarations, Factor, FinitePoolScale, FixedEffect, Flat,
    GroupedSpread, Implied, Intercept, Loading, Nesting, Normal, NotApplicable, Observation, Ordered, Otherwise, Part,
    PerLevel, PerLevelTimes, PowerScale, Raw, ScaledSpread, Spread, Tree, Undefined,
)
from epistemetry.models.kernels import Exponential, FinitePoolNesting, Identity, Log2, SquaredExponential, Table
from epistemetry.models.lgm import Design, Structure, _level_components

#: consumer's threshold for a partial alias, now the caller's to state (it was `factors.PARTIAL`).
PARTIAL = 0.7


def cat(name: str) -> Categorical:
    return Categorical(name=name, absent=AbsentLevel())


def main(name: str) -> Factor:
    return Factor(name=name, parts=(Part(attribute=name, kernel=Identity()),), spread=Spread(name=f"{name}_sd"), centering=Raw())


def joint(*names: str) -> Factor:
    return Factor(name=":".join(names), parts=tuple(Part(attribute=n, kernel=Identity()) for n in names),
                  spread=Spread(name=":".join(names) + "_sd"), centering=Raw())


def _consumer(keys: Sequence[str], *, tuples: Sequence[tuple[str, ...]] = (),
             nestings: Sequence[Nesting] = ()) -> Declarations:
    """consumer's declarations as its factor layer builds them: the topic and every recorded key a main factor, each
    main factor's tuple with the topic, then the declared tuples."""
    keys = sorted(keys)
    default = [(k, "topic") for k in keys]
    return Declarations(attributes=tuple(cat(n) for n in ("topic", *keys)), implications=(),
                        nestings=tuple(nestings),
                        factors=(main("topic"), *(main(k) for k in keys),
                                 *(joint(*t) for t in default), *(joint(*t) for t in tuples if t not in default)),
                        fixed=(), covariates=())


def units(rows: Sequence[dict[str, str]]) -> list[Observation]:
    return [Observation(levels=r, covariates={}) for r in rows]


def _records() -> list[dict[str, str]]:
    return [{"model": "m1", "commit": "c1", "prompt": "p1", "topic": "b1"},
            {"model": "m2", "commit": "c1", "prompt": "p1", "topic": "b1"},
            {"model": "m1", "commit": "c2", "prompt": "p1", "topic": "b2"},
            {"model": "m2", "commit": "c2", "topic": "b2"}]


# -- the drop rule (consumer's, then the generalizations) --------------------------------------------------------------

def test_a_design_leaves_out_what_does_not_vary_among_its_units() -> None:
    d = Design.of(_consumer(("model", "commit", "prompt")), units(_records()[:2]))  # one topic, commit and prompt
    # and `model:topic`, whose part `topic` is constant, splits them as `model` does
    assert d.structure.factors == (("model", "model:topic"),)
    assert d.factors[0].levels == (("m1",), ("m2",)) and d.factors[0].level_of.tolist() == [0, 1]


def test_a_tuple_with_a_constant_part_is_merged_into_its_other_parts() -> None:
    """On consumer's store of 2026-09-30 `concept.draws` held one level over the rated items, and its
    `concept.draws:topic` reproduced `topic` exactly, taking a share for nothing."""
    rows = [{"model": ("m1", "m2")[i % 2], "prompt": "p1", "topic": ("b1", "b1", "b2", "b2")[i]} for i in range(4)]
    d = Design.of(_consumer(("model", "prompt"), tuples=(("model", "prompt"),)), units(rows))
    # `prompt:topic` reproduces `topic`, and the declared `model:prompt` `model`
    assert d.structure == Structure(factors=(("topic", "prompt:topic"), ("model", "model:prompt"), ("model:topic",)),
                                    left_out=("prompt",))


def test_a_factor_every_unit_lacks_is_left_out() -> None:
    d = Design.of(_consumer(("model", "commit", "prompt", "model_digest")), units(_records()))
    assert "model_digest" not in d.names


def test_two_main_factors_with_one_partition_are_merged_and_named() -> None:
    """The comparisons see only their sum, so one compiled factor with one spread carries both names (on consumer's
    store of 2026-11-04, `concept.items`, `concept.k`, `concept.max_calls` and `concept.merge`), and either name
    reads it; the joint factors that repeat them merge into them too."""
    rows = [{"model": m, "prompt": p, "topic": t}
            for m, p, t in [("m1", "p1", "b1"), ("m1", "p1", "b2"), ("m2", "p2", "b1")]]
    d = Design.of(_consumer(("model", "prompt")), units(rows))
    assert d.structure == Structure(factors=(("topic",), ("model", "prompt"), ("model:topic", "prompt:topic")),
                                    left_out=())
    assert d.factor("prompt") is d.factor("model") and d.factor("prompt").spreads == ("model_sd",)
    assert "prompt_sd" not in d.used


def test_a_joint_factor_whose_part_is_nested_in_another_is_that_part_s_factor() -> None:
    """Each level of `a` has one `b`, so `a:b` splits the units as `a` does; categorical identities are the identity
    over the levels, so the partition alone decides, whatever `b` reads."""
    d = Declarations(attributes=(cat("a"), cat("b")), implications=(), nestings=(),
                     factors=(main("a"), main("b"), joint("a", "b")), fixed=(), covariates=())
    rows = [{"a": a, "b": b} for a, b in (("1", "p"), ("2", "p"), ("3", "q"))]
    assert Design.of(d, units(rows)).structure.factors == (("a", "a:b"), ("b",))


def test_a_joint_factor_merges_into_a_main_factor_declared_after_it() -> None:
    d = Declarations(attributes=(cat("a"), cat("b")), implications=(), nestings=(),
                     factors=(joint("a", "b"), main("a")), fixed=(), covariates=())
    rows = [{"a": x, "b": x} for x in ("1", "2", "3")]
    f = Design.of(d, units(rows)).factor("a:b")
    assert f.name == "a" and f.main and f.names == ("a", "a:b")


def test_of_two_joint_factors_with_one_partition_the_first_declared_carries_both() -> None:
    d = Declarations(attributes=(cat("a"), cat("b"), cat("c")), implications=(), nestings=(),
                     factors=(joint("a", "b"), joint("b", "c")), fixed=(), covariates=())
    rows = [{"a": x, "b": x, "c": x} for x in ("1", "2", "3")]
    assert Design.of(d, units(rows)).structure == Structure(factors=(("a:b", "b:c"),), left_out=())


def test_the_structure_names_what_separates_nothing_and_a_readout_by_it_refuses() -> None:
    d = Design.of(_consumer(("model", "commit", "prompt")), units(_records()[:2]))
    assert d.structure.left_out == ("topic", "commit", "prompt", "commit:topic", "prompt:topic")
    with pytest.raises(ValueError, match="separates nothing"):
        d.factor("commit")
    with pytest.raises(ValueError, match="no factor 'nonesuch'"):
        d.factor("nonesuch")


def test_two_compilations_with_one_structure_compare_equal() -> None:
    """What consumer's cold check asks: whether a batch keeps the factors its last cold fit kept."""
    keys = ("model", "commit", "prompt")
    one = Design.of(_consumer(keys), units(_records()))
    two = Design.of(_consumer(keys), units([*_records(), _records()[0]]))
    three = Design.of(_consumer(keys), units(_records()[:2]))
    assert one.structure == two.structure != three.structure


def test_a_duplicate_with_its_own_grouping_is_not_dropped() -> None:
    """A joint factor with the same partition and kernel as another but its spread grouped differently changes the
    covariance, so it separates something."""
    grouped = Factor(name="ab_grouped", parts=(Part(attribute="a", kernel=Identity()),
                                               Part(attribute="b", kernel=Identity())),
                     spread=GroupedSpread(by="c", names=(("1", "s1"), ("2", "s2"), ("3", "s2"))), centering=Raw())
    d = Declarations(attributes=(cat("a"), cat("b"), cat("c")), implications=(), nestings=(),
                     factors=(joint("a", "b"), grouped), fixed=(), covariates=())
    rows = [{"a": x, "b": x, "c": x} for x in ("1", "2", "3")]
    assert Design.of(d, units(rows)).names == ("a:b", "ab_grouped")


def test_factors_whose_sum_is_no_factor_of_their_form_stay_apart() -> None:
    """Two factors over one item, each loaded per instrument, are a rank-two covariance (a panel's quality and its
    residual factor): merged, the model would lose a dimension. Grouped by an attribute inside the tuple, the groups
    never covary, and the two merge."""
    loaded = tuple(Factor(name=f"latent{k}", parts=(Part(attribute="item", kernel=Identity()),),
                          spread=Loading(by="instrument", names=(("0", f"l{k}[0]"), ("1", f"l{k}[1]"))),
                          centering=Raw())
                   for k in range(2))
    grouped = tuple(Factor(name=f"g{k}", parts=(Part(attribute="item", kernel=Identity()),
                                                Part(attribute="instrument", kernel=Identity())),
                           spread=GroupedSpread(by="instrument", names=(("0", f"s{k}[0]"), ("1", f"s{k}[1]"))), centering=Raw())
                    for k in range(2))
    d = Declarations(attributes=(cat("item"), cat("instrument")), implications=(), nestings=(),
                     factors=(*loaded, *grouped), fixed=(), covariates=())
    rows = [{"item": t, "instrument": i} for t in ("a", "b", "c") for i in ("0", "1")]
    assert Design.of(d, units(rows)).structure.factors == (("latent0",), ("latent1",), ("g0", "g1"))


def size_v(spread: str, *names: str) -> Factor:
    """A factor over `names` (identity) and consumer's curve over size and V."""
    return Factor(name=spread, parts=(*(Part(attribute=n, kernel=Identity()) for n in names),
                                      Part(attribute="size", kernel=SquaredExponential(length="size_length")),
                                      Part(attribute="V", kernel=SquaredExponential(length="v_length"))),
                  spread=Spread(name=spread), centering=Raw())


def test_an_ordered_part_with_one_level_drops_out_of_its_tuple_not_the_factor() -> None:
    d = Declarations(attributes=(cat("arm"), Ordered(name="size", coordinate=Log2(), absent=AbsentLevel()),
                                 Ordered(name="V", coordinate=Log2(), absent=AbsentLevel())),
                     implications=(), nestings=(), factors=(size_v("arm_sd", "arm"),), fixed=(), covariates=())
    rows = [{"arm": a, "size": s, "V": "5000"} for a in ("x", "y") for s in ("2", "8")]
    f = Design.of(d, units(rows)).factors[0]
    assert f.parts == ("arm", "size")                       # V, at one level, is out of the tuple
    assert f.levels == (("x", "2"), ("x", "8"), ("y", "2"), ("y", "8"))


def test_not_applicable_separates() -> None:
    """A depth of the tree with one applicable arm still adds its shift to that arm, as consumer's tree does."""
    tree = Tree(name="arm", source="arm", parent=(("cap90", "old_kernel"),))
    d = Declarations(attributes=(Categorical(name="arm", absent=NotApplicable()),), implications=(tree,),
                     nestings=(), factors=tuple(main(a) for a in tree.depths), fixed=(), covariates=())
    design = Design.of(d, units([{"arm": "old_kernel"}, {"arm": "cap90"}, {"arm": "shipped"}]))
    assert design.names == ("arm@0", "arm@1")
    assert design.factors[1].level_of.tolist() == [-1, 0, -1]


# -- covariance --------------------------------------------------------------------------------------------------------

THETA_TREE = {"arm@0_sd": 0.3, "arm@1_sd": 0.07, "arm@2_sd": 0.07}


def _consumer_tree_cov(arms: Sequence[str], parent: dict[str, str], arm_sd: float, shift_sd: float) -> np.ndarray:
    """consumer's `_tree_cov`: arm_sd^2 + shift_sd^2 * (common - 1) for two arms of one root, 0 otherwise."""
    def path(a: str) -> list[str]:
        out = [a]
        while out[-1] in parent:
            out.append(parent[out[-1]])
        return out[::-1]
    t = np.zeros((len(arms), len(arms)))
    for i, a in enumerate(arms):
        for j, b in enumerate(arms):
            pa, pb = path(a), path(b)
            if pa[0] != pb[0]:
                continue
            common = 0
            for x, y in zip(pa, pb):
                if x != y:
                    break
                common += 1
            t[i, j] = arm_sd ** 2 + shift_sd ** 2 * (common - 1)
    return t


PARENT = {"cap90": "old_kernel", "cap99": "cap90", "gated": "cap90"}


def _tree_declarations() -> tuple[Declarations, Tree]:
    tree = Tree(name="arm", source="arm", parent=tuple(PARENT.items()))
    factors = tuple(Factor(name=a, parts=(Part(attribute=a, kernel=Identity()),),
                           spread=Spread(name="arm_sd" if k == 0 else "shift_sd"), centering=Raw())
                    for k, a in enumerate(tree.depths))
    return Declarations(attributes=(Categorical(name="arm", absent=NotApplicable()),), implications=(tree,),
                        nestings=(), factors=factors, fixed=(), covariates=()), tree


def test_root_counted_depths_reproduce_consumers_tree_covariance() -> None:
    d, _ = _tree_declarations()
    arms = ["old_kernel", "cap90", "cap99", "gated", "shipped", "vecmap_ft", "cap99"]
    design = Design.of(d, units([{"arm": a} for a in arms]))
    got = design.covariance({"arm_sd": 0.3, "shift_sd": 0.07})
    assert np.allclose(got, _consumer_tree_cov(arms, PARENT, 0.3, 0.07), atol=1e-15)


def _consumer_cell_cov(cells: Sequence[tuple[str, str, str, float, float]], own: frozenset[str],
                     h: dict[str, float]) -> np.ndarray:
    """consumer's `cell_cov`, cells (arm, venue, kind, size, V): the curve over size and V times the arm's (tree),
    kind's, arm-on-kind's, venue's and the interaction's (its scale by own or baseline) covariances."""
    arm = np.array([c[0] for c in cells])
    venue = np.array([c[1] for c in cells])
    kind = np.array([c[2] for c in cells])
    z, v = np.log2([c[3] for c in cells]), np.log2([c[4] for c in cells])
    curve = (np.exp(-(z[:, None] - z[None, :]) ** 2 / (2 * h["size_length"] ** 2))
             * np.exp(-(v[:, None] - v[None, :]) ** 2 / (2 * h["v_length"] ** 2)))
    same_venue, same_arm = venue[:, None] == venue[None, :], arm[:, None] == arm[None, :]
    same_kind = kind[:, None] == kind[None, :]
    tree = _consumer_tree_cov(list(arm), PARENT, h["arm_sd"], h["shift_sd"])
    residual = np.where(np.isin(arm, list(own))[:, None], h["residual_own_sd"] ** 2, h["residual_sd"] ** 2)
    return curve * (tree + h["kind_sd"] ** 2 * same_kind + h["arm_kind_sd"] ** 2 * (same_kind & same_arm)
                    + h["venue_sd"] ** 2 * same_venue + residual * (same_venue & same_arm))


def test_consumers_cell_covariance_is_a_set_of_declarations() -> None:
    """Every factor of consumer's model a curve over size and V with tied lengths, the tree's depths with one shift
    spread, kind a mapping from venue, and the interaction's spread grouped by own or baseline (spec §8)."""
    own = frozenset({"old_kernel", "cap90", "cap99", "gated", "shipped"})
    kinds = {"frnews": "mismatched", "hunews": "mismatched", "dewiki": "matched"}
    tree = Tree(name="arm", source="arm", parent=tuple(PARENT.items()))
    curve = (Part(attribute="size", kernel=SquaredExponential(length="size_length")),
             Part(attribute="V", kernel=SquaredExponential(length="v_length")))

    def factor(name: str, spread: Spread | GroupedSpread, *names: str) -> Factor:
        return Factor(name=name, parts=(*(Part(attribute=n, kernel=Identity()) for n in names), *curve),
                      spread=spread, centering=Raw())

    d = Declarations(
        attributes=(Categorical(name="arm", absent=NotApplicable()), cat("venue"), cat("kind"), cat("own"),
                    Ordered(name="size", coordinate=Log2(), absent=AbsentLevel()),
                    Ordered(name="V", coordinate=Log2(), absent=AbsentLevel())),
        implications=(tree,
                      Implied(name="kind", sources=("venue",), table=tuple(((k,), v) for k, v in kinds.items()),
                              elsewhere=Undefined()),
                      Implied(name="own", sources=("arm",), table=tuple(((a,), "own") for a in sorted(own)),
                              elsewhere=Otherwise(level="baseline"))),
        nestings=(),
        factors=(*(factor(a, Spread(name="arm_sd" if k == 0 else "shift_sd"), a) for k, a in enumerate(tree.depths)),
                 factor("kind", Spread(name="kind_sd"), "kind"),
                 factor("arm_kind", Spread(name="arm_kind_sd"), "arm", "kind"),
                 factor("venue", Spread(name="venue_sd"), "venue"),
                 factor("interaction", GroupedSpread(by="own", names=(("own", "residual_own_sd"),
                                                                     ("baseline", "residual_sd"))),
                        "arm", "venue")),
        fixed=(FixedEffect(name="mean", columns=Intercept(), prior=Flat()),), covariates=())
    arms = ("old_kernel", "cap90", "cap99", "shipped", "vecmap_ft")
    cells = [(a, ven, kinds[ven], z, vv) for a in arms for ven in kinds for z in (2.0, 16.0, 128.0)
             for vv in ((5000.0, 10000.0) if z == 16.0 else (5000.0,))]
    rows = [{"arm": a, "venue": ven, "size": f"{z:g}", "V": f"{vv:g}"} for a, ven, _, z, vv in cells]
    h = {"arm_sd": 0.31, "shift_sd": 0.05, "kind_sd": 0.12, "arm_kind_sd": 0.04, "venue_sd": 0.09,
         "residual_own_sd": 0.0006, "residual_sd": 0.158, "size_length": 1.7, "v_length": 2.2}
    design = Design.of(d, units(rows))
    assert design.hyperparameters == tuple(sorted(h))
    assert np.allclose(design.covariance(h), _consumer_cell_cov(cells, own, h), atol=1e-14)
    assert design.fixed.labels == ("mean[(intercept)]",)


def test_a_spread_grouped_by_the_observation_scales_each_reading() -> None:
    """The family's seed draw grouped by each observation's softening (spec §2.5's alternative): between groups the
    covariance is sigma_g(i) * sigma_g(j) * k, and an observation the grouping does not apply to takes the group its
    absent rule names."""
    d = Declarations(attributes=(cat("seed"), Categorical(name="softening", absent=NotApplicable())),
                     implications=(), nestings=(),
                     factors=(Factor(name="draw", parts=(Part(attribute="seed", kernel=Identity()),),
                                     spread=GroupedSpread(by="softening", names=(("softmax", "soft_sd"),
                                                                                 ("shipped", "own_sd"),
                                                                                 (ABSENT, "external_sd"))), centering=Raw()),),
                     fixed=(), covariates=())
    rows = [{"seed": "103", "softening": "softmax"}, {"seed": "103", "softening": "shipped"}, {"seed": "103"},
            {"seed": "104", "softening": "softmax"}]
    c = Design.of(d, units(rows)).covariance({"soft_sd": 0.3, "own_sd": 0.1, "external_sd": 0.2})
    assert c[0, 1] == pytest.approx(0.3 * 0.1) and c[0, 2] == pytest.approx(0.3 * 0.2)
    assert c[0, 0] == pytest.approx(0.09) and c[0, 3] == 0.0


def _seed_draw(scale: FinitePoolScale | PowerScale, kernel: FinitePoolNesting | Exponential) -> Declarations:
    """consumer's family seed draw (spec §2.5): (venue, seed, family) over log size, its spread grouped by own arm or
    baseline and weighted by a scale in size."""
    return Declarations(
        attributes=(cat("venue"), Categorical(name="seed", absent=NotApplicable()), cat("family"), cat("own"),
                    Ordered(name="size", coordinate=Log2(), absent=AbsentLevel())),
        implications=(), nestings=(),
        factors=(Factor(name="draw", parts=(Part(attribute="venue", kernel=Identity()),
                                            Part(attribute="seed", kernel=Identity()),
                                            Part(attribute="family", kernel=Identity()),
                                            Part(attribute="size", kernel=kernel)),
                        spread=ScaledSpread(spread=GroupedSpread(by="own", names=(("own", "own_sd"),
                                                                                  ("baseline", "base_sd"))),
                                            scale=scale), centering=Raw()),),
        fixed=(), covariates=())


DRAW_ROWS = [{"venue": v, "seed": s, "family": f, "own": "own" if f == "softcooc" else "baseline", "size": z}
             for v in ("frnews", "dewiki") for s in ("101", "102") for f in ("softcooc", "vecmap")
             for z in ("2", "8", "32", "128")] + [{"venue": "frnews", "family": "softcooc", "own": "own", "size": "8"}]


@pytest.mark.parametrize("scale, kernel", [
    (FinitePoolScale(attribute="size", pool=200.0), FinitePoolNesting(pool=200.0)),
    (PowerScale(attribute="size", exponent="g", at=4.0), Exponential(length="l")),
])
def test_a_scaled_spread_weights_each_reading_by_its_size(scale: FinitePoolScale | PowerScale,
                                                           kernel: FinitePoolNesting | Exponential) -> None:
    """The covariance is sigma_g(i) w(z_i) sigma_g(j) w(z_j) k(z_i, z_j) within a (venue, seed, family) level and zero
    across them; a unit without a seed reads no draw (not applicable). Finite pool: w = sqrt(1/z - 1/200), so the
    variance at size z is sigma^2 (1/z - 1/Z); power: w = (z / 16)^(-g / 2)."""
    theta = {"own_sd": 0.3, "base_sd": 0.7, "g": 0.8, "l": 2.5}
    design = Design.of(_seed_draw(scale, kernel), units(DRAW_ROWS))
    c = design.covariance({h: theta[h] for h in design.hyperparameters})

    def w(z: float) -> float:
        if isinstance(scale, FinitePoolScale):
            return float(np.sqrt(1 / z - 1 / 200))
        return float((z / 16) ** (-theta["g"] / 2))

    for i, a in enumerate(DRAW_ROWS):
        for j, b in enumerate(DRAW_ROWS):
            same = all(a.get(k) == b.get(k) for k in ("venue", "seed", "family")) and "seed" in a and "seed" in b
            za, zb = float(a["size"]), float(b["size"])
            k = float(kernel.matrix(np.log2([za]), np.log2([zb]), theta=theta)[0, 0])
            sd = {"own": theta["own_sd"], "baseline": theta["base_sd"]}
            want = sd[a["own"]] * w(za) * sd[b["own"]] * w(zb) * k if same else 0.0
            assert c[i, j] == pytest.approx(want, rel=1e-12, abs=1e-15)
    draw = design.factors[0]
    assert np.allclose(draw.variance(theta), np.diag(c), rtol=1e-12, atol=0)


def test_a_scale_reads_the_unit_s_own_size_and_refuses_a_unit_without_one() -> None:
    d = _seed_draw(FinitePoolScale(attribute="size", pool=200.0), FinitePoolNesting(pool=200.0))
    with pytest.raises(ValueError, match="size"):
        Design.of(d, units([{"venue": "v", "seed": "1", "family": "f", "own": "own"},
                            {"venue": "v", "seed": "2", "family": "f", "own": "own", "size": "8"}]))


def test_a_scale_must_suit_its_attribute() -> None:
    with pytest.raises(ValueError, match="Log2"):
        Declarations(attributes=(cat("seed"), Ordered(name="q", coordinate=Table(values=(("a", 0.0),)),
                                                      absent=AbsentLevel())),
                     implications=(), nestings=(),
                     factors=(Factor(name="f", parts=(Part(attribute="seed", kernel=Identity()),),
                                     spread=ScaledSpread(spread=Spread(name="s"),
                                                         scale=FinitePoolScale(attribute="q", pool=1.0)), centering=Raw()),),
                     fixed=(), covariates=())
    with pytest.raises(ValueError, match="categorical"):
        Declarations(attributes=(cat("seed"),), implications=(), nestings=(),
                     factors=(Factor(name="f", parts=(Part(attribute="seed", kernel=Identity()),),
                                     spread=ScaledSpread(spread=Spread(name="s"),
                                                         scale=PowerScale(attribute="seed", exponent="g", at=0.0)), centering=Raw()),),
                     fixed=(), covariates=())


def test_the_level_restricted_algebra_is_the_dense_one() -> None:
    """`cross` over the levels two unit sets read is the block of A K A^T, and the components split by identity parts
    first are those of the whole correlation's non-zeros."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    d = _seed_draw(PowerScale(attribute="size", exponent="g", at=4.0), Exponential(length="l"))
    design = Design.of(d, units(DRAW_ROWS))
    f = design.factors[0]
    theta = {"own_sd": 0.3, "base_sd": 0.7, "g": -0.4, "l": 1.5}
    a = f.incidence(theta)
    dense = a @ f.correlation(theta) @ a.T
    rng = np.random.default_rng(0)
    for _ in range(5):
        i = rng.choice(len(DRAW_ROWS), size=7, replace=False)
        j = rng.choice(len(DRAW_ROWS), size=11, replace=False)
        assert np.allclose(f.cross(theta, i, j), dense[np.ix_(i, j)], rtol=1e-13, atol=0)
    _, want = connected_components(csr_matrix(f.correlation(theta) != 0), directed=False)
    got = _level_components(f, theta)
    assert len(set(zip(got.tolist(), want.tolist()))) == len(set(want.tolist())) == len(set(got.tolist()))


def test_a_group_the_spread_does_not_name_is_refused() -> None:
    d = Declarations(attributes=(cat("seed"), cat("softening")), implications=(), nestings=(),
                     factors=(Factor(name="draw", parts=(Part(attribute="seed", kernel=Identity()),),
                                     spread=GroupedSpread(by="softening", names=(("softmax", "s"),)),
                                     centering=Raw()),),
                     fixed=(), covariates=())
    with pytest.raises(ValueError, match="shipped"):
        Design.of(d, units([{"seed": "1", "softening": "softmax"}, {"seed": "2", "softening": "shipped"}]))


def test_a_factor_contributes_nothing_where_it_does_not_apply() -> None:
    d, _ = _tree_declarations()
    c = Design.of(d, units([{"arm": "cap90"}, {"arm": "old_kernel"}, {}])).covariance({"arm_sd": 0.3,
                                                                                      "shift_sd": 0.07})
    assert c[2].tolist() == [0.0, 0.0, 0.0]


def test_theta_names_exactly_the_declared_hyperparameters() -> None:
    d, _ = _tree_declarations()
    design = Design.of(d, units([{"arm": "old_kernel"}, {"arm": "shipped"}]))   # no arm below a root
    assert design.hyperparameters == ("arm_sd", "shift_sd") and design.used == ("arm_sd",)
    with pytest.raises(ValueError, match="shift_sd"):
        design.covariance({"arm_sd": 0.3})
    with pytest.raises(ValueError, match="length"):
        design.covariance({"arm_sd": 0.3, "shift_sd": 0.1, "length": 1.0})
    with pytest.raises(ValueError, match="arm_sd"):
        design.covariance({"arm_sd": -0.3, "shift_sd": 0.1})


# -- fixed effects (§2.6) ----------------------------------------------------------------------------------------------

def test_fixed_effects_compile_to_columns_with_their_priors() -> None:
    d = Declarations(attributes=(Categorical(name="judge", absent=NotApplicable()),), implications=(), nestings=(),
                     factors=(), covariates=("affinity",),
                     fixed=(FixedEffect(name="mean", columns=Intercept(), prior=Flat()),
                            FixedEffect(name="alpha", columns=PerLevel(attribute="judge"), prior=Normal(sd=0.5)),
                            FixedEffect(name="gamma", columns=PerLevelTimes(attribute="judge", covariate="affinity"),
                                        prior=Normal(sd=1.0)),
                            FixedEffect(name="slope", columns=Covariate(name="affinity"), prior=Normal(sd=2.0))))
    obs = [Observation(levels={"judge": "j1"}, covariates={"affinity": 0.5}),
           Observation(levels={"judge": "j2"}, covariates={"affinity": -1.0}),
           Observation(levels={}, covariates={"affinity": 2.0})]
    f = Design.of(d, obs).fixed
    assert f.labels == ("mean[(intercept)]", "alpha[judge=j1]", "alpha[judge=j2]", "gamma[judge=j1*affinity]",
                        "gamma[judge=j2*affinity]", "slope[affinity]")
    assert f.x.tolist() == [[1.0, 1.0, 0.0, 0.5, 0.0, 0.5],
                            [1.0, 0.0, 1.0, 0.0, -1.0, -1.0],
                            [1.0, 0.0, 0.0, 0.0, 0.0, 2.0]]
    assert f.priors == (Flat(), Normal(sd=0.5), Normal(sd=0.5), Normal(sd=1.0), Normal(sd=1.0), Normal(sd=2.0))


def test_flat_columns_must_be_separable() -> None:
    """Two flat effects spanning one column (an intercept and a column per level) leave REML nothing to restrict."""
    d = Declarations(attributes=(cat("judge"),), implications=(), nestings=(), factors=(), covariates=(),
                     fixed=(FixedEffect(name="mean", columns=Intercept(), prior=Flat()),
                            FixedEffect(name="alpha", columns=PerLevel(attribute="judge"), prior=Flat())))
    with pytest.raises(ValueError, match="alpha"):
        Design.of(d, units([{"judge": "j1"}, {"judge": "j2"}]))


# -- aliasing (consumer's decision 37) ---------------------------------------------------------------------------------

def test_aliasing_is_read_from_the_design() -> None:
    rows = [{"model": m, "prompt": p, "topic": "b1"}
            for m, p in [("m1", "p1"), ("m1", "p1"), ("m2", "p2"), ("m2", "p2")]]
    a = Design.of(_consumer(("model", "prompt")), units(rows)).aliasing(threshold=PARTIAL)
    assert any(set(x.levels) == {"model=m2", "prompt=p2"} for x in a.complete)
    assert any({p.a, p.b} == {"model=m1", "prompt=p1"} and abs(p.correlation) > 0.99 for p in a.partial)


def test_a_declared_nesting_is_an_expected_alias() -> None:
    rows = [{"model": m, "model_digest": dg, "topic": "b1"}
            for m, dg in [("m1", "d1"), ("m1", "d1"), ("m2", "d2"), ("m2", "d2")]]
    d = _consumer(("model", "model_digest"), nestings=(Nesting(outer="model", inner="model_digest"),))
    assert all(x.expected for x in Design.of(d, units(rows)).aliasing(threshold=PARTIAL).complete)


def test_a_declared_nesting_marks_its_partial_aliases_expected_and_no_others() -> None:
    rows = [{"model": m, "model_digest": dg, "prompt": p, "topic": "b1"}
            for m, dg, p in [("m1", "d1", "p1"), ("m1", "d1", "p1"), ("m2", "d2", "p2"), ("m2", "d2", "p2")]]
    d = _consumer(("model", "model_digest", "prompt"), nestings=(Nesting(outer="model", inner="model_digest"),))
    partial = Design.of(d, units(rows)).aliasing(threshold=PARTIAL).partial
    kinds = {frozenset(x.split("=")[0] for x in (p.a, p.b)): p.expected for p in partial}
    assert kinds == {frozenset({"model", "model_digest"}): True,
                     frozenset({"model", "prompt"}): False,
                     frozenset({"model_digest", "prompt"}): False}


def test_independent_aliases_are_reported_separately() -> None:
    """Three aliases at once: a null space of dimension three must not come back as three mixes of all six labels."""
    rows = [("m1", "p1", "c1", "d1"), ("m2", "p2", "c2", "d2"), ("m3", "p3", "c1", "d1"),
            ("m1", "p1", "c2", "d2"), ("m2", "p2", "c1", "d1"), ("m3", "p3", "c2", "d2")]
    recs = [{"model": m, "prompt": p, "commit": c, "dirty": dd, "topic": "b1"} for m, p, c, dd in rows]
    d = _consumer(("model", "prompt", "commit", "dirty"), nestings=(Nesting(outer="model", inner="prompt"),))
    complete = Design.of(d, units(recs)).aliasing(threshold=PARTIAL).complete
    assert len(complete) == 3
    assert {frozenset(a.levels): a.expected for a in complete} == {
        frozenset({"model=m2", "prompt=p2"}): True,
        frozenset({"model=m3", "prompt=p3"}): True,
        frozenset({"commit=c2", "dirty=d2"}): False,
    }


def test_aliasing_reads_main_factors_merged_into_another() -> None:
    """A merge changes the model, not what the units can separate: the readout still says which levels go together,
    and whether a declared nesting expects it."""
    rows = [{"model": m, "model_digest": dg, "prompt": p, "topic": "b1"}
            for m, dg, p in [("m1", "d1", "p1"), ("m1", "d1", "p1"), ("m2", "d2", "p2")]]
    nesting = Nesting(outer="model", inner="model_digest")
    d = Design.of(_consumer(("model", "model_digest", "prompt"), nestings=(nesting,)), units(rows))
    # one topic, so each `(f, topic)` tuple is its `f`
    assert d.structure.factors == (("model", "model_digest", "prompt", "model:topic", "model_digest:topic",
                                    "prompt:topic"),)
    complete = d.aliasing(threshold=PARTIAL).complete
    assert {frozenset(a.levels): a.expected for a in complete} == {
        frozenset({"model=m2", "model_digest=d2"}): True, frozenset({"model=m2", "prompt=p2"}): False}


def test_aliasing_reads_the_main_categorical_factors_only() -> None:
    """A joint factor is aliased with its parts by construction, and an ordered factor's separability is a matter of
    degree (spec §2.4; §11, question 5)."""
    rows = [{"model": m, "topic": t} for m, t in [("m1", "b1"), ("m2", "b1"), ("m1", "b2"), ("m2", "b2")]]
    a = Design.of(_consumer(("model",)), units(rows)).aliasing(threshold=PARTIAL)
    assert a.complete == () and a.partial == ()
