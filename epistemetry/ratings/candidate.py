"""A comparison that could be made. Its own module so that `epistemetry.ratings.pairwise` (whose fit at the mode
forecasts it), `epistemetry.ratings.selection` (which scores candidates by how much they would shrink a target's
variance) and `epistemetry.ratings.posterior` (which predicts their outcomes) can all name it: it imports none of
them, so its labels' type variables are its own, bound as `pairwise.Item` and `pairwise.Instrument` are."""
from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass
from typing import Generic, TypeVar

#: Old-style TypeVars, for beartype's sake (`pairwise.Item`'s note).
Item = TypeVar("Item", bound=Hashable)
Instrument = TypeVar("Instrument", bound=Hashable)


@dataclass(frozen=True, kw_only=True)
class Candidate(Generic[Item, Instrument]):
    """A comparison that could be made: `first` shown first, by `instrument`."""

    instrument: Instrument
    first: Item
    second: Item
    first_affine: float
    second_affine: float
