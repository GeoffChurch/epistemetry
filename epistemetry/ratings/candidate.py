"""A comparison that could be made. Its own module so that both `epistemetry.ratings.selection` (which
scores candidates by how much they would shrink a target's variance) and `epistemetry.ratings.posterior`
(which predicts their outcomes) can name it without importing each other."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Generic

from epistemetry.ratings.pairwise import Instrument, Item


@dataclass(frozen=True, kw_only=True)
class Candidate(Generic[Item, Instrument]):
    """A comparison that could be made: `first` shown first, by `instrument`."""

    instrument: Instrument
    first: Item
    second: Item
    first_affine: float
    second_affine: float
