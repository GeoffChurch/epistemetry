"""Value equality for the frozen records that hold arrays (a replay's design, truth, orders and runs; a decision
point's evidence; an escalation's outcome).

A dataclass's generated `==` compares its fields with `==`, which an array answers element by element, so it cannot
say whether two records are equal and raises instead; those records were declared `eq=False`, comparable only by
identity, and a guard that several policies share one truth compared its fields by hand
(GeoffChurch/REU_Slum_Optimization's fourth replay, its note 4). `ByValue` compares by what a record holds: arrays by
shape, dtype and elements, a NaN equal to a NaN (a level never computed in both), a random generator by its bit
generator's state, containers element by element, anything else with `==`. A record compared by value is not hashable:
what it holds can be an array, which is not a key. A subclass is a dataclass declared `eq=False`, so the dataclass
machinery leaves this `__eq__` in place.
"""
from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from typing import Any, ClassVar

import numpy as np


class ByValue:
    """A frozen dataclass's records compared by value, arrays included (the module's doc)."""

    __hash__ = None  # type: ignore[assignment]   # what it holds can be an array, which is not a key
    #: Declared so a type checker knows a record compared by value is a dataclass.
    __dataclass_fields__: ClassVar[dict[str, dataclasses.Field[Any]]]

    def __eq__(self, other: object) -> bool:
        if type(other) is not type(self):
            return NotImplemented
        return all(_same(getattr(self, f.name), getattr(other, f.name))
                   for f in dataclasses.fields(self))


def _same(a: object, b: object) -> bool:
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return (isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.shape == b.shape
                and a.dtype == b.dtype and bool(np.array_equal(a, b, equal_nan=a.dtype.kind in "fc")))
    if isinstance(a, np.random.Generator) or isinstance(b, np.random.Generator):
        return (isinstance(a, np.random.Generator) and isinstance(b, np.random.Generator)
                and type(a.bit_generator) is type(b.bit_generator)
                and _same(a.bit_generator.state, b.bit_generator.state))
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return type(a) is type(b) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    return bool(a == b)
