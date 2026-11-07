"""Records: a configuration object (a stopping or escalation rule, a target, a drop rule, a scoring, a spread prior)
as data, and the object rebuilt from that data.

A record is the object's dataclass fields by name, with `type` naming its class within its namespace (below):

    {"type": "epistemetry.AtLevel", "level": 0.05, "margin": {"type": "epistemetry.StandardErrors", "k": 1.0}}

What a field becomes is read off its ANNOTATION, by one function that `record` and `revive` both go through, so the two
cannot disagree about a field: a field annotated with a recordable class, or with a protocol a recordable class
implements (a `StopRule`, a `DrawTarget`), is that object's record; `tuple[X, ...]` and `frozenset[X]` are lists of what
X becomes (a frozenset's sorted); a `Mapping[K, V]` keyed by `int` or `str` is a JSON object of what V becomes, its keys
`str(k)`, sorted, and an int key read back only from its canonical spelling, so a run's per-arm readings round-trip; a
number, a string, a bool or None, or a union of them, is itself (a numpy scalar its Python number); a numpy array
(`np.ndarray`, or a shape annotation over it, `Float[np.ndarray, "m n"]`) of booleans, integers or floats is its dtype's
name, its shape and its elements in C order, a NaN as `None` (an absent measurement's value), so a belief records
(docs/superpowers/specs/2026-11-01-joint-scheduling.md, §2: a statement's belief has a record per implementation,
revived by type). Any other annotation is refused, naming the class, the field and the annotation: a generator is state
rather than data; a NamedTuple would record as a bare list and lose its field names, so configuration that is a
NamedTuple is made a recordable dataclass; and a bare `tuple`, or a `tuple[X, Y]` whose positions mean something, says
nothing a list can be rebuilt as. A value its annotation does not describe is refused too. So a record that saves is one that revives:
GeoffChurch/REU_Slum_Optimization's replay harness held its Monte Carlo sizes in a NamedTuple, which recorded as a list
and failed only when the record was read back. A record is complete by construction: a field added to a class is in its
record, with no second list of fields to keep in step. The hand-written records this replaced each named their fields
again, under keys of their own, and `ProbabilisticRegret` recorded its target as a repr nothing could read back. A
record is strict JSON as it stands: a non-finite number is refused at record, naming the field, since JSON has no NaN or
infinity (a reading records one as `None`, `epistemetry.design.decide.recorded`), except an array's NaN, which is
`None`; an array's infinity is refused. A class holding an array compares by value (`epistemetry._values.ByValue`), so
`revive(x.record()) == x` holds for it too.

The annotations are read at a class's first record or revive, and kept, rather than when the class is defined:
`Recordable.__init_subclass__` runs before `@dataclass` has made the fields, and under `from __future__ import
annotations` an annotation is a string that may name a class its module defines later. A class whose annotations
cannot hold a record is still refused before anything is stored.

`revive` is the inverse, `revive(x.record()) == x`, so a verdict stored with its rule's record is re-derived from the
record alone (GeoffChurch/REU_Slum_Optimization's fourth replay, its note 5). It rebuilds over every `Recordable` class:
each registers its type when its class is defined, and a second class of the same type raises there, so a type always
means one class. A record naming no registered class (its module not imported), or with a field its class lacks or
without one its class requires, raises, as does a nested record of a class other than the one its field is annotated
with. The type is the class's own: renaming a class changes its records, which are then migrated, never read under
the old name.

A record's type is NAMESPACED, `"<namespace>.<ClassName>"`, and every recordable class declares its namespace as a
class keyword: `class ValueOfInformation(Recordable, namespace="epistemetry")`. There is no default, so a class
without one is refused where it is defined, and a consumer declares its own (`namespace="reblock"`). Two classes of
one name collide only within one namespace: with one flat namespace a consumer's class could not be loaded beside
another consumer's of the same name, and a class a later epistemetry added under a consumer's name would break that
consumer's import at a pin move (GeoffChurch/REU_Slum_Optimization's `MonteCarlo`, `Screening` and the like). A
namespace is one or more names joined by dots. A recordable dataclass is declared without `slots=True`, which rebuilds
the class without its class keywords.
"""
from __future__ import annotations

import dataclasses
import math
import re
import typing
from collections.abc import Mapping
from dataclasses import dataclass
from types import UnionType
from typing import Any, ClassVar, Protocol, Union

import numpy as np

from epistemetry._shape import is_array

#: Every recordable class by its type, "<namespace>.<ClassName>": filled as each class is defined
#: (`Recordable.__init_subclass__`), read only by `revive`, which converts a record's type into its class once, at the
#: boundary.
_KINDS: dict[str, type[Recordable]] = {}

_SCALARS = (bool, int, float, str, type(None))

#: Each recordable class's fields and what each holds in a record (`_shapes`), filled at the class's first record or
#: revive.
_SHAPES: dict[type, dict[str, _Shape]] = {}


class Recordable:
    """A frozen dataclass whose fields are its record (`record`), rebuilt by `revive`."""

    #: Declared so a type checker knows a recordable is a dataclass: its fields are its record.
    __dataclass_fields__: ClassVar[dict[str, dataclasses.Field[Any]]]
    #: The class's record type, "<namespace>.<ClassName>", set where the class is defined.
    _record_type: ClassVar[str]

    def __init_subclass__(cls, *, namespace: str, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if not all(part.isidentifier() for part in namespace.split(".")):
            raise ValueError(f"{cls.__qualname__}'s namespace must be one or more names joined by dots, got "
                             f"{namespace!r}")
        kind = f"{namespace}.{cls.__name__}"
        seen = _KINDS.get(kind)
        # The same class defined again (a module reloaded) replaces itself.
        if seen is not None and (seen.__module__, seen.__qualname__) != (cls.__module__, cls.__qualname__):
            raise TypeError(f"two recordable classes are {kind!r}, {seen.__module__}.{seen.__qualname__} and "
                            f"{cls.__module__}.{cls.__qualname__}: a record names its class by namespace and name")
        cls._record_type = kind
        _KINDS[kind] = cls

    def record(self) -> dict[str, object]:
        """This object as data: its class's type under `type`, and every field as its annotation says."""
        cls = type(self)
        return {"type": cls._record_type,
                **{n: shape.recorded(getattr(self, n)) for n, shape in _shapes(cls).items()}}


class _Shape(Protocol):
    """What one field's value becomes in a record, and what a record's value becomes again: read off the field's
    annotation (`_shape`)."""

    def recorded(self, v: object) -> object: ...

    def revived(self, v: object) -> object: ...


@dataclass(frozen=True, kw_only=True)
class _Plain:
    """A number, a string, a bool or None: itself, a numpy scalar its Python number."""

    where: str

    def recorded(self, v: object) -> object:
        if isinstance(v, np.generic) and v.ndim == 0:
            v = v.item()
        if not isinstance(v, _SCALARS):
            raise TypeError(f"{self.where} holds a {type(v).__name__}, where its annotation declares a number, a "
                            f"string, a bool or None")
        if isinstance(v, float) and not math.isfinite(v):
            raise ValueError(f"{self.where} holds {v}, which JSON cannot hold: a record's numbers are finite")
        return v

    def revived(self, v: object) -> object:
        if not isinstance(v, _SCALARS):
            raise TypeError(f"{self.where} is a {type(v).__name__} in the record, where its annotation declares a "
                            f"number, a string, a bool or None")
        return v


@dataclass(frozen=True, kw_only=True)
class _Nested:
    """A recordable object: its record. `annotation` is a recordable class, which the revived object must be an
    instance of, or a protocol, which a recordable object implements and nothing here can check at run time."""

    where: str
    annotation: type

    def recorded(self, v: object) -> object:
        if not isinstance(v, Recordable):
            raise TypeError(f"{self.where} holds a {type(v).__name__}, which is not recordable, where its "
                            f"annotation declares {self.annotation.__name__}")
        return v.record()

    def revived(self, v: object) -> object:
        if not isinstance(v, Mapping):
            raise TypeError(f"{self.where} is a {type(v).__name__} in the record, where its annotation declares "
                            f"{self.annotation.__name__}, whose record is a mapping")
        obj = revive(v)
        if issubclass(self.annotation, Recordable) and not isinstance(obj, self.annotation):
            raise TypeError(f"{self.where} is a record of {type(obj).__name__}, where its annotation declares "
                            f"{self.annotation.__name__}")
        return obj


@dataclass(frozen=True, kw_only=True)
class _Collection:
    """A tuple or a frozenset (`kind`) of one shape of item: a list, a frozenset's sorted."""

    where: str
    kind: type[tuple[object, ...]] | type[frozenset[object]]
    item: _Shape

    def recorded(self, v: object) -> object:
        if not isinstance(v, self.kind):
            raise TypeError(f"{self.where} holds a {type(v).__name__}, where its annotation declares a "
                            f"{self.kind.__name__}")
        items = [self.item.recorded(x) for x in v]
        return sorted(items) if self.kind is frozenset else items                  # type: ignore[type-var]

    def revived(self, v: object) -> object:
        if not isinstance(v, list):
            raise TypeError(f"{self.where} is a {type(v).__name__} in the record, where its annotation declares a "
                            f"{self.kind.__name__}, whose record is a list")
        return self.kind(self.item.revived(x) for x in v)


@dataclass(frozen=True, kw_only=True)
class _Mapping:
    """A mapping keyed by `int` or `str` (`key`) to one shape of value: a JSON object, its keys written as `str(k)` and
    sorted. An int key is read back only from its canonical spelling, so the keys are a bijection."""

    where: str
    key: type[int] | type[str]
    value: _Shape

    def recorded(self, v: object) -> object:
        if not isinstance(v, Mapping):
            raise TypeError(f"{self.where} holds a {type(v).__name__}, where its annotation declares a mapping")
        for k in v:
            if type(k) is not self.key:
                raise TypeError(f"{self.where} has the key {k!r}, where its annotation declares {self.key.__name__} "
                                f"keys")
        return {str(k): self.value.recorded(v[k]) for k in sorted(v)}

    def revived(self, v: object) -> object:
        if not isinstance(v, Mapping):
            raise TypeError(f"{self.where} is a {type(v).__name__} in the record, where its annotation declares a "
                            f"mapping, whose record is an object")
        return {self._key(k): self.value.revived(x) for k, x in v.items()}

    def _key(self, k: object) -> int | str:
        if not isinstance(k, str):
            raise TypeError(f"{self.where} has the key {k!r} in the record, where a record's keys are strings")
        if self.key is str:
            return k
        if re.fullmatch(r"-?(0|[1-9][0-9]*)", k) is None:
            raise ValueError(f"{self.where} has the key {k!r} in the record, which is not an int's spelling")
        return int(k)


#: The dtype kinds an array in a record may have: booleans, signed and unsigned integers, floats.
_ARRAY_KINDS = "biuf"


@dataclass(frozen=True, kw_only=True)
class _Array:
    """A numpy array of booleans, integers or floats: `{"dtype": <name>, "shape": [...], "data": [...]}`, the data in C
    order, a NaN as None."""

    where: str

    def recorded(self, v: object) -> object:
        if not isinstance(v, np.ndarray):
            raise TypeError(f"{self.where} holds a {type(v).__name__}, where its annotation declares an array")
        if v.dtype.kind not in _ARRAY_KINDS:
            raise TypeError(f"{self.where} is an array of {v.dtype}; a record holds arrays of booleans, integers and "
                            f"floats")
        if v.dtype.kind == "f" and bool(np.isinf(v).any()):
            raise ValueError(f"{self.where} holds an infinite element, which JSON cannot hold")
        data = v.ravel().tolist()
        if v.dtype.kind == "f":
            data = [None if x != x else x for x in data]
        return {"dtype": v.dtype.name, "shape": list(v.shape), "data": data}

    def revived(self, v: object) -> object:
        if not isinstance(v, Mapping) or set(v) != {"dtype", "shape", "data"}:
            raise ValueError(f"{self.where} is an array, whose record is its dtype, shape and data; got {v!r:.200}")
        dtype = np.dtype(str(v["dtype"]))
        if dtype.kind not in _ARRAY_KINDS:
            raise TypeError(f"{self.where} is an array of {dtype} in the record; a record holds arrays of booleans, "
                            f"integers and floats")
        shape, data = v["shape"], v["data"]
        if not (isinstance(shape, list) and all(type(n) is int and n >= 0 for n in shape) and isinstance(data, list)
                and len(data) == math.prod(shape)):
            raise ValueError(f"{self.where}'s shape {shape!r:.200} does not hold its {len(data)} elements")
        if dtype.kind != "f" and any(x is None for x in data):
            raise ValueError(f"{self.where} holds None, which only a float array's NaN is")
        return np.array([math.nan if x is None else x for x in data], dtype=dtype).reshape(shape)


def _shape(hint: Any, *, where: str) -> _Shape:
    """What a field annotated `hint` holds in a record (the module's doc), or a TypeError naming the field."""
    refused = f"{where} is annotated {_spelled(hint)}, which a record cannot hold"
    origin, args = typing.get_origin(hint), typing.get_args(hint)
    if hint in _SCALARS or ((origin is Union or origin is UnionType) and all(a in _SCALARS for a in args)):
        return _Plain(where=where)
    if is_array(hint):
        return _Array(where=where)
    if origin is tuple:
        if len(args) != 2 or args[1] is not Ellipsis:
            raise TypeError(f"{refused}: its positions mean something, so it is a recordable dataclass, or it is "
                            f"tuple[X, ...]")
        return _Collection(where=where, kind=tuple, item=_shape(args[0], where=where))
    if origin is frozenset:
        return _Collection(where=where, kind=frozenset, item=_shape(args[0], where=where))
    if origin is Mapping:
        if args[0] is not int and args[0] is not str:
            raise TypeError(f"{refused}: a mapping's keys are int or str, which a JSON object's keys spell exactly")
        return _Mapping(where=where, key=args[0], value=_shape(args[1], where=where))
    if isinstance(hint, type):
        if issubclass(hint, tuple) and hint is not tuple:
            raise TypeError(f"{refused}: a NamedTuple records as a bare list and loses its field names; make it a "
                            f"Recordable dataclass")
        if hint in (tuple, frozenset):
            raise TypeError(f"{refused}: annotate tuple[X, ...] or frozenset[X], saying what it holds")
        if issubclass(hint, Recordable) or _is_protocol(hint):
            return _Nested(where=where, annotation=hint)
    raise TypeError(f"{refused}: a record holds recordable objects, tuple[X, ...], frozenset[X], numbers, strings, "
                    f"bools, None and arrays")


def _is_protocol(c: type) -> bool:
    """`c` is a protocol class: one listing `Protocol` among its bases, as PEP 544 requires of every protocol
    (Python 3.13's `typing.is_protocol`)."""
    bases: tuple[object, ...] = c.__bases__
    return Protocol in bases


def _spelled(hint: Any) -> str:
    """An annotation as its source spells it: a class by its name, anything else by its repr."""
    return hint.__qualname__ if isinstance(hint, type) else repr(hint)


def _shapes(cls: type) -> dict[str, _Shape]:
    """Each of `cls`'s fields by name, and what it holds in a record, read off its annotation once per class."""
    if cls not in _SHAPES:
        _SHAPES[cls] = _derived(cls)
    return _SHAPES[cls]


def _derived(cls: type) -> dict[str, _Shape]:
    if not dataclasses.is_dataclass(cls):
        raise TypeError(f"{cls.__name__} is recordable only as a dataclass: its fields are its record")
    try:
        hints = typing.get_type_hints(cls)
    except NameError as e:
        raise TypeError(f"{cls.__name__}'s annotations do not resolve in its module ({e}): a record is read back "
                        f"through them") from e
    return {f.name: _shape(hints[f.name], where=f"{cls.__name__}.{f.name}") for f in dataclasses.fields(cls)}


def revive(record: Mapping[str, object]) -> Recordable:
    """The object `record` is the record of (`Recordable.record`)."""
    fields = dict(record)
    if "type" not in fields:
        raise ValueError(f"a record names its class under 'type'; this one has {sorted(fields)}")
    name = fields.pop("type")
    if not isinstance(name, str) or "." not in name:
        raise ValueError(f"a record's type is '<namespace>.<ClassName>'; this one's is {name!r}")
    if name not in _KINDS:
        raise ValueError(f"no recordable class is {name!r} (is the module defining it imported?)")
    cls = _KINDS[name]
    shapes = _shapes(cls)
    declared = {f.name: f for f in dataclasses.fields(cls)}
    extra = sorted(set(fields) - set(declared))
    if extra:
        raise ValueError(f"{extra} is not a field of {name}, whose fields are {sorted(declared)}")
    missing = sorted(n for n, f in declared.items() if n not in fields and f.default is dataclasses.MISSING
                     and f.default_factory is dataclasses.MISSING)
    if missing:
        raise ValueError(f"a record of {name} is missing {missing}")
    return cls(**{n: shapes[n].revived(v) for n, v in fields.items()})
