"""Records: a configuration object (a stopping or escalation rule, a target, a drop rule, a scoring, a spread prior)
as data, and the object rebuilt from that data.

A record is the object's dataclass fields by name, with `type` naming its class:
`{"type": "ValueOfInformation", "price": 3e-05, "margin": {"type": "StandardErrors", "k": 1.0}}`. A field holding a
recordable object is that object's record, a tuple or a frozenset is a list, and a number, a string, a bool or None
is itself (a numpy scalar its Python number); anything else (an array, a generator) is data rather than
configuration and raises, naming the field. So a record is complete by construction: a field added to a class is in
its record, with no second list of fields to keep in step. The hand-written records this replaced each named their
fields again, under keys of their own, and `ProbabilisticRegret` recorded its target as a repr nothing could read
back. A record is JSON as it stands.

`revive` is the inverse, `revive(x.record()) == x`, so a verdict stored with its rule's record is re-derived from the
record alone (GeoffChurch/reblock's fourth replay, its note 5). It rebuilds over every `Recordable` class: each
registers its name when its class is defined, and a second class of the same name raises there, so a name always
means one class. A list comes back as the tuple or frozenset its field is annotated as. A record naming no
registered class (its module not imported), or with a field its class lacks or without one its class requires,
raises. The name is the class's own: renaming a class changes its records, which are then migrated, never read under
the old name.
"""
from __future__ import annotations

import dataclasses
import typing
from collections.abc import Mapping
from typing import Any, ClassVar

import numpy as np

#: Every recordable class by name: filled as each class is defined (`Recordable.__init_subclass__`), read only by
#: `revive`, which converts a record's name into its class once, at the boundary.
_KINDS: dict[str, type[Recordable]] = {}

_SCALARS = (bool, int, float, str, type(None))


class Recordable:
    """A frozen dataclass whose fields are its record (`record`), rebuilt by `revive`."""

    #: Declared so a type checker knows a recordable is a dataclass: its fields are its record.
    __dataclass_fields__: ClassVar[dict[str, dataclasses.Field[Any]]]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        name = cls.__name__
        seen = _KINDS.get(name)
        # The same class defined again (a module reloaded, a dataclass rebuilt with slots) replaces itself.
        if seen is not None and (seen.__module__, seen.__qualname__) != (cls.__module__, cls.__qualname__):
            raise TypeError(f"two recordable classes are named {name!r}, {seen.__module__}.{seen.__qualname__} and "
                            f"{cls.__module__}.{cls.__qualname__}: a record names its class by name alone")
        _KINDS[name] = cls

    def record(self) -> dict[str, object]:
        """This object as data: its class's name under `type`, and every field."""
        if not dataclasses.is_dataclass(self):
            raise TypeError(f"{type(self).__name__} is recordable only as a dataclass: its fields are its record")
        name = type(self).__name__
        return {"type": name, **{f.name: _recorded(getattr(self, f.name), where=f"{name}.{f.name}")
                                 for f in dataclasses.fields(self)}}


def _recorded(v: object, *, where: str) -> object:
    if isinstance(v, Recordable):
        return v.record()
    if isinstance(v, np.generic) and v.ndim == 0:
        v = v.item()
    if isinstance(v, _SCALARS):
        return v
    if isinstance(v, tuple):
        return [_recorded(x, where=where) for x in v]
    if isinstance(v, frozenset):
        return sorted(_recorded(x, where=where) for x in v)                          # type: ignore[type-var]
    raise TypeError(f"{where} holds a {type(v).__name__}, which a record cannot hold: a record holds recordable "
                    f"objects, tuples, frozensets, numbers, strings, bools and None")


def revive(record: Mapping[str, object]) -> Recordable:
    """The object `record` is the record of (`Recordable.record`)."""
    fields = dict(record)
    if "type" not in fields:
        raise ValueError(f"a record names its class under 'type'; this one has {sorted(fields)}")
    name = fields.pop("type")
    if not isinstance(name, str) or name not in _KINDS:
        raise ValueError(f"no recordable class is named {name!r} (is the module defining it imported?)")
    cls = _KINDS[name]
    declared = {f.name: f for f in dataclasses.fields(cls)}
    extra = sorted(set(fields) - set(declared))
    if extra:
        raise ValueError(f"{extra} is not a field of {name}, whose fields are {sorted(declared)}")
    missing = sorted(n for n, f in declared.items() if n not in fields and f.default is dataclasses.MISSING
                     and f.default_factory is dataclasses.MISSING)
    if missing:
        raise ValueError(f"a record of {name} is missing {missing}")
    hints = typing.get_type_hints(cls)
    return cls(**{n: _revived(v, hints[n], where=f"{name}.{n}") for n, v in fields.items()})


def _revived(v: object, hint: Any, *, where: str) -> object:
    if isinstance(v, Mapping):
        return revive(v)
    if isinstance(v, list):
        origin, args = typing.get_origin(hint), typing.get_args(hint)
        items = [_revived(x, args[0] if args else Any, where=where) for x in v]
        if origin is tuple:
            return tuple(items)
        if origin is frozenset:
            return frozenset(items)
        raise TypeError(f"{where} is annotated {hint}, which a list cannot become")
    return v
