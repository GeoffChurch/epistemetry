"""The jaxtyping shape annotations every annotated module uses, real or stubbed.

SHAPE ANNOTATIONS ARE OPTIONAL AND CHECKED WHEN PRESENT. jaxtyping's `Float[np.ndarray, "F N C"]`
names each axis and verifies the names AGREE across arguments -- so `weights: "F N"` against
`values: "F N C"` is a checked contract, not a docstring. This package does not need jaxtyping to
run: with `pip install kernelcore[shapecheck]` (plus the import hook tests/conftest.py installs)
every call is verified; without it the stubs below make the annotations inert and nothing is
imported beyond numpy.

`if TYPE_CHECKING:` WOULD NOT WORK HERE, and the failure is silent -- measured, not assumed. With
the import guarded that way, `Float` is unresolvable at runtime, beartype SKIPS the annotation,
and wrong rank / inconsistent dimensions / wrong dtype all pass without error. Annotations that
look enforced and are not are worse than none, so the import is real-or-stubbed, never deferred.
A module imports these names from here, so the stub is written once.
"""
from __future__ import annotations

import numpy as np

try:
    from jaxtyping import Float, Int, Real
except ImportError:                      # pragma: no cover - the path without the extra
    class _UncheckedShape:
        """Subscriptable no-op so `Float[np.ndarray, "F N C"]` stays a legal annotation."""

        def __class_getitem__(cls, _item: object) -> type:
            return np.ndarray

    Float = _UncheckedShape             # type: ignore[assignment, misc]
    Int = _UncheckedShape               # type: ignore[assignment, misc]
    Real = _UncheckedShape              # type: ignore[assignment, misc]

__all__ = ["Float", "Int", "Real"]
