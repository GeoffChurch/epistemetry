"""Every dataclass the package defines takes its fields by keyword (GeoffChurch/epistemetry#7).

A positional argument has no name a reader can see, so a swapped pair of one type (`AdoptKeepAsk(high, low)`, a
bracket the wrong way round; `ValueOfInformation(1e-6, k)`) is accepted and is a silently different result. By
keyword it is a TypeError. Configuration and data alike: a result record built positionally swaps as easily. The test
walks every class of every module, so a new dataclass cannot slip."""
from __future__ import annotations

import dataclasses

from tests._package import package_classes


def test_every_dataclass_the_package_defines_is_keyword_only() -> None:
    classes = {c for c in package_classes() if dataclasses.is_dataclass(c)}
    assert classes
    positional = sorted(f"{c.__module__}.{c.__qualname__}.{f.name}" for c in classes for f in dataclasses.fields(c)
                        if not f.kw_only)
    assert positional == []
