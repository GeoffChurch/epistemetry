"""BLAS pinned to one thread around a fit (the latent-model spec, §7): shared by `models`' fits and `ratings`', which
`ratings` imports from here."""
from __future__ import annotations

import functools
from collections.abc import Callable
from typing import ParamSpec, TypeVar

from threadpoolctl import threadpool_limits

_P = ParamSpec("_P")
_R = TypeVar("_R")


def one_blas_thread(f: Callable[_P, _R]) -> Callable[_P, _R]:
    """Run `f` with BLAS limited to one thread. A fit's matrices are hundreds of rows, so more threads buy nothing on a
    quiet machine (78 s against 83 s on consumer's store of 2026-09-25) and cost 3x on a loaded one; and the thread
    count changed a result's last digits (97 against 108 outer evaluations), which a consumer that addresses results
    by their content cannot allow."""
    @functools.wraps(f)
    def on_one_thread(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        with threadpool_limits(limits=1):
            return f(*args, **kwargs)
    return on_one_thread
