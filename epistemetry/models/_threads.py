"""BLAS pinned to one thread around a fit (the latent-model spec, §7): shared by `models`' fits and `ratings`', which
`ratings` imports from here."""
from __future__ import annotations

import functools
from collections.abc import Callable
from typing import ParamSpec, TypeVar

# Loaded here, before any limit: numpy and scipy each bundle an OpenBLAS (numpy.libs' libscipy_openblas64_, scipy.libs'
# libscipy_openblas), and `threadpool_limits` reaches only the libraries already loaded. scipy's loads with
# scipy.linalg, which a fit may import first inside the limit (the worker processes fit_reml had until its exact
# gradient did, at consumer's pin of 2026-11: scipy's BLAS at 48 threads in every worker, and a 38-point finite
# difference 19-24 s at 10-40 workers against 5.4 s with every BLAS on one; the values bit-identical either way).
# Importing a module of `models` loads both today, but only through what that module happens to import;
# tests/test_blas_threads.py checks it from a process that imports nothing else.
import scipy.linalg  # noqa: F401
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
