"""Every BLAS a fit uses runs on one thread (`models._threads`), in the fitting process and in `fit_reml`'s workers.

numpy and scipy each bundle an OpenBLAS, and `threadpool_limits` reaches only the libraries already loaded. Each
check runs in a fresh process with OPENBLAS_NUM_THREADS=4, so that a library first loaded inside the limit would
report 4: in this process scipy.linalg is long loaded, and CI sets the variable to 1, either of which would pass
the check whatever the limit did."""
from __future__ import annotations

import multiprocessing
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest

from epistemetry.models import lgm
from tests.test_models_exact import _simulated

WIDE = {**os.environ, "OPENBLAS_NUM_THREADS": "4"}

_FIT = """
from threadpoolctl import threadpool_info

from epistemetry.models._threads import one_blas_thread


@one_blas_thread
def fit():
    import scipy.linalg, scipy.optimize  # first loaded inside the limit, as fit_reml's own lazy imports are
    return sorted((i["filepath"], i["num_threads"]) for i in threadpool_info() if i["user_api"] == "blas")


print(repr(fit()))
"""


_FIT_REML = """
from threadpoolctl import threadpool_info

from epistemetry.models.lgm import fit_reml
from tests.test_models_exact import _simulated

seen = []


class Told:
    def step(self, *, iteration, objective, elapsed):
        seen.append(sorted((i["filepath"], i["num_threads"]) for i in threadpool_info() if i["user_api"] == "blas"))


model, _ = _simulated()
fit_reml(model, start={"arm_sd": 0.1, "venue_sd": 0.1, "interaction_sd": 0.1, "size_length": 1.0},
         lower={"arm_sd": 1e-3, "venue_sd": 1e-3, "interaction_sd": 1e-4, "size_length": 0.3},
         upper={"arm_sd": 2.0, "venue_sd": 2.0, "interaction_sd": 2.0, "size_length": 10.0},
         log_scale=frozenset({"arm_sd", "venue_sd", "interaction_sd", "size_length"}), max_iterations=3,
         progress=Told())
print(repr(seen))
"""


def _blas_threads() -> list[tuple[str, int]]:
    from threadpoolctl import threadpool_info
    return sorted((i["filepath"], i["num_threads"]) for i in threadpool_info() if i["user_api"] == "blas")


def _probe(x: np.ndarray) -> list[tuple[str, int]]:
    """In a worker: one objective value, then the worker's BLAS libraries and their thread counts."""
    lgm._installed()(x)
    return _blas_threads()


def test_a_blas_first_loaded_inside_the_limit_is_on_one_thread() -> None:
    out = subprocess.run([sys.executable, "-c", _FIT], env=WIDE, capture_output=True, text=True, check=True).stdout
    libraries = eval(out)
    assert libraries and all(threads == 1 for _, threads in libraries), libraries


def test_fit_reml_s_workers_run_every_blas_on_one_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    model, truth = _simulated()
    names = model.hyperparameters
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "4")
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"), initializer=lgm._install,
                             initargs=(model, names, frozenset(names))) as pool:
        libraries = pool.submit(_probe, np.log([truth[h] for h in names])).result()
    assert libraries and all(threads == 1 for _, threads in libraries), libraries


def test_fit_reml_runs_every_blas_on_one_thread_in_the_fitting_process() -> None:
    """Read at each iteration, from inside the fit (its progress is told in the fitting process)."""
    out = subprocess.run([sys.executable, "-c", _FIT_REML], env=WIDE, capture_output=True, text=True, check=True,
                         cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).stdout
    steps = eval(out)
    assert steps and all(libraries and all(threads == 1 for _, threads in libraries) for libraries in steps), steps
