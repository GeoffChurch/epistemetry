"""Where independent work runs: a Strategy, built where a program meets its configuration and passed down to what maps
a function over independent items (a menu's actions, a posterior's chains). Where an item runs cannot change its
result, so a pool is no parameter of one: none is recorded, and each function that takes one defaults to `SERIAL`."""
from __future__ import annotations

import multiprocessing
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Protocol, TypeVar, runtime_checkable

X = TypeVar("X")
Y = TypeVar("Y")


@runtime_checkable
class Pool(Protocol):
    """`fn` over `items`, the results in their order."""

    def map(self, fn: Callable[[X], Y], items: Sequence[X]) -> list[Y]: ...


@dataclass(frozen=True, kw_only=True)
class Serial:
    """One after another, in the caller's thread."""

    def map(self, fn: Callable[[X], Y], items: Sequence[X]) -> list[Y]:
        return [fn(x) for x in items]


@dataclass(frozen=True, kw_only=True)
class Threads:
    """On `workers` threads: for array work that releases the GIL. With the BLAS held to one thread each (its own
    threads would contend with these), a menu of valuations runs about `workers` times faster: 3.5 times on 4 CPUs
    for consumer's grid executor (2026-10-30), where 4 BLAS threads alone bought nothing."""

    workers: int

    def __post_init__(self) -> None:
        if self.workers < 1:
            raise ValueError(f"a thread pool needs at least one worker, got workers={self.workers}")

    def map(self, fn: Callable[[X], Y], items: Sequence[X]) -> list[Y]:
        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            return list(ex.map(fn, items))


def _one_blas_thread() -> None:
    """A worker's start: its BLAS on one thread, as a fit's is in the caller's process (`models._threads`), so each
    item computes what it would there."""
    from threadpoolctl import threadpool_limits

    threadpool_limits(limits=1)


@dataclass(frozen=True, kw_only=True)
class Processes:
    """On `workers` processes, started for each map (spawned, so the caller's threads are not forked) and each on one
    BLAS thread: for work that holds the GIL, such as a NUTS chain's tree building over small arrays. `fn` and the
    items must pickle (a module-level function, or a `functools.partial` of one), and each process imports the
    package first, a second or two."""

    workers: int

    def __post_init__(self) -> None:
        if self.workers < 1:
            raise ValueError(f"a process pool needs at least one worker, got workers={self.workers}")

    def map(self, fn: Callable[[X], Y], items: Sequence[X]) -> list[Y]:
        # An executor, not a `multiprocessing.Pool`: a worker that dies raises BrokenProcessPool here, where a pool
        # would start another in its place.
        with ProcessPoolExecutor(max_workers=min(self.workers, max(len(items), 1)),
                                 mp_context=multiprocessing.get_context("spawn"),
                                 initializer=_one_blas_thread) as ex:
            return list(ex.map(fn, items))


SERIAL = Serial()
