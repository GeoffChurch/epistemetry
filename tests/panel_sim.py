"""A simulator for embedder panels with known instrument quality (docs/specs/2026-11-10-panel-evaluation.md).

A panel is F embedders' views of the same reference vectors: L languages × C concepts × d dims.

- Concepts share a rank-`rank` geometry, scaled to unit variance per dimension, so each language's kernel rows have
  structure and noise is on the concepts' scale; each language's references lie near the concepts, with their own
  noise (`Geometry.language_noise`).
- Each embedder sees every reference with its own noise, `noise[e]`: its true quality, set by a `Regime`.
- The truth an evaluation scores against is the references themselves: `true_reliability[e, l]` is how faithfully
  embedder e's kernel for language l reproduces the references' kernel (the median over concepts of the Pearson
  correlation of a kernel row with the references' row), the quantity a reliability weight estimates.

A corruption replaces a cell's vector in some embedders with one moved toward the same embedder's vector of another
concept, by a size in (0, 1]: size 1 swaps it outright (a bad reference), a smaller size moves it part of the way.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


@dataclass(frozen=True, kw_only=True)
class Geometry:
    """The references' shape: `languages` × `concepts` vectors in `dim` dimensions, the concepts sharing a
    rank-`rank` geometry, each language's references off it by `language_noise`."""

    languages: int
    concepts: int
    dim: int
    rank: int
    language_noise: float


class Regime(Protocol):
    """Each embedder's noise, for a panel of `embedders`: the quality mix a panel is drawn with."""

    def noise(self, embedders: int) -> np.ndarray: ...


@dataclass(frozen=True, kw_only=True)
class Homogeneous:
    """Every embedder at the same noise."""

    level: float

    def noise(self, embedders: int) -> np.ndarray:
        return np.full(embedders, self.level)


@dataclass(frozen=True, kw_only=True)
class Spread:
    """Noise evenly from `low` (embedder 0, the best) to `high`."""

    low: float
    high: float

    def noise(self, embedders: int) -> np.ndarray:
        return np.linspace(self.low, self.high, embedders)


@dataclass(frozen=True, kw_only=True)
class OneExcellent:
    """Embedder 0 at `best`, every other at `rest`."""

    best: float
    rest: float

    def noise(self, embedders: int) -> np.ndarray:
        return np.r_[self.best, np.full(embedders - 1, self.rest)]


@dataclass(frozen=True, kw_only=True)
class Blind:
    """The last `count` embedders at `blind` noise, so large their kernels carry nothing; the others evenly from
    `low` to `high`."""

    count: int
    low: float
    high: float
    blind: float

    def noise(self, embedders: int) -> np.ndarray:
        if not 0 < self.count < embedders:
            raise ValueError(f"{self.count} blind embedders need a panel of more than {self.count}, not {embedders}")
        return np.r_[np.linspace(self.low, self.high, embedders - self.count), np.full(self.count, self.blind)]


def _kernel_rows_fidelity(embedding: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """(L,) the median over concepts of each language's kernel-row Pearson correlation with the truth's, the
    diagonal left out."""
    C = embedding.shape[-2]
    off = ~np.eye(C, dtype=bool)                              # a row's self-similarity is 1 in every kernel
    K = (embedding @ np.swapaxes(embedding, -1, -2))[..., off].reshape(*embedding.shape[:-2], C, C - 1)
    T = (truth @ np.swapaxes(truth, -1, -2))[..., off].reshape(*truth.shape[:-2], C, C - 1)
    Kc = K - K.mean(-1, keepdims=True)
    Tc = T - T.mean(-1, keepdims=True)
    r = (Kc * Tc).sum(-1) / np.sqrt((Kc ** 2).sum(-1) * (Tc ** 2).sum(-1))
    return np.median(r, axis=-1)


@dataclass(frozen=True, kw_only=True, eq=False)
class Panel:
    """A drawn panel: the references, each embedder's view of them, each embedder's noise and its true reliability
    per language."""

    references: np.ndarray            # (L, C, d), unit rows
    embeddings: tuple[np.ndarray, ...]  # F of (L, C, d), unit rows
    noise: np.ndarray                 # (F,)
    true_reliability: np.ndarray      # (F, L)


def draw(rng: np.random.Generator, *, geometry: Geometry, noise: np.ndarray) -> Panel:
    """A panel of len(noise) embedders. The draws are in a fixed order (concepts, references, then each embedder's
    noise in turn), so a panel is reproducible from its seed."""
    g = geometry
    concepts = rng.normal(size=(g.concepts, g.rank)) @ rng.normal(size=(g.rank, g.dim)) / np.sqrt(g.rank)
    raw = concepts[None] + g.language_noise * rng.normal(size=(g.languages, g.concepts, g.dim))
    embeddings = tuple(_unit(raw + s * rng.normal(size=raw.shape)) for s in noise)
    references = _unit(raw)
    return Panel(references=references, embeddings=embeddings, noise=np.asarray(noise, dtype=float),
                 true_reliability=np.stack([_kernel_rows_fidelity(e, references) for e in embeddings]))


@dataclass(frozen=True, kw_only=True, eq=False)
class Corrupted:
    """A panel's embeddings after a corruption, with where it was made and how large."""

    embeddings: tuple[np.ndarray, ...]
    frames: tuple[int, ...]            # the embedders corrupted
    mask: np.ndarray                   # (L, C) bool, the corrupted cells
    size: np.ndarray                   # (L, C), 0 where not corrupted


def corrupt(rng: np.random.Generator, panel: Panel, *, frames: Sequence[int], cells: int,
            sizes: tuple[float, float]) -> Corrupted:
    """Corrupt `cells` distinct cells in each of `frames`: the same cells, each moved toward the same other concept
    by the same size in every corrupted frame. A size is drawn uniformly from `sizes`; `(1.0, 1.0)` swaps outright
    and draws nothing, so a battery of swaps uses the generator exactly as the battery always has."""
    L, C, _ = panel.embeddings[0].shape
    chosen = rng.choice(L * C, cells, replace=False)
    mask = np.zeros((L, C), bool)
    size = np.zeros((L, C))
    out = [e.copy() for e in panel.embeddings]
    swap = sizes == (1.0, 1.0)
    for cell in chosen:
        lang, c = divmod(int(cell), C)
        other = (c + 1 + int(rng.integers(C - 1))) % C
        a = 1.0 if swap else float(rng.uniform(*sizes))
        mask[lang, c] = True
        size[lang, c] = a
        for f in frames:
            out[f][lang, c] = (out[f][lang, other] if swap
                               else _unit((1.0 - a) * out[f][lang, c] + a * out[f][lang, other]))
    return Corrupted(embeddings=tuple(out), frames=tuple(frames), mask=mask, size=size)
