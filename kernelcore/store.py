"""store.py -- persistence for the Opinion object (Task 1.10 of
a consumer's docs/superpowers/specs/2026-07-04-kernelcore-refactor-design.md, in the consumer repo).
BUILD-NEW: `consumer.scorer.consensus_anomaly` builds its per-cell (S, W) fiber transiently and
discards it; `kernelcore.opinion.Opinion` (Task 1.3) is that fiber kept as a stored, mergeable
object. This module is the persistence boundary for it -- `write_opinion`/`read_opinion`
serialize/deserialize an `Opinion` (via its own `to_dict`/`from_dict`, Task 1.3) to/from a
brand-new `<out_dir>/opinions/<cell_id>.npz` path.

Scoped to the bit-identical-SAFE core: this ADDS a new storage capability without touching
the consumer. `<out_dir>/opinions/` is a path no existing the consumer code has ever read from or
written to, and `write_opinion`/`read_opinion` touch NOTHING else -- never any `emb/*.npz`,
`outputs/collection_emb/`, or ArtifactStore raw-artifact path (proven by tests/test_store.py's
patched-open/load/savez trip-wire). That is deliberate: deleting `<out_dir>/opinions/` must always
be a clean, complete revert with no side effects elsewhere.

Re-pointing the consumer's existing score-cache producers at this storage (so they derive their
scalar from a stored Opinion instead of a transient fiber) is explicitly OUT of scope here --
deferred to Task 1.12's flip. This module only builds and proves the storage mechanism.

Only numpy + stdlib (`os`) + kernelcore.opinion are imported here (tests/test_hygiene.py enforces
numpy-only repo-wide).
"""
from __future__ import annotations

import os

import numpy as np

from kernelcore.opinion import Opinion


def write_opinion(cell_id: str, opinion: Opinion, out_dir: str) -> str:
    """Serialize `opinion` (via `Opinion.to_dict`) to `<out_dir>/opinions/<cell_id>.npz`,
    creating the `opinions/` directory (and `out_dir` itself, if needed) first. Returns the
    written path. A NEW path only -- see this module's docstring for the safety constraint."""
    opinions_dir = os.path.join(out_dir, "opinions")
    os.makedirs(opinions_dir, exist_ok=True)
    path = os.path.join(opinions_dir, f"{cell_id}.npz")
    np.savez(path, **opinion.to_dict())
    return path


def read_opinion(cell_id: str, out_dir: str) -> Opinion:
    """Deserialize the `Opinion` written by `write_opinion(cell_id, ..., out_dir)` (via
    `Opinion.from_dict`). Reads ONLY `<out_dir>/opinions/<cell_id>.npz` -- the same new path
    `write_opinion` writes, nothing else."""
    path = os.path.join(out_dir, "opinions", f"{cell_id}.npz")
    with np.load(path) as npz:
        d = {key: npz[key] for key in npz.files}
    return Opinion.from_dict(d)
