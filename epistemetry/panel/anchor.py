"""THE ANCHOR AXIS -- two first-class anchored outputs, kept DISTINCT.

  - `forward_accuracy(hyp, gold)` -- THE ABSOLUTE-QUALITY LOCATION (one-way distance-to-anchor):
    fwd_acc = np.sum(fwd * gold, axis=2). Rows are L2-normalized (e.g. LaBSE embeddings), so the
    elementwise-product-then-sum IS cosine similarity. It is NOT a functional of the three deviation
    generators (residual/spectral/coherence): absolute quality and relative anomaly are decoupled axes, and
    a uniformly-weak language is flagged by absolute location but not by a within-direction robust-z, which
    is blind to a uniform shift by construction -- so absolute location is a first-class generator the
    three-deviation-generator basis was missing.

  - `anchored_confirm(dg, df)` -- THE ROUND-TRIP GAUGE-REPAIR ANOMALY (cycle-against-anchor):
      confirm = two_way_spike(dg) * (dg - df > 0.2) * frame_reliability(np.median(dg, 1))[:, None]
    `dg` = a golden frame's row-discrepancy vs the gold consensus; `df` = an independent forward
    translator's row-discrepancy vs that SAME consensus. High only where the golden looks like a
    relational outlier (two_way_spike(dg)) AND is markedly worse than the independent translator
    (dg - df > 0.2) AND the golden frame is otherwise reliable (frame_reliability of its own
    median discrepancy) -- soft-weighted, no hard gate beyond the literal 0.2 threshold.
    `two_way_spike` (epistemetry.panel.residual) and `frame_reliability` (epistemetry.panel.moments) are
    imported, not re-implemented.

These are DIFFERENT functionals over different inputs (raw embeddings vs. discrepancy fields) and
must NOT be folded into one: forward_accuracy flags absolute mistranslation regardless of cause;
anchored_confirm flags one specific cause (a corrupted reference) and is silent on plain hard
translations. `tests/test_anchor.py`'s distinctness test constructs a fixture where each fires
where the other doesn't.

Only numpy + epistemetry.panel.residual + epistemetry.panel.moments are imported here.
"""
from __future__ import annotations

import numpy as np

from epistemetry.panel.moments import frame_reliability
from epistemetry.panel.residual import two_way_spike


def forward_accuracy(hyp: np.ndarray, gold: np.ndarray) -> np.ndarray:
    """Absolute cos-to-gold quality -- the expression from concept_space.py:21 (`fwd_acc =
    np.sum(fwd * gold, axis=2)`), written with `axis=-1` (identical to `axis=2` on the production
    (L,C,768) shape; reduces whichever axis holds the embedding dim, so it also works on a bare
    (C,768) frame). `hyp`/`gold` rows must be L2-normalized (as LaBSE's are) for this sum to equal
    cosine similarity -- not enforced here (pure numpy, no validation), matching the source
    script's own lack of a check."""
    return np.sum(hyp * gold, axis=-1)


def anchored_confirm(dg: np.ndarray, df: np.ndarray) -> np.ndarray:
    """Round-trip gauge-repair anomaly -- the formula from badref_translator_confirm.py:37. High
    only where the golden (`dg`) is a two-way relational outlier AND markedly worse than an
    independent forward translator (`df`) evaluated against the SAME consensus AND the golden
    frame is otherwise reliable -- i.e. the golden reference itself is confirmed anomalous, not
    the underlying concept."""
    return two_way_spike(dg) * (dg - df > 0.2) * frame_reliability(np.median(dg, 1))[:, None]
