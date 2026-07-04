"""kernelcore -- numpy-only Scorer-basis QC engine.

The Scorer basis (deviation generators: residual / spectral / coherence, plus anchor/ABS, the
opinion object, and the verdict moment-readout) extracted from the ``consumer`` repo's validated
QC modules. Populated bit-identically over Phase 1; Task 1.9 fills this ``__init__`` with the full
re-export surface. Design spec: ``docs/superpowers/specs/2026-07-04-kernelcore-refactor-design.md``
(in the ``consumer`` repo); the injection/golden certifier lives in ``consumer/kernelcore_cert/``.
"""
