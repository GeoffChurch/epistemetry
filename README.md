# kernelcore

Numpy-only core of the QC engine — the Scorer-basis restructuring of the `consumer` repo's
validated QC modules (deviation generators: residual / spectral / coherence, plus anchor/ABS, the
opinion object, and the verdict moment-readout). Its own repo so `consumer` and `consumer` can both
consume it as the capstone's measurement layer.

## Install

    pip install -e .

Plain editable install — no `--config-settings` flag. (The package dir `kernelcore/` sits directly
under the repo root with an `__init__.py`, so no project-root/import-name namespace collision arises.)

## Scope

- **Core** (this package): numpy only. `tests/test_hygiene.py` enforces that nothing under
  `kernelcore/` imports torch, transformers, sentence-transformers, fasttext, or the the consumer run
  machinery / embedders / translators / index.
- **panel** (`pip install -e .[panel]`, Task 1.11): the run-artifact / FLORES loaders (frame/frames/
  report) that pull heavy deps — deliberately kept out of the core.

## Certifier

The injection-AUC + golden + ABS/chrF certifier that gates every Phase-1 relocation lives in
`consumer/kernelcore_cert/` (it needs the consumer repo's recorded embedder data). Each module
relocation is proven bit-identical against that frozen certifier + golden.

## Design

`docs/superpowers/specs/2026-07-04-kernelcore-refactor-design.md` and the Phase-0/1 plan
`docs/superpowers/plans/2026-07-04-kernelcore-phases-0-1.md` (both in the `consumer` repo).
