"""Latent Gaussian models over declared factors (docs/superpowers/specs/2026-10-15-latent-gaussian-model-design.md):
attributes, implications and factors declared once (``declarations``), a kernel per (factor, attribute)
(``kernels``), and the design they compile to over a caller's units, with its aliasing readout (``lgm``).
Imported by module (``from epistemetry.models.lgm import Design``). It sits above ``stats`` and under
``ratings``; the inference Strategies, the likelihoods and the estimands join it in later steps of the spec."""
