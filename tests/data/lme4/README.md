# The lme4 reference fixture

The exact Gaussian path's REML against lme4's on small cases with categorical factors only (the latent-model spec, §9), recorded once offline so no test needs R at run time.
`tests/test_models_lme4_reference.py` reads it.

## What is here

- `make_cases.py` writes `cases/<name>.csv`, six synthetic designs from a seeded generator: one random factor; two crossed factors; two crossed plus their joint factor; a factor nested in another; unbalanced cells (3 of 30 empty, 1 to 4 observations in the rest); and a continuous fixed effect beside the intercept.
- `fit_lme4.R` fits each by REML with `lmer` and writes `fits/<name>.json`: `REMLcrit`, the residual sd, each grouping factor's sd, the fixed effects, every level's conditional mode, the fitted values, and the versions.
- The data are synthetic: nothing from any project.

## How it was made (2026-10-17)

```bash
conda create -p <scratch>/r-lme4 -c conda-forge --override-channels r-base r-lme4 r-jsonlite
python tests/data/lme4/make_cases.py tests/data/lme4/cases
<scratch>/r-lme4/bin/Rscript tests/data/lme4/fit_lme4.R tests/data/lme4/cases tests/data/lme4/fits
```

- R 4.5.3 (2026-03-11), lme4 2.0.6, Matrix 1.7.5, jsonlite 2.0.0, from conda-forge.
- The optimiser is bobyqa run to `rhoend = 1e-12`, so the reference optimum is not lme4's default stopping noise; every fit converged with no lme4 warning, and no spread sits near zero.

## Conventions

- lme4's `REMLcrit` is −2 times the restricted log-likelihood, −½[(n − p) log 2π + log|Σ| + log|XᵀΣ⁻¹X| + rᵀΣ⁻¹r], with no log|XᵀX| term: exactly `ExactGaussian.restricted`'s.
- lme4's sds are the spreads epistemetry declares; its `sigma` is the residual spread, fitted as a `VarianceFunction`.
- A conditional mode of `(1|a:b)` is labelled `a1:b1`, the levels of a and b joined.

## Agreement when recorded

At lme4's optimum the worst case agrees to 1.9e-15 relative in the restricted log-likelihood and 8e-14 absolute in the fixed effects, fitted values and conditional modes; `fit_reml` from its own start reaches lme4's REML within 7.2e-9 and its spreads within a relative 4.7e-5.
Four mutations of the exact path (the REML constant, the REML correction dropped, the posterior solving with the noise alone, a 0.1% error in B) are each caught.
