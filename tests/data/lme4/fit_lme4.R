# The lme4 reference fits for the lme4 fixture (README.md beside this file says how it was made):
#
#     Rscript tests/data/lme4/fit_lme4.R tests/data/lme4/cases tests/data/lme4/fits
#
# Each case (cases/<name>.csv, from make_cases.py) is fitted by REML with lmer at its formula, with bobyqa run to a
# tight tolerance so the reference optimum is not the optimizer's stopping noise, and written as fits/<name>.json:
# REMLcrit (lme4's REML criterion, -2 times the restricted log-likelihood with the (n - p) log(2 pi) constant and no
# log|X^T X| term), the residual sd, each grouping factor's sd, the fixed effects, every level's conditional mode,
# the fitted values, and the versions and optimizer that produced them.
suppressPackageStartupMessages({
  library(lme4)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
cases_dir <- args[[1]]
out_dir <- args[[2]]
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

formulas <- list(
  one_factor = y ~ 1 + (1 | a),
  crossed = y ~ 1 + (1 | a) + (1 | b),
  crossed_interaction = y ~ 1 + (1 | a) + (1 | b) + (1 | a:b),
  nested = y ~ 1 + (1 | a) + (1 | a:b),
  unbalanced = y ~ 1 + (1 | a) + (1 | b),
  fixed_effect = y ~ 1 + x + (1 | a) + (1 | b)
)

control <- lmerControl(optimizer = "bobyqa", optCtrl = list(rhobeg = 0.2, rhoend = 1e-12, maxfun = 1e6),
                       calc.derivs = TRUE)

for (name in names(formulas)) {
  data <- read.csv(file.path(cases_dir, paste0(name, ".csv")), colClasses = c("factor", "factor", "numeric",
                                                                               "numeric"))
  fit <- lmer(formulas[[name]], data = data, REML = TRUE, control = control)
  vc <- VarCorr(fit)
  sds <- lapply(names(vc), function(g) unname(attr(vc[[g]], "stddev")))
  names(sds) <- names(vc)
  re <- ranef(fit)
  modes <- lapply(names(re), function(g) {
    v <- re[[g]][["(Intercept)"]]
    names(v) <- rownames(re[[g]])
    as.list(v)
  })
  names(modes) <- names(re)
  record <- list(
    case = name,
    formula = paste(deparse(formulas[[name]]), collapse = " "),
    n = nrow(data),
    reml_crit = REMLcrit(fit),
    sigma = sigma(fit),
    sd = sds,
    fixef = as.list(fixef(fit)),
    ranef = modes,
    fitted = unname(fitted(fit)),
    theta = unname(getME(fit, "theta")),
    convergence = fit@optinfo$conv$lme4$messages,
    optimizer = "bobyqa (rhobeg 0.2, rhoend 1e-12)",
    r_version = R.version.string,
    lme4_version = as.character(packageVersion("lme4")),
    matrix_version = as.character(packageVersion("Matrix"))
  )
  writeLines(toJSON(record, auto_unbox = TRUE, digits = NA, pretty = TRUE, null = "null"),
             file.path(out_dir, paste0(name, ".json")))
  cat(sprintf("%-20s REMLcrit %.10f  sigma %.6f\n", name, REMLcrit(fit), sigma(fit)))
}
