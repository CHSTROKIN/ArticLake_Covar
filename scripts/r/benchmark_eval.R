#!/usr/bin/env Rscript
# Independent R cross-check of the backtest statistical evaluation.
#
# Reads per_sample_records.csv written by scripts/backtest_portfolio.py
# (artic_lake.evaluation.run_statistical_evaluation) and re-runs:
#   * Diebold-Mariano tests  - forecast::dm.test (Harvey-Leybourne-Newbold)
#                              and lm + sandwich::NeweyWest (same estimator as
#                              the Python side, so the statistics should match)
#   * Model Confidence Set   - MCS::MCSprocedure (Bernardi & Catania), if installed
#
# Usage:
#   Rscript scripts/r/benchmark_eval.R <stat_dir> [reference_model] [dm_horizon]
#
# Packages: forecast, sandwich, lmtest (required); MCS (optional).
#   install.packages(c("forecast", "sandwich", "lmtest", "MCS"))

suppressPackageStartupMessages({
  library(forecast)
  library(sandwich)
  library(lmtest)
})

args <- commandArgs(trailingOnly = TRUE)
stat_dir <- if (length(args) >= 1) args[1] else "data_metals/benchmark_stats"
reference <- if (length(args) >= 2 && nzchar(args[2])) args[2] else NA
dm_h <- if (length(args) >= 3) as.integer(args[3]) else 1L

rec <- read.csv(file.path(stat_dir, "per_sample_records.csv"), check.names = FALSE)
models <- setdiff(unique(rec$strategy), c("ground_truth", "equal_weight"))

cov_losses <- c("cov_qlike", "cov_frob_err", "cov_rmse_err", "cov_mae_err",
                "frob_err", "rmse_err", "mae_err")
port_losses <- c("port_var", "port_sq_ret")

newey_west_lag <- function(t) floor(4 * (t / 100)^(2 / 9))

pivot_loss <- function(loss, strategies) {
  sub <- rec[rec$strategy %in% strategies, c("sample_idx", "strategy", loss)]
  wide <- reshape(sub, idvar = "sample_idx", timevar = "strategy", direction = "wide")
  names(wide) <- sub(paste0("^", loss, "\\."), "", names(wide))
  wide <- wide[order(wide$sample_idx), ]
  m <- as.matrix(wide[, intersect(strategies, names(wide)), drop = FALSE])
  m[is.infinite(m)] <- NA
  m[complete.cases(m), , drop = FALSE]
}

all_out <- list()
for (loss in c(cov_losses, port_losses)) {
  if (!loss %in% names(rec)) next
  strategies <- if (loss %in% port_losses) c(models, "equal_weight") else models
  L <- pivot_loss(loss, strategies)
  if (ncol(L) < 2 || nrow(L) < 10) next

  ref <- if (!is.na(reference) && reference %in% colnames(L)) reference else
    colnames(L)[which.min(colMeans(L))]
  lag <- newey_west_lag(nrow(L))

  cat("\n", strrep("=", 90), "\n", sprintf("loss = %s | T = %d | reference = %s", loss, nrow(L), ref),
      "\n", strrep("=", 90), "\n", sep = "")

  rows <- list()
  for (m in setdiff(colnames(L), ref)) {
    d <- L[, m] - L[, ref]
    if (isTRUE(all.equal(var(d), 0))) next
    # (1) HAC regression - identical estimator to statsmodels OLS(cov_type="HAC")
    fit <- lm(d ~ 1)
    ct <- coeftest(fit, vcov. = NeweyWest(fit, lag = lag, prewhite = FALSE, adjust = FALSE))
    # (2) forecast::dm.test with HLN small-sample correction. Losses are
    #     non-negative, so power = 1 on the raw losses gives d = L_m - L_ref.
    dm <- tryCatch(dm.test(L[, m], L[, ref], h = dm_h, power = 1, alternative = "two.sided"),
                   error = function(e) NULL)
    rows[[m]] <- data.frame(
      loss = loss, model = m, reference = ref, mean_loss_diff = mean(d),
      hac_stat = ct[1, "t value"], hac_p = 2 * pnorm(-abs(ct[1, "t value"])),
      hln_dm_stat = if (is.null(dm)) NA else unname(dm$statistic),
      hln_dm_p = if (is.null(dm)) NA else dm$p.value
    )
  }
  if (length(rows)) {
    tab <- do.call(rbind, rows)
    print(tab[order(tab$hac_stat), -1], row.names = FALSE, digits = 4)
    all_out[[loss]] <- tab
  }

  if (requireNamespace("MCS", quietly = TRUE)) {
    cat("\n-- MCS::MCSprocedure (alpha = 0.10, B = 5000, statistic = Tmax)\n")
    mcs <- MCS::MCSprocedure(Loss = L, alpha = 0.10, B = 5000, statistic = "Tmax",
                             verbose = FALSE)
    print(mcs@show)
  } else {
    cat("\n-- MCS package not installed; skipping R MCS (install.packages('MCS')).\n")
  }
}

if (length(all_out)) {
  out <- do.call(rbind, all_out)
  write.csv(out, file.path(stat_dir, "r_dm_tests.csv"), row.names = FALSE)
  cat("\nWrote", file.path(stat_dir, "r_dm_tests.csv"), "\n")
}
