#!/usr/bin/env Rscript
# R backend for the portfolio backtest. To repeat a run manually:
# Rscript scripts/r/benchmark_eval.R <stat_dir> [reference_model] [dm_horizon]
# install.packages(c("forecast", "sandwich", "lmtest", "MCS"))

suppressPackageStartupMessages({
  library(forecast)
  library(sandwich)
  library(lmtest)
  library(MCS)
})

args <- commandArgs(trailingOnly = TRUE)
stat_dir <- if (length(args) >= 1) args[1] else "data_metals/benchmark_stats"
reference <- if (length(args) >= 2 && nzchar(args[2])) args[2] else NA
dm_h <- if (length(args) >= 3) as.integer(args[3]) else 1L

alpha <- if (length(args) >= 4) as.numeric(args[4]) else 0.10
reps <- if (length(args) >= 5) as.integer(args[5]) else 1000L
block <- if (length(args) >= 6 && nzchar(args[6])) as.integer(args[6]) else NULL
set.seed(if (length(args) >= 7) as.integer(args[7]) else 0L)
from_python <- length(args) >= 8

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
  if (from_python) {
    # Use exactly the panel passed to SPA, including model order and missing data.
    if (!loss %in% args[8:length(args)]) next
    L <- as.matrix(read.csv(file.path(stat_dir, paste0("losses_", loss, ".csv")),
                            row.names = 1, check.names = FALSE))
  } else {
    L <- pivot_loss(loss, strategies)
  }
  if (ncol(L) < 2 || nrow(L) < 10) next

  ref <- if (!is.na(reference) && reference %in% colnames(L)) reference else
    colnames(L)[which.min(colMeans(L))]
  lag <- newey_west_lag(nrow(L))

  cat("\n", strrep("=", 90), "\n", sprintf("loss = %s | T = %d | reference = %s", loss, nrow(L), ref),
      "\n", strrep("=", 90), "\n", sep = "")

  rows <- list()
  for (m in setdiff(colnames(L), ref)) {
    d <- L[, m] - L[, ref]
    if (sd(d) == 0) {
      rows[[m]] <- data.frame(loss = loss, model = m, reference = ref, mean_loss_diff = mean(d),
                              hac_stat = NA_real_, hac_p = NA_real_, hln_dm_stat = NA_real_,
                              hln_dm_p = NA_real_)
      next
    }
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

  dm_out <- tab[, -1]
  names(dm_out)[4:5] <- c("dm_stat", "p_value")
  write.csv(dm_out, file.path(stat_dir, paste0("dm_", loss, ".csv")), row.names = FALSE)

  mcs <- MCS::MCSprocedure(Loss = L, alpha = alpha, B = reps, statistic = "Tmax",
                           k = block, verbose = FALSE)
  pv <- mcs@show[, "MCS p-Value"]
  result <- data.frame(model = names(pv), mcs_pvalue = pv, in_mcs = pv >= alpha,
                       mean_loss = colMeans(L)[names(pv)])
  print(result)
  write.csv(result, file.path(stat_dir, paste0("mcs_", loss, ".csv")), row.names = FALSE)

}

if (length(all_out)) {
  out <- do.call(rbind, all_out)
  write.csv(out, file.path(stat_dir, "r_dm_tests.csv"), row.names = FALSE)
  cat("\nWrote", file.path(stat_dir, "r_dm_tests.csv"), "\n")
}
