# One fit with an R package, for benchmarks/_harness.py: read the Parquet file
# into memory and build the design (timed as "read", as the Python libraries'
# reading is), fit, and print one line,
#
#   RESULT {"t_read": ..., "t_fit": ..., "peak_memory_mb": ..., "coefs": {...}, ...}
#
# Peak memory is the process's VmHWM, as for the Python configurations. The
# coefficients are renamed to penalized-stream's (C(x)[T.v]) for the
# comparison.
#
#   Rscript penalized.R '<spec as JSON>'     (see the benchmarks' external_command)
#
# spec$fit is one of
#   glmnet        glmnet::cv.glmnet on a sparse design   spec$family, spec$nfolds
#   biglasso      biglasso::cv.biglasso, file-backed     spec$family, spec$nfolds
#   rlasso        hdm::rlasso, the plug-in penalty (post = FALSE: the lasso's coefficients)
#   rlassoEffect  hdm::rlassoEffect, post-double-selection for spec$treatment
# and spec$path, spec$outcome, spec$factors (the predictors, every one a
# categorical whose lowest level is the reference, as in C(x)), spec$check
# (the coefficients to report), spec$threads.
#
# For the multinomial and ordered models, spec$tol is the convergence
# tolerance: glmnet's thresh (the same test as penalized-stream's tol, the
# largest coefficient change squared and weighted by its curvature), with
# its early end of the path off (fdev = 0) so that it fits every penalty, as
# penalized-stream does; ordinalNet's tolerances are a different test (the
# relative change in the objective) and keep their defaults, with its early
# end of the path off (stopThresh = 0). With spec$lambda (the penalties) the
# fit is the path on all the rows at those penalties, without
# cross-validation, and the result has each penalty's deviance (for
# benchmarks/accuracy.py).

spec <- jsonlite::fromJSON(commandArgs(TRUE)[1], simplifyVector = TRUE)

hwm_mb <- function() {
  line <- grep("^VmHWM:", readLines("/proc/self/status"), value = TRUE)
  as.numeric(strsplit(trimws(sub("VmHWM:", "", line)), " +")[[1]][1]) / 1024
}
now <- function() proc.time()[["elapsed"]]

suppressPackageStartupMessages({library(arrow); library(Matrix)})
baseline <- hwm_mb()
t0 <- now()
cols <- unique(c(spec$outcome, spec$treatment, spec$factors))
df <- as.data.frame(read_parquet(spec$path, col_select = all_of(cols)))
df <- df[complete.cases(df), , drop = FALSE]
y <- as.numeric(df[[spec$outcome]])
n <- nrow(df)

# the one-hot design of the factors, without the lowest level of each (the
# reference), named C(x)[T.v]: sparse (columns i, j) or written into `put`
one_hot <- function(put = NULL) {
  ii <- list(); jj <- list(); names <- character(0); p <- 0
  for (f in spec$factors) {
    v <- df[[f]]
    lv <- sort(unique(v))[-1]
    if (!length(lv)) next
    j <- match(v, lv)
    keep <- which(!is.na(j))
    if (is.null(put)) {
      ii[[f]] <- keep; jj[[f]] <- p + j[keep]
    } else {
      for (k in seq_along(lv)) put(p + k, as.numeric(v == lv[k]))
    }
    names <- c(names, sprintf("C(%s)[T.%s]", f, lv))
    p <- p + length(lv)
  }
  list(i = unlist(ii, use.names = FALSE), j = unlist(jj, use.names = FALSE), names = names,
       p = p)
}
sparse_design <- function() {
  d <- one_hot()
  X <- sparseMatrix(i = d$i, j = d$j, x = 1, dims = c(n, d$p))
  colnames(X) <- d$names
  X
}
dense_design <- function() as.matrix(sparse_design())

check_coefs <- function(b) {
  b <- b[names(b) %in% spec$check]
  out <- as.list(unname(b)); names(out) <- names(b); out
}

extra <- list()
iterations <- NA
disk_mb <- 0
tol <- if (is.null(spec$tol)) 1e-7 else spec$tol
lam <- spec$lambda
if (spec$fit == "glmnet" && spec$family == "multinomial") {
  # the multinomial lasso, ungrouped or (spec$grouped) grouped
  suppressPackageStartupMessages(library(glmnet))
  X <- sparse_design()
  yf <- factor(y)
  t_read <- now() - t0
  t0 <- now()
  glmnet.control(fdev = 0)
  args <- list(X, yf, family = "multinomial", standardize = TRUE, thresh = tol, maxit = 1e7,
               type.multinomial = if (isTRUE(spec$grouped)) "grouped" else "ungrouped")
  if (!is.null(lam)) {
    fit <- do.call(glmnet, c(args, list(lambda = lam)))
    t_fit <- now() - t0
    extra$deviance <- as.numeric(deviance(fit))
  } else {
    fit <- do.call(cv.glmnet, c(args, list(nfolds = spec$nfolds, nlambda = 100,
                                           lambda.min.ratio = 1e-4)))
    t_fit <- now() - t0
    b <- coef(fit, s = "lambda.min")
    extra$lambda_min <- fit$lambda.min
    extra$selected <- sum(sapply(b, function(m) sum(as.matrix(m)[-1, 1] != 0)))
    extra$cv_error <- min(fit$cvm)
  }
  coefs <- list()
  k <- ncol(X)
} else if (spec$fit == "glmnet") {
  suppressPackageStartupMessages(library(glmnet))
  X <- sparse_design()
  t_read <- now() - t0
  t0 <- now()
  fit <- cv.glmnet(X, y, family = spec$family, nfolds = spec$nfolds, nlambda = 100,
                   lambda.min.ratio = 1e-4, standardize = TRUE)
  t_fit <- now() - t0
  b <- as.matrix(coef(fit, s = "lambda.min"))[, 1]
  extra$lambda_min <- fit$lambda.min
  extra$selected <- sum(b[-1] != 0)
  extra$cv_error <- min(fit$cvm)
  coefs <- check_coefs(b)
  k <- ncol(X)
} else if (spec$fit == "ordinalnet") {
  # the parallel cumulative logit, 5-fold cross-validation over 100 penalties:
  suppressPackageStartupMessages(library(ordinalNet))
  X <- dense_design()
  yf <- factor(y, ordered = TRUE)
  t_read <- now() - t0
  t0 <- now()
  if (!is.null(lam)) {
    fit <- ordinalNet(X, yf, lambdaVals = lam, family = "cumulative", link = "logit",
                      parallelTerms = TRUE, nonparallelTerms = FALSE, standardize = TRUE,
                      stopThresh = 0, printIter = FALSE, warn = FALSE)
    t_fit <- now() - t0
    extra$deviance <- -2 * as.numeric(fit$loglik)
  } else {
    # ordinalNetTune: the fit on all the rows and on each fold's training rows, the
    # same penalties (cv.glmnet's work; ordinalNetCV nests a second cross-validation)
    fit <- ordinalNetTune(X, yf, nFolds = spec$nfolds, nLambda = 100, lambdaMinRatio = 1e-4,
                          family = "cumulative", link = "logit", parallelTerms = TRUE,
                          nonparallelTerms = FALSE, standardize = TRUE, stopThresh = 0,
                          printProgress = FALSE, warn = FALSE)
    t_fit <- now() - t0
    held <- rowSums(fit$loglik)                 # each penalty's held-out log-likelihood
    best <- which.max(held)
    b <- coef(fit$fit, whichLambda = best)
    extra$lambda_min <- fit$lambdaVals[best]
    extra$selected <- sum(b[-(seq_len(length(levels(yf)) - 1))] != 0)
    extra$cv_error <- -2 * held[best] / n
  }
  coefs <- list()
  k <- ncol(X)
} else if (spec$fit == "biglasso") {
  suppressPackageStartupMessages({library(bigmemory); library(biglasso)})
  d0 <- one_hot()          # the names and the number of columns
  dir <- file.path(spec$workdir, "biglasso")
  dir.create(dir, recursive = TRUE, showWarnings = FALSE)
  X <- filebacked.big.matrix(n, d0$p, type = "double", init = 0, backingfile = "X.bin",
                             descriptorfile = "X.desc", backingpath = dir)
  one_hot(put = function(j, v) X[, j] <- v)
  t_read <- now() - t0
  t0 <- now()
  fit <- cv.biglasso(X, y, family = spec$family, nfolds = spec$nfolds, nlambda = 100,
                     lambda.min = 1e-4, ncores = spec$threads, screen = "Adaptive")
  t_fit <- now() - t0
  disk_mb <- file.size(file.path(dir, "X.bin")) / 1e6
  b <- coef(fit)[, 1]
  names(b) <- c("(Intercept)", d0$names)
  extra$lambda_min <- fit$lambda.min
  extra$selected <- sum(b[-1] != 0)
  extra$cv_error <- min(fit$cve)
  coefs <- check_coefs(b)
  k <- d0$p
} else if (spec$fit == "rlasso") {
  suppressPackageStartupMessages(library(hdm))
  X <- dense_design()
  t_read <- now() - t0
  t0 <- now()
  fit <- rlasso(X, y, post = FALSE)
  t_fit <- now() - t0
  b <- fit$coefficients
  extra$selected <- sum(fit$index)
  coefs <- check_coefs(b)
  k <- ncol(X)
} else if (spec$fit == "rlassoEffect") {
  suppressPackageStartupMessages(library(hdm))
  X <- dense_design()
  d <- as.numeric(df[[spec$treatment]])
  t_read <- now() - t0
  t0 <- now()
  fit <- rlassoEffect(X, y, d, method = "double selection")
  t_fit <- now() - t0
  extra$selected <- sum(fit$selection.index)
  extra$female_se <- unname(fit$se)
  coefs <- list(unname(fit$alpha)); names(coefs) <- spec$treatment
  k <- ncol(X)
} else {
  stop("unknown fit ", spec$fit)
}

res <- c(list(t_read = t_read, t_fit = t_fit, n_obs = n, iterations = iterations,
              converged = TRUE, k = k, coefs = coefs,
              peak_memory_mb = hwm_mb(), baseline_memory_mb = baseline, peak_disk_mb = disk_mb),
         extra)
cat("RESULT ", jsonlite::toJSON(res, auto_unbox = TRUE, digits = NA, null = "null"), "\n",
    sep = "")
