# One benchmark run in R: cv.glmnet or cv.biglasso, 5 folds, 100 penalties
# down to 1e-4 of the largest. Rscript bench_one.R TOOL DATA_DIR
# Prints one JSON line; "load" reads the Parquet (r-polars) into a matrix.
suppressMessages({library(polars)})
args <- commandArgs(trailingOnly = TRUE)
tool <- args[1]; data_dir <- args[2]
k <- as.integer(sub(".*_k", "", basename(data_dir)))
files <- sort(Sys.glob(file.path(data_dir, "*.parquet")))
t0 <- Sys.time()
df <- pl$read_parquet(files)
X <- as.matrix(as.data.frame(df$select(paste0("x", 0:(k - 1)))))
y <- as.data.frame(df$select("y"))$y
rm(df); invisible(gc())
load_s <- as.numeric(Sys.time() - t0, units = "secs")
set.seed(1)
if (tool == "glmnet") {
  suppressMessages(library(glmnet))
  t0 <- Sys.time()
  cv <- cv.glmnet(X, y, nfolds = 5, nlambda = 100, lambda.min.ratio = 1e-4)
  fit_s <- as.numeric(Sys.time() - t0, units = "secs")
  nsel <- sum(coef(cv, s = "lambda.min")[-1] != 0)
} else if (tool == "biglasso") {
  suppressMessages(library(biglasso))
  t0 <- Sys.time()
  bdir <- tempfile("biglasso_"); dir.create(bdir)
  Xb <- as.big.matrix(X, backingfile = "X.bin", descriptorfile = "X.desc",
                      backingpath = bdir)
  conv_s <- as.numeric(Sys.time() - t0, units = "secs")
  rm(X); invisible(gc())
  t0 <- Sys.time()
  cv <- cv.biglasso(Xb, y, nfolds = 5, nlambda = 100, lambda.min = 1e-4, ncores = 8)
  fit_s <- as.numeric(Sys.time() - t0, units = "secs")
  load_s <- load_s + conv_s
  nsel <- sum(coef(cv)[-1] != 0)
}
cat(sprintf('{"tool": "%s", "data": "%s", "load": %.3f, "fit": %.3f, "n_selected": %d}\n',
            tool, basename(data_dir), load_s, fit_s, nsel))
