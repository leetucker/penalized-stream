# Penalties in other packages

Packages that fit the same lasso write its objective differently, so the same
fit has a different penalty value in each. This page converts them.

This package minimizes, over covariates standardized to unit variance (with
`standardize=True`, the default; the coefficients are reported on the
covariates' own scale):

    1/(2W) sum_i w_i (y_i - b0 - x_i'b)^2
        + penalty * sum_j pf_j (l1_ratio |b_j| + (1 - l1_ratio)/2 b_j^2)

where W is the sum of the weights (the number of rows without weights) and
pf_j is 0 for an unpenalized covariate and 1 otherwise.

## The lasso (`l1_ratio=1`)

| Package | Its penalty | This package's `penalty` |
|---|---|---|
| glmnet (`alpha = 1`) | `lambda` | `lambda` |
| glmnet with `penalty.factor` | `lambda` | `lambda * sum(pf) / p` (glmnet rescales the factors to sum to the number of covariates p) |
| scikit-learn `Lasso` | `alpha` | `alpha` (on standardized covariates; scikit-learn does not standardize) |
| hdm `rlasso` | `lambda_j = lambda0 * ups_j` (objective RSS + sum lambda_j abs(b_j), centered covariates) | `lambda0 / (2n)`, with penalty factors `ups_j / sd_j` |
| Stata lassopack `lasso2` | `lambda` (objective RSS / n + lambda / n * sum abs(b_j)) | `lambda / (2n)` |

## The elastic net and ridge

scikit-learn's `ElasticNet(alpha, l1_ratio)` is this package's
`elastic_net_stream(penalty=alpha, l1_ratio=l1_ratio)` on standardized
covariates.

glmnet scales the outcome to unit variance before it fits and scales the
coefficients back afterwards, which changes its elastic net's L2 part. A
glmnet fit with `lambda` and `alpha` and an outcome whose standard deviation
(dividing by n) is s is this package's fit with

    penalty  = lambda * (alpha + (1 - alpha) / s)
    l1_ratio = alpha / (alpha + (1 - alpha) / s)

When s is 1 the two are the same. The same holds for glmnet's ridge (`alpha = 0`).

scikit-learn's `Ridge(alpha)` minimizes sum_i w_i (y_i - x_i'b)^2 + alpha |b|^2;
it is this package's `ridge_stream(penalty=alpha / W)` on standardized covariates.

## The plug-in penalty

`penalty="rigorous"` computes hdm's `rlasso` penalty: `lambda0 = 2 c sqrt(n)
qnorm(1 - gamma / (2p))` with `c = 1.1` and `gamma = 0.1 / log(n)`, and
heteroskedastic loadings `ups_j = sqrt(mean(x_j^2 e^2))` iterated from
residuals as hdm iterates them. With `cluster=`, the loadings are
`sqrt(sum_g (sum_{i in g} x_ij e_i)^2 / n)` (Belloni, Chernozhukov, Hansen and
Kozbur 2016). The selected covariates are hdm's; the coefficients reported
are the lasso's at that penalty, while hdm's `rlasso` reports least squares on
the selected covariates (its `post = TRUE`).

## Post-double-selection with instruments

`double_selection_iv_stream` makes hdm's selections: `rlassoIVselectX`'s
(lassos of the outcome, the treatment and each instrument on the controls) or,
with `select_instruments=True`, `rlassoIV`'s (a lasso of the treatment on the
instruments and the controls, and a lasso of its post-lasso fit on the
controls, with the lassos of the outcome and the treatment).

Its default estimate (`method="union"`) is 2SLS with the union of the
selected controls, as Stata's `ivlasso` reports under "PDS".
`method="partialling_out"` gives hdm's estimate (`ivlasso`'s "CHS"): the
outcome, the treatment and each instrument less its post-lasso fit on its own
selected controls, then 2SLS on those residuals. With `select_instruments=True`,
the single instrument is the first-stage fit less its post-lasso fit on the
controls selected for it, the treatment's residual subtracts that same fit,
and the lasso of the treatment on the controls is not run, as in `rlassoIV`.
The coefficient is hdm's. The standard errors differ from hdm's only by the
small-sample factor: hdfe-stream's divide by N − K, with K the intercept (or
the fixed effects) and the treatment, while hdm's homoscedastic SE divides by
N − 1 and its robust SE is HC0. Both estimates are valid after selection;
they differ in finite samples.

## Information criteria

With RSS the weighted sum of squared residuals, N the number of rows (the sum
of the weights for frequency weights), and df the degrees of freedom (the
number of nonzero coefficients for the lasso; Zou, Hastie and Tibshirani's
trace for the elastic net and ridge) plus one for the intercept, or plus the
fixed effects' degrees of freedom:

    AIC  = N log(RSS / W) + 2 df
    BIC  = N log(RSS / W) + log(N) df
    EBIC = BIC + 2 xi df log(p),   xi = 1 - log(N) / (2 log(p)), kept within [0, 1]
    AICc = N log(RSS / W) + 2 df N / (N - df - 1)

## The group lasso

With `groups=`, each group's covariates are standardized and orthonormalized
(their covariance in the sample is the identity), and the penalty is

    penalty * sum_g sqrt(K_g) (l1_ratio ||b_g|| + (1 - l1_ratio)/2 ||b_g||^2)

on the orthonormalized coefficients, K_g the group's rank: grpreg's `grLasso`
with `lambda = penalty` and `alpha = l1_ratio`. grpreg's degrees of freedom
(less one, for its intercept) are this package's `df`.

## The penalized logit

`lasso_logit_stream` and `elastic_net_logit_stream` minimize

    -(1/W) sum_i w_i loglik_i + penalty * sum_j (l1_ratio |b_j| + (1 - l1_ratio)/2 b_j^2)

over standardized covariates: glmnet's `family = "binomial"` objective, so
`penalty` is glmnet's `lambda` and `l1_ratio` its `alpha`. scikit-learn's
`LogisticRegression` uses `C = 1 / (n * penalty)` with the unscaled
covariates. With a fixed effect, the result equals glmnet's with the
fixed effect's indicators unpenalized and no intercept. Pass glmnet
`lambda * k / (k + G)`, because glmnet rescales penalty factors to sum to the
number of columns.

The cross-validated error is the held-out mean binomial deviance (glmnet's
`type.measure = "deviance"`). The information criteria use the deviance
where the linear fits use N log(RSS / W), and count the intercept or the G
group effects among the parameters.

The plug-in penalty is hdm's `rlassologit`: hdm's `lambda0 = c/2 sqrt(n)
qnorm(1 - gamma / (2p))` is `penalty = lambda0 / (2n)` here, with c = 1.1
and gamma = 0.1 / log n. hdm's own default is c = 0.5 when `post = FALSE`.
Selected coefficients are the lasso's; refit them with hdfe-stream's
`feglm_stream` for post-lasso estimates.
