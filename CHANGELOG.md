# Changelog

## 0.1.0 (unreleased)

The first release.

- **`lasso_stream`, `elastic_net_stream`, `ridge_stream`**: penalized least
  squares from a pyfixest formula, with absorbed fixed effects (partialled out,
  never penalized), weights, unpenalized covariates and standardization. The
  penalty is chosen by K-fold cross-validation (lambda_min or lambda_1se), an
  information criterion (AIC, BIC, extended BIC, AICc), the plug-in penalty
  (lasso), or given. Cross-validation needs one pass over the data: each fold's
  cross-products are kept apart. With several fixed effects,
  `cv_fixed_effects="refit"` estimates them again on each fold's training rows.
- **The group lasso and group elastic net** (`groups=`): each factor of the formula
  (`groups="factors"`), or groups you name, enters or leaves the model as a block,
  orthonormalized and penalized by the square root of its size, as grpreg does. With
  `alpha < 1`, grpreg 3.6.0 can keep out a group that its objective admits (its strong
  rule and optimality checks leave out `alpha`); this package's solution meets the
  optimality conditions, and agrees with grpreg's wherever the two select the same
  groups.
- **The plug-in ("rigorous") penalty** of Belloni, Chen, Chernozhukov and Hansen
  (2012), as hdm's `rlasso` computes it, with heteroskedastic or cluster-robust
  loadings.
- **`double_selection_stream`**: post-double-selection inference (Belloni,
  Chernozhukov and Hansen 2014) for one or more treatments, with always-included
  controls and robust or clustered standard errors, returning an hdfe-stream
  regression result.
- **`PenalizedResult`**: `summary()`, `tidy()`, `coef()`, `selected()`, `path()`,
  `cv()`, `plot_path()`, `plot_cv()`, `predict()` and `sample()`.
- **`etable`**: a table of penalized fits, their selected coefficients side by side
  with the fixed effects, the penalty, how it was chosen, the number selected, the
  cross-validated error and N; as Great Tables, a DataFrame, Markdown, HTML or LaTeX.
