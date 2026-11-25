# Function reference

Everything here is importable from `penalized_stream`.

| Name | What it is |
|---|---|
| **[Penalized regression](estimation.md)** | |
| `lasso_stream` | the lasso, with the penalty by cross-validation, a criterion, the plug-in rule or a value |
| `ridge_stream` | ridge regression |
| `elastic_net_stream` | the elastic net |
| `lasso_logit_stream` | the lasso logit |
| `elastic_net_logit_stream` | the elastic-net logit |
| `lasso_mlogit_stream` | the lasso multinomial logit |
| `elastic_net_mlogit_stream` | the elastic-net multinomial logit |
| `lasso_ologit_stream`, `lasso_oprobit_stream` | the lasso ordered logit and probit |
| `elastic_net_ologit_stream`, `elastic_net_oprobit_stream` | the elastic-net ordered logit and probit |
| **[Inference after selection](inference.md)** | |
| `double_selection_stream` | post-double-selection for one or more treatments |
| `double_selection_iv_stream` | post-double-selection with instruments |
| `double_selection_logit_stream` | post-double-selection for a binary outcome |
| `double_ml_stream` | double machine learning, the partially linear model |
| `debiased_lasso_stream` | confidence intervals for a lasso's coefficients |
| `stability_selection_stream` | stability selection with complementary pairs |
| **[Results](results.md)** | |
| `PenalizedResult` | a penalized fit: the path, the chosen penalty, the selected predictors |
| `PenalizedLogitResult` | a penalized logit |
| `PenalizedCategoricalResult` | a penalized multinomial logit, or ordered logit or probit |
| `DoubleSelection`, `DoubleSelectionIV` | what the selection steps chose (`result.double_selection`) |
| `SupScoreTest` | the sup-score test and confidence set, robust to weak instruments |
| `DoubleMLResult` | a double machine learning estimate (hdfe-stream's result API) |
| `DebiasedLassoResult` | debiased lasso estimates and intervals (hdfe-stream's result API) |
| `StabilityResult` | selection probabilities and the stable set |
| **[Tables](tables.md)** | |
| `etable` | penalized fits side by side |

```{toctree}
:hidden:

estimation
inference
results
tables
```
