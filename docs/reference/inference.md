# Inference after selection

The post-double-selection, double machine learning and debiased lasso
results are hdfe-stream results: `summary()`, `tidy()`, `confint()`,
`wald_test()` and hdfe-stream's `etable` work on them as on a regression.

```{eval-rst}
.. currentmodule:: penalized_stream

.. autofunction:: double_selection_stream

.. autofunction:: double_selection_iv_stream

.. autofunction:: double_selection_logit_stream

.. autofunction:: double_ml_stream

.. autofunction:: debiased_lasso_stream

.. autofunction:: stability_selection_stream
```
