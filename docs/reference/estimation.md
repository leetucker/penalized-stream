# Penalized regression

One function per method. They share the formula and data arguments, the
penalty, the folds, weights, standardization, unpenalized predictors and
hdfe-stream's options (`workdir`, `n_threads`, `max_memory_gb`, ...).

```{eval-rst}
.. currentmodule:: penalized_stream

.. autofunction:: lasso_stream

.. autofunction:: ridge_stream

.. autofunction:: elastic_net_stream

.. autofunction:: lasso_logit_stream

.. autofunction:: elastic_net_logit_stream

.. autofunction:: lasso_probit_stream

.. autofunction:: elastic_net_probit_stream

.. autofunction:: lasso_poisson_stream

.. autofunction:: elastic_net_poisson_stream

.. autofunction:: lasso_mlogit_stream

.. autofunction:: elastic_net_mlogit_stream

.. autofunction:: lasso_ologit_stream

.. autofunction:: elastic_net_ologit_stream

.. autofunction:: lasso_oprobit_stream

.. autofunction:: elastic_net_oprobit_stream
```
