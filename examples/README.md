# Examples

One script for each page of the
[guide](https://leetucker.github.io/penalized-stream/examples/index.html),
which explains what the script shows, with its output. Every script runs on
the American Community Survey: California's people aged 25 to 64 in the 2023
Public Use Microdata Sample, about 200,000 people and 150,000 workers.
`acs_data.py` downloads the file from the Census Bureau the first time
(70 MB, into `examples/data/`) and builds the columns the scripts use:

```bash
pip install penalized-stream matplotlib
python examples/quickstart.py
```

`load_acs(state="oh")` uses another state's file, and
`load_acs(national=True)` the whole 2019-2023 5-year sample (a 2.2 GB
download; the benchmarks use it). Scripts that write files put them in
`examples/output/`, which nothing needs afterwards.

| File | What it shows |
|---|---|
| [`quickstart.py`](quickstart.py) | A cross-validated lasso of wages on about 2,000 indicators, and the gender wage gap by post-double-selection. Start here. |
| [`prediction.py`](prediction.py) | The lasso, ridge and elastic net on the same folds; lambda_min, lambda_1se and the BIC; held-out error from lazy predictions; the group lasso; PUMA fixed effects; a table. |
| [`employment.py`](employment.py) | A lasso logit of employment: cross-validation on the deviance, predicted probabilities and their calibration, a fixed effect. |
| [`commute.py`](commute.py) | A lasso Poisson regression of commute time: cross-validation on the deviance, rate ratios, predicted minutes and their calibration, PUMA fixed effects. |
| [`gender_gap.py`](gender_gap.py) | The gender gap after selecting controls: post-double-selection with robust and clustered standard errors, double machine learning, the debiased lasso, and why it takes two lassos. |
| [`schooling_iv.py`](schooling_iv.py) | The return to schooling, instrumented by quarter of birth and its interactions with birthplace: selected instruments, the two IV estimates, the first-stage F, the sup-score test. |
| [`stability.py`](stability.py) | Which factors predict wages reliably: stability selection of groups, with a bound on false selections. |
