"""Time lasso_stream (5-fold CV, 100 penalties) on a prototype panel.

    python benchmarks/quick_lasso.py DATA_DIR [FE]
"""
import json
import sys
import time

from hdfe_stream.core.resources import peak_rss_gb

from penalized_stream import lasso_stream

data_dir = sys.argv[1]
fe = sys.argv[2] if len(sys.argv) > 2 else None
k = int(data_dir.rstrip("/").split("_k")[1])
rhs = " + ".join(f"x{j}" for j in range(k))
fml = f"y ~ {rhs}" + (f" | {fe}" if fe else "")
t = time.perf_counter()
fit = lasso_stream(fml, f"{data_dir}/*.parquet", verbose=False)
print(json.dumps({"data": data_dir.split("/")[-1], "fe": fe,
                  "seconds": round(time.perf_counter() - t, 2),
                  "solve_seconds": fit.diagnostics.get("solve_seconds"),
                  "n_selected": len(fit.selected()), "peak_gb": round(peak_rss_gb(), 2)}))
