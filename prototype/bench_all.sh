#!/usr/bin/env bash
# Benchmark grid. Appends one JSON line per run (with peak RSS) to results.jsonl.
set -u
cd "$(dirname "$0")"
PY=${PYTHON:-$(cd .. && pwd)/.venv/bin/python}
# R as tests/r_config.py configures it (r_config.toml, or PENALIZED_RSCRIPT)
eval "$($PY ../tests/r_config.py --shell)"
OUT=${OUT:-results.jsonl}
# Hard per-process memory cap: a run over it is killed alone (exit 137), not the
# whole machine. Keep it well under free memory, leaving room for the desktop.
MEMORY_CAP=${MEMORY_CAP:-10G}
CAP="systemd-run --user --scope -p MemoryMax=$MEMORY_CAP -p MemorySwapMax=0 --quiet"

run() {  # run TOOL DATA
  local tool=$1 data=$2 cmd
  if [[ $tool == glmnet || $tool == biglasso ]]; then cmd="$RSCRIPT bench_one.R"; else cmd="$PY bench_one.py"; fi
  local log; log=$(mktemp)
  if $CAP /usr/bin/time -f "maxrss_kb=%M" timeout 3600 $cmd "$tool" "$data" >"$log" 2>&1; then
    local rss; rss=$(grep -o 'maxrss_kb=[0-9]*' "$log" | tail -1 | cut -d= -f2)
    grep '^{' "$log" | tail -1 | $PY -c "import json,sys; d=json.loads(sys.stdin.read()); d['peak_gb']=round($rss/1048576,2); print(json.dumps(d))" | tee -a "$OUT"
  else
    echo "{\"tool\": \"$tool\", \"data\": \"$(basename "$data")\", \"failed\": true, \"tail\": $($PY -c "import json,sys; print(json.dumps(sys.stdin.read()[-400:]))" <"$log")}" | tee -a "$OUT"
  fi
  rm -f "$log"
}

for d in data/n1000000_k50 data/n5000000_k50 data/n1000000_k200 data/n2000000_k200 data/n1000000_k500; do
  for r in 1 2 3; do run pstream "$d"; done
  run sklearn "$d"
  run glmnet "$d"
done
for d in data/n1000000_k200; do run glum "$d"; run biglasso "$d"; done
if [[ -d data/n10000000_k200 ]]; then
  for r in 1 2 3; do run pstream data/n10000000_k200; done
fi
