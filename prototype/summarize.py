"""Table of results.jsonl: median fit time and peak memory per tool and panel."""

import json
import statistics
import sys
from collections import defaultdict

path = sys.argv[1] if len(sys.argv) > 1 else "results.jsonl"
runs = defaultdict(list)
for line in open(path):
    d = json.loads(line)
    runs[(d["data"], d["tool"])].append(d)

order = ["pstream", "sklearn", "glmnet", "glum", "biglasso"]


def size(name):
    n, k = name[1:].split("_k")
    return int(n), int(k)


print("| panel (rows × covariates) | tool | runs | fit s (median) | load s | peak GB | selected | × pstream |")
print("|---|---|---|---|---|---|---|---|")
for data in sorted({d for d, _ in runs}, key=lambda s: (size(s)[1], size(s)[0])):
    n, k = size(data)
    base = None
    for tool in order:
        rs = runs.get((data, tool))
        if not rs:
            continue
        ok = [r for r in rs if not r.get("failed")]
        if not ok:
            print(f"| {n/1e6:g}M × {k} | {tool} | {len(rs)} | failed | | | | |")
            continue
        fit = statistics.median(r["fit"] for r in ok)
        if tool == "pstream":
            base = fit
        ratio = f"{fit / base:.0f}×" if base and tool != "pstream" else ""
        rng = f" ({min(r['fit'] for r in ok):.1f}–{max(r['fit'] for r in ok):.1f})" if len(ok) > 1 else ""
        print(f"| {n/1e6:g}M × {k} | {tool} | {len(ok)} | {fit:.2f}{rng} | "
              f"{statistics.median(r['load'] for r in ok):.1f} | "
              f"{max(r['peak_gb'] for r in ok):.1f} | {ok[0]['n_selected']} | {ratio} |")
