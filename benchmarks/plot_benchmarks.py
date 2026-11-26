"""The benchmark figures: time and peak memory against rows, one figure per
model, from benchmarks/results/acs.csv.

    python benchmarks/plot_benchmarks.py

Writes docs/figures/acs_<model>.light.svg and .dark.svg (or into
$PENALIZED_BENCH_FIGURES). penalized-stream's configurations are drawn solid
(its fixed-effect variant dashed: a richer model), the other libraries'
dotted; a configuration that failed, ran out of memory or timed out at a size
ends with an x at the last size it finished.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = Path(os.environ.get("PENALIZED_BENCH_RESULTS", HERE / "results"))
FIGURES = Path(os.environ.get("PENALIZED_BENCH_FIGURES", HERE.parent / "docs" / "figures"))
TITLES = {"wage": "Lasso, 5-fold cross-validation: log wage on ~2,000 indicators",
          "gap": "Post-double-selection: the gender wage gap",
          "employment": "Lasso logit, 5-fold cross-validation: employment on 153 indicators",
          "class": "Lasso multinomial logit, 5-fold cross-validation: class of worker",
          "schooling": "Lasso ordered logit, 5-fold cross-validation: educational attainment"}
THEMES = {"light": {"fg": "#1f2328", "grid": "#d0d7de", "bg": "white"},
          "dark": {"fg": "#e6edf3", "grid": "#30363d", "bg": "#0d1117"}}
PALETTE = ["#2f6fdf", "#d9622b", "#2a9d6f", "#9b59b6", "#c0392b", "#7f8c8d"]


def rows():
    path = RESULTS / "acs.csv"
    if not path.exists():
        return []
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def series(data, model):
    out = {}
    for r in data:
        if r["model"] != model:
            continue
        s = out.setdefault(r["configuration"], {"ok": [], "failed": None,
                                                "order": int(r.get("order") or 0)})
        if r["status"] == "ok":
            s["ok"].append((int(r["n"]), float(r["wall_s"]), float(r["peak_memory_mb"]) / 1e3))
        elif not r["status"].startswith("skipped"):
            n = int(r["n"])
            s["failed"] = n if s["failed"] is None else min(s["failed"], n)
    for s in out.values():
        s["ok"].sort()
    return dict(sorted(out.items(), key=lambda kv: kv[1]["order"]))


def style(label):
    if label.startswith("penalized-stream"):
        return "--" if "fixed effects" in label else "-", 2.2
    return ":", 1.6


def draw(model, data, theme):
    t = THEMES[theme]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=t["bg"])
    for ax, (k, ylabel) in zip(axes, ((1, "seconds (read + fit)"), (2, "peak memory (GB)")),
                               strict=True):
        ax.set_facecolor(t["bg"])
        for i, (label, s) in enumerate(data.items()):
            if not s["ok"]:
                continue
            xs = [p[0] for p in s["ok"]]
            ys = [p[k] for p in s["ok"]]
            ls, lw = style(label)
            color = PALETTE[i % len(PALETTE)]
            ax.plot(xs, ys, ls, lw=lw, marker="o", ms=3.5, color=color, label=label)
            if s["failed"] is not None:
                ax.plot([xs[-1]], [ys[-1]], "x", ms=9, mew=2, color=color)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("rows", color=t["fg"])
        ax.set_ylabel(ylabel, color=t["fg"])
        ax.grid(True, which="major", color=t["grid"], lw=0.6)
        ax.tick_params(colors=t["fg"], which="both")
        for spine in ax.spines.values():
            spine.set_color(t["grid"])
    handles, labels = axes[0].get_legend_handles_labels()
    leg = fig.legend(handles, labels, loc="lower center", ncol=min(3, len(labels)),
                     frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.02))
    for text in leg.get_texts():
        text.set_color(t["fg"])
    fig.suptitle(TITLES.get(model, model), color=t["fg"], fontsize=11)
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"acs_{model}.{theme}.svg", facecolor=t["bg"])
    plt.close(fig)


def main():
    data = rows()
    models = list(dict.fromkeys(r["model"] for r in data))
    for model in models:
        s = series(data, model)
        for theme in THEMES:
            draw(model, s, theme)
    print(f"{len(models)} models -> {FIGURES}")


if __name__ == "__main__":
    main()
