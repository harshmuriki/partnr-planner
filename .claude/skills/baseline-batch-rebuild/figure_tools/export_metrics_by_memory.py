# Batch-agnostic figure 01c and its companion table: the four figure-01 metrics by initial memory.
# Reads BATCH_DIR / FIG_DIR from the environment; run after refresh_paper_action_spl.py (metric_percentages.csv).
"""Figure 01c + table: Task success, SPL_act, Task completion and TCPL_act per baseline for Accurate, Incomplete
and Outdated initial memory (150 runs each) and overall (All, 450 runs).

Per-run values come from tc_spl_data.json (fields success, spl, completion, tcae), the same source as figure 01;
means are checked against metric_percentages.csv. Error bars are 95% percentile bootstrap CIs of the mean
(5000 resamples, fixed seed). Line styles and markers follow figure 03.

Writes into FIG_DIR:
- 01c_success_efficiency_completion_by_memory.{png,pdf,svg,html}: one slope panel per metric, plus a hollow
  "All" marker per baseline.
- 01c_metrics_by_memory_table.tex: booktabs table, metric blocks x baselines, columns ACC / INC / OUT / Avg,
  best mean per column in bold, second best underlined (needs \\usepackage{booktabs}).
- 01c_metrics_by_memory.csv: means and CIs behind both.
"""
import csv
import json
import os
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MultipleLocator

BATCH = Path(os.environ["BATCH_DIR"])
OUT = Path(os.environ["FIG_DIR"])
NAME = "01c_success_efficiency_completion_by_memory"
BASELINES = [  # (label in tc_spl_data / metric_percentages.csv, shown, color, line style, marker)
    ("ReAct (images)", "ReAct", "#D55E00", (0, (5, 2.5)), "s"),
    ("VLM-TAMP", "VLM-TAMP", "#0072B2", "-", "o"),
    ("TRU-POMDP", "TRU-POMDP", "#CC79A7", (0, (1, 1.6)), "^"),
]
MEMORY = [("ACC", "Accurate"), ("INC", "Incomplete"), ("OUT", "Outdated")]
GROUPS = [m for m, _ in MEMORY] + ["All"]
METRICS = [  # (tc_spl_data field, metric_percentages.csv column, figure title, table name)
    ("success", "task_success_percent", "Task success", "Task success"),
    ("spl", "SPL_percent", r"SPL$_{\mathit{act}}$", r"SPL$_{\mathit{act}}$"),
    ("completion", "task_completion_percent", "Task completion", "Task completion"),
    ("tcae", "TC_SPL_action_percent", r"TCPL$_{\mathit{act}}$", r"TCPL$_{\mathit{act}}$"),
]


def bootstrap_ci(values, n=5000, seed=0):
    rng = random.Random(seed)
    k = len(values)
    means = sorted(sum(rng.choices(values, k=k)) / k for _ in range(n))
    return means[int(.025 * n)], means[int(.975 * n) - 1]


def compute():
    data = json.loads((BATCH / "tc_spl_data.json").read_text())
    key_of = {b["label"]: b["key"] for b in data["baselines"]}
    pct = {(r["grouping"], r["group"], r["baseline"]): r
           for r in csv.DictReader((OUT / "metric_percentages.csv").open())}
    stats = {}
    for base, *_ in BASELINES:
        runs = [r for r in data["rows"] if r["condition"] == key_of[base]]
        for group in GROUPS:
            sel = runs if group == "All" else [r for r in runs if r["memory"] == group]
            assert len(sel) == (450 if group == "All" else 150), (base, group, len(sel))
            for field, col, _, _ in METRICS:
                vals = [float(r[field]) for r in sel if r.get(field) is not None]
                mean = sum(vals) / len(vals)
                ref = pct["overall", "all", base] if group == "All" else pct["memory", group, base]
                assert abs(100 * mean - float(ref[col])) < 1e-6, (base, group, field, mean, ref[col])
                lo, hi = bootstrap_ci(vals)
                stats[base, group, field] = dict(mean=mean, lo=lo, hi=hi, n=len(vals))
    return stats


def figure(stats):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 10,
                         "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, len(METRICS), figsize=(7.16, 2.85), sharey=True)
    xs = list(range(len(MEMORY)))
    x_all = len(MEMORY) + .35  # overall average, set apart from the memory slope
    for ax, (field, _, title, _) in zip(axes, METRICS):
        ax.axvline(len(MEMORY) - .32, color="#cbd5e1", linewidth=.8, zorder=1)
        for j, (base, shown, color, style, marker) in enumerate(BASELINES):
            dx = (j - 1) * .07  # small dodge so CIs of close baselines do not sit on top of each other
            s = [stats[base, m, field] for m, _ in MEMORY]
            ys = [v["mean"] for v in s]
            ax.vlines([x + dx for x in xs], [v["lo"] for v in s], [v["hi"] for v in s], color=color,
                      linewidth=.9, linestyle="-", zorder=2)
            ax.plot([x + dx for x in xs], ys, color=color, linestyle=style, linewidth=1.8, marker=marker,
                    markersize=5.5, markeredgecolor="white", markeredgewidth=.8, label=shown, zorder=3)
            a = stats[base, "All", field]
            ax.errorbar([x_all + (j - 1) * .17], [a["mean"]], yerr=[[a["mean"] - a["lo"]], [a["hi"] - a["mean"]]],
                        linestyle="", marker=marker, markersize=6.5, markerfacecolor="white",
                        markeredgecolor=color, markeredgewidth=1.6, ecolor=color, elinewidth=.9, capsize=0, zorder=4)
        ax.set_title(title, color="#0f172a", pad=6)
        ax.set_xticks([*xs, x_all], [m for m, _ in MEMORY] + ["All"])
        ax.set_xlim(-.3, x_all + .3)
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_locator(MultipleLocator(.25))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.grid(axis="y", color="#e2e8f0", linewidth=.8, zorder=0)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        for side in ["left", "bottom"]:
            ax.spines[side].set_color("#cbd5e1")
        ax.tick_params(axis="both", length=0, pad=5, colors="#334155")
    axes[0].set_ylabel("Score")
    handles = [Line2D([], [], color=c, linestyle=st, linewidth=1.8, marker=mk, markersize=5.5, markeredgecolor="white")
               for _, _, c, st, mk in BASELINES]
    labels = [shown for _, shown, *_ in BASELINES]
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, 1.0), ncol=3, frameon=False, fontsize=9,
               handlelength=2.6)
    fig.supxlabel("Initial memory: ACC = Accurate, INC = Incomplete, OUT = Outdated (150 runs each); "
                  "All = all 450 runs (hollow marker)\nError bars: 95% bootstrap CI of the mean",
                  fontsize=8, color="#334155", y=.01)
    fig.subplots_adjust(left=.085, right=.99, bottom=.23, top=.8, wspace=.12)
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(OUT / f"{NAME}.{ext}", dpi=600 if ext == "png" else None, facecolor="white")
    plt.close(fig)
    svg = (OUT / f"{NAME}.svg").read_text()
    svg = svg[svg.index("<svg"):]
    (OUT / f"{NAME}.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Metrics by initial memory</title><style>body{margin:0;'
        'background:white}main{max-width:1100px;margin:auto}svg{width:100%;height:auto;display:block}</style><main>'
        + svg + "</main>")


def table(stats):
    lines = [
        "% Generated by figure_tools/export_metrics_by_memory.py; needs \\usepackage{booktabs}.",
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\caption{Task success, efficiency, and completion by initial robot memory. ACC, INC and OUT: accurate,",
        "incomplete and outdated memory (150 runs per baseline each); Avg: all 450 runs. Per metric and column, best in bold",
        "and second best underlined.}",
        "\\label{tab:metrics_by_memory}",
        "\\begin{tabular}{llcccc}",
        "\\toprule",
        "Metric & Method & ACC & INC & OUT & Avg \\\\",
        "\\midrule",
    ]
    for i, (field, _, _, name) in enumerate(METRICS):
        ranked = {g: sorted({round(stats[b, g, field]["mean"], 2) for b, *_ in BASELINES}, reverse=True) for g in GROUPS}
        for j, (base, shown, *_) in enumerate(BASELINES):
            cells = []
            for g in GROUPS:
                v = round(stats[base, g, field]["mean"], 2)
                if v == ranked[g][0]:
                    cells.append(f"\\textbf{{{v:.2f}}}")
                elif len(ranked[g]) > 1 and v == ranked[g][1]:
                    cells.append(f"\\underline{{{v:.2f}}}")
                else:
                    cells.append(f"{v:.2f}")
            lines.append(f"{name if j == 0 else ''} & {shown} & " + " & ".join(cells) + " \\\\")
        lines.append("\\midrule" if i < len(METRICS) - 1 else "\\bottomrule")
    lines += ["\\end{tabular}", "\\end{table}", ""]
    (OUT / "01c_metrics_by_memory_table.tex").write_text("\n".join(lines))
    with (OUT / "01c_metrics_by_memory.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "baseline", "memory", "runs", "mean", "ci95_lo", "ci95_hi"])
        for field, *_ in METRICS:
            for base, shown, *_ in BASELINES:
                for g in GROUPS:
                    s = stats[base, g, field]
                    w.writerow([field, shown, g, s["n"], f"{s['mean']:.4f}", f"{s['lo']:.4f}", f"{s['hi']:.4f}"])


if __name__ == "__main__":
    stats = compute()
    figure(stats)
    table(stats)
    print(f"Saved {NAME}.png/pdf/svg/html, 01c_metrics_by_memory_table.tex, 01c_metrics_by_memory.csv")
