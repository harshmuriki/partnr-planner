# Batch-agnostic variant of figure 01 (export_split_overall.py) with the initial-memory breakdown overlaid.
# Reads BATCH_DIR / FIG_DIR from the environment; run after export_figures.py wrote metric_percentages.csv.
"""Figure 01c_bars (alternative to the 01c slope chart): overall bars (as in figure 01) plus one marker per initial-memory condition on each bar.

Bar = all 450 runs of a baseline. Markers inside the bar, left to right: Accurate, Incomplete, Outdated
(150 runs each), joined by a thin line so the change with memory quality reads within each bar. Writes
01c_success_efficiency_completion_by_memory.{png,pdf,svg,html} into FIG_DIR.
"""
import csv
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MultipleLocator

OUT = Path(os.environ["FIG_DIR"])
NAME = "01c_bars_success_efficiency_completion_by_memory"
LABELS = ["ReAct (images)", "VLM-TAMP", "TRU-POMDP"]
SHOWN = ["ReAct", "VLM-TAMP", "TRU-POMDP"]
COLORS = ["#D55E00", "#0072B2", "#CC79A7"]  # same as figure 01
# Memory markers: shape and color both encode the condition. Okabe-Ito hues not used by the bars, with a dark
# edge so each marker reads on any bar color and on white.
MEMORY = [("ACC", "Accurate", "o"), ("INC", "Incomplete", "^"), ("OUT", "Outdated", "s")]
MEM_COLORS = {"ACC": "#009E73", "INC": "#F0E442", "OUT": "#56B4E9"}
KEYS = ["task_success_percent", "SPL_percent", "task_completion_percent", "TC_SPL_action_percent"]
TICKS = ["Task success", r"SPL$_{\mathit{act}}$", "Task completion", r"TCPL$_{\mathit{act}}$"]
INK, MARK = "#1e293b", "#1e293b"

rows = list(csv.DictReader((OUT / "metric_percentages.csv").open()))
overall = {r["baseline"]: r for r in rows if r["grouping"] == "overall"}
memory = {(r["group"], r["baseline"]): r for r in rows if r["grouping"] == "memory"}
assert set(LABELS) <= set(overall) and all((m, b) in memory for m, _, _ in MEMORY for b in LABELS)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.labelsize": 11,
                     "xtick.labelsize": 10, "ytick.labelsize": 9, "pdf.fonttype": 42, "ps.fonttype": 42})
fig, ax = plt.subplots(figsize=(7.16, 3.7))
width = .24
for i, (base, color) in enumerate(zip(LABELS, COLORS)):
    xs = [x + (i - 1) * (width + .02) for x in range(len(KEYS))]
    vals = [float(overall[base][k]) / 100 for k in KEYS]
    ax.bar(xs, vals, width=width, color=color, zorder=2, alpha=.9)
    for x, k, v in zip(xs, KEYS, vals):
        mx = [x - width * .3, x, x + width * .3]
        my = [float(memory[m, base][k]) / 100 for m, _, _ in MEMORY]
        ax.plot(mx, my, color=MARK, linewidth=.9, zorder=3)
        for xx, yy, (m, _, shape) in zip(mx, my, MEMORY):
            ax.scatter(xx, yy, marker=shape, s=24, color=MEM_COLORS[m], edgecolors=MARK, linewidths=.8, zorder=4)
        ax.text(x, max(v, *my) + .025, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, color=INK)
ax.set_xticks(range(len(KEYS)), TICKS)
ax.set_xlim(-.55, len(KEYS) - .45)
ax.set_ylim(0, 1)
ax.set_ylabel("Score")
ax.yaxis.set_major_locator(MultipleLocator(.25))
ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
ax.grid(axis="y", color="#e2e8f0", linewidth=.8, zorder=0)
for side in ["top", "right"]:
    ax.spines[side].set_visible(False)
for side in ["left", "bottom"]:
    ax.spines[side].set_color("#cbd5e1")
ax.tick_params(axis="both", length=0, pad=7)

base_handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COLORS]
mem_handles = [Line2D([], [], marker=s, linestyle="", color=MEM_COLORS[m], markeredgecolor=MARK,
                      markeredgewidth=.8, markersize=6.5) for m, _, s in MEMORY]
fig.legend(base_handles, [f"{s} (bar: all runs)" for s in SHOWN], loc="upper center", bbox_to_anchor=(.54, 1.0),
           ncol=3, frameon=False, fontsize=8.5, handlelength=1.2)
fig.legend(mem_handles, [f"{n} memory" for _, n, _ in MEMORY], loc="upper center", bbox_to_anchor=(.54, .935),
           ncol=3, frameon=False, fontsize=8.5, handletextpad=.3, columnspacing=1.4)
fig.subplots_adjust(left=.10, right=.985, bottom=.13, top=.82)
for ext in ["pdf", "svg", "png"]:
    fig.savefig(OUT / f"{NAME}.{ext}", dpi=600 if ext == "png" else None, facecolor="white")
plt.close(fig)
svg = (OUT / f"{NAME}.svg").read_text()
svg = svg[svg.index("<svg"):]
(OUT / f"{NAME}.html").write_text(
    '<!doctype html><meta charset="utf-8"><title>Metrics by initial memory</title><style>body{margin:0;'
    'background:white}main{max-width:1100px;margin:auto}svg{width:100%;height:auto;display:block}</style><main>'
    + svg + "</main>")
print(f"Saved {NAME}.png/pdf/svg/html")
