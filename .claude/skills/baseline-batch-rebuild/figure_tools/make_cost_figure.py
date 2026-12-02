# Batch-agnostic cost figure (paper order ReAct, VLM-TAMP, TRU-POMDP). Reads BATCH_DIR / FIG_DIR from the
# environment, like the other figure_tools; run after the rows stage of rebuild_batch.sh.
"""Figure 12: per-run cost of each baseline - total tokens, LLM cost (split into input and output dollars), LLM
calls, wall-clock time.

One small panel per measure (each on its own axis): mean per run with a 95% bootstrap CI. LLM cost is rebuilt per
call from each run's llm_costs report (tokens x billed rates): input = fresh + cache-read + cache-write input,
output = reasoning + visible output; the CI is for the total. Writes 12_costs.{png,pdf,svg} and
costs_summary.csv (mean / median / total per measure and baseline) into FIG_DIR.
"""
import csv
import json
import os
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BATCH = Path(os.environ["BATCH_DIR"])
OUT = Path(os.environ["FIG_DIR"])
NAME = "12_costs"
PLANNERS = [("react", "ReAct"), ("vlm-tamp", "VLM-TAMP"), ("tru-pomdp", "TRU-POMDP")]
COLORS = ["#D55E00", "#0072B2", "#CC79A7"]  # same as figures 01-10
SIM_HZ = 120  # evaluation.combined_time_sim_freq: simulated action time = sim_steps / 120


def tokens(row):
    """Input / output (incl. reasoning) tokens from the run's model_costs, falling back to cost_metrics."""
    try:
        metrics = json.loads(Path(row["source_run_json"]).read_text()).get("metrics") or {}
    except (OSError, ValueError, KeyError):
        return None, None
    tok = (metrics.get("model_costs") or {}).get("tokens") or {}
    cm = metrics.get("cost_metrics") or {}
    inp = tok.get("input") if tok.get("input") is not None else cm.get("prompt_tokens")
    out = tok.get("output") if tok.get("output") is not None else cm.get("completion_tokens")
    return inp, out


def usd_split(row):
    """(input $, output $) for one run, from the per-call llm_costs report."""
    try:
        metrics = json.loads(Path(row["source_run_json"]).read_text()).get("metrics") or {}
        calls = json.loads(Path(metrics["model_cost_report"]).read_text()).get("calls") or []
    except (OSError, ValueError, KeyError, TypeError):
        return None, None
    inp = out = 0.0
    for call in calls:
        usage = call.get("usage") or {}
        if not usage:
            continue
        rates = (call.get("billing") or {}).get("rates_usd_per_million") or {}
        details = usage.get("prompt_tokens_details") or {}
        read, write = details.get("cached_tokens") or 0, details.get("cache_write_tokens") or 0
        fresh = (usage.get("prompt_tokens") or 0) - read - write
        inp += (fresh * rates.get("input", 0) + read * rates.get("cached", 0) + write * rates.get("cache_write", 0)) / 1e6
        out += (usage.get("completion_tokens") or 0) * rates.get("output", 0) / 1e6
    return inp, out


def num(v):
    return float(v) if v is not None else None


# (key, panel title, unit label, value fn)
MEASURES = [
    ("total_tokens", "Total tokens", "thousand tokens",
     lambda r: (r["_in"] + r["_out"]) / 1e3 if r["_in"] is not None and r["_out"] is not None else None),
    ("usd", "LLM cost", "$", lambda r: r["_usd_in"] + r["_usd_out"] if r["_usd_in"] is not None else None),
    ("llm_calls", "LLM calls", "calls", lambda r: num(r.get("llm_requests"))),
    ("wall_time", "Wall-clock time", "seconds", lambda r: num(r.get("runtime_s"))),
]


def ci(values, n=2000, seed=0):
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(n))
    return means[int(.025 * n)], means[int(.975 * n) - 1]


def main():
    rows = json.loads((BATCH / "baseline_results.json").read_text())
    by_planner = {p: [r for r in rows if r["id"].startswith(p + "/")] for p, _ in PLANNERS}
    for p, rs in by_planner.items():
        assert rs, f"no rows for {p}"
        for r in rs:
            r["_in"], r["_out"] = tokens(r)
            r["_usd_in"], r["_usd_out"] = usd_split(r)

    stats = {}  # (measure, planner) -> dict
    for key, _, _, fn in MEASURES:
        for p, _ in PLANNERS:
            rs = by_planner[p]
            vals = [v for v in (fn(r) for r in rs) if v is not None]
            lo, hi = ci(vals) if vals else (None, None)
            srt = sorted(vals)
            stats[key, p] = dict(mean=sum(vals) / len(vals) if vals else float("nan"), lo=lo, hi=hi,
                                 median=srt[len(srt) // 2] if srt else None, total=sum(vals),
                                 n=len(rs), n_missing=len(rs) - len(vals))
    for p, _ in PLANNERS:  # input / output parts of the LLM cost bar (means; not plotted with CIs)
        rs = [r for r in by_planner[p] if r["_usd_in"] is not None]
        for part in ("in", "out"):
            vals = [r[f"_usd_{part}"] for r in rs]
            stats[f"usd_{part}put", p] = dict(mean=sum(vals) / len(vals), lo=None, hi=None, median=None,
                                             total=sum(vals), n=len(by_planner[p]), n_missing=len(by_planner[p]) - len(rs))

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9.5,
                         "axes.labelsize": 8.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, len(MEASURES), figsize=(7.16, 2.55))
    for ax, (key, title, unit, _) in zip(axes.flat, MEASURES):
        means = [stats[key, p]["mean"] for p, _ in PLANNERS]
        err = [[m - stats[key, p]["lo"] for m, (p, _) in zip(means, PLANNERS)],
               [stats[key, p]["hi"] - m for m, (p, _) in zip(means, PLANNERS)]]
        if key == "usd":  # input dollars (light tint) below output dollars (full colour); CI on the total
            ins = [stats["usd_input", p]["mean"] for p, _ in PLANNERS]
            ax.bar(range(3), ins, width=.62, color=COLORS, alpha=.4, zorder=3, edgecolor="white", linewidth=1)
            ax.bar(range(3), [m - i for m, i in zip(means, ins)], bottom=ins, width=.62, color=COLORS, zorder=3,
                   edgecolor="white", linewidth=1)
            ax.errorbar(range(3), means, yerr=err, fmt="none", ecolor="#475569", elinewidth=1, capsize=2.5, zorder=4)
            # Input/output key directly under this panel's title.
            ax.legend([plt.Rectangle((0, 0), 1, 1, color="#64748b", alpha=.4),
                       plt.Rectangle((0, 0), 1, 1, color="#64748b")], ["input", "output"], loc="lower center",
                      bbox_to_anchor=(.5, 1.0), ncol=2, fontsize=7, frameon=False, handlelength=.9,
                      handletextpad=.4, columnspacing=.9, borderaxespad=.1)
        else:
            ax.bar(range(3), means, width=.62, color=COLORS, zorder=3,
                   yerr=err, error_kw=dict(ecolor="#475569", elinewidth=1, capsize=2.5, zorder=4))
        fmt = (lambda v: f"${v:.3f}") if unit == "$" else (lambda v: f"{v:.1f}" if v < 100 else f"{v:.0f}")
        top = max(stats[key, p]["hi"] for p, _ in PLANNERS)
        for x, (p, _), m in zip(range(3), PLANNERS, means):  # label just above each CI whisker
            ax.text(x, stats[key, p]["hi"] + top * .03, fmt(m), ha="center", va="bottom", fontsize=7, color="#1e293b")
        ax.set_title(title, color="#0f172a", fontsize=9, pad=15)  # room for the LLM-cost key
        ax.set_ylabel(unit, color="#475569", fontsize=8, labelpad=2)
        ax.set_xticks([])
        ax.set_xlim(-.6, 2.6)
        ax.set_ylim(0, max((stats[key, p]["hi"] or stats[key, p]["mean"]) for p, _ in PLANNERS) * 1.22)
        ax.grid(axis="y", color="#e2e8f0", linewidth=.8, zorder=0)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        for side in ["left", "bottom"]:
            ax.spines[side].set_color("#cbd5e1")
        ax.tick_params(axis="both", length=0, pad=4, colors="#334155")
    n = {label: stats["usd", p]["n"] for p, label in PLANNERS}
    for p, label in PLANNERS:
        print(label, "cost per run: input", round(stats["usd_input", p]["mean"], 5), "output",
              round(stats["usd_output", p]["mean"], 5), "| row llm_usd mean",
              round(sum(num(r.get("llm_usd")) or 0 for r in by_planner[p]) / len(by_planner[p]), 5))
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COLORS]
    fig.legend(handles, [label for _, label in PLANNERS], loc="upper center", bbox_to_anchor=(.5, .998), ncol=3,
               frameon=False, fontsize=9, handlelength=1.2)
    fig.text(.01, .012, "Mean per run with 95% bootstrap CI (on the total). Tokens and $ count input (incl. cached) and "
             "output (incl. reasoning).\n"
             f"Runs: {', '.join(f'{k} {v}' for k, v in n.items())}. ReAct dollars are estimates "
             "(cache writes not reported); the others are exact.",
             fontsize=7, color="#64748b")
    fig.tight_layout(rect=(0, .12, 1, .9), w_pad=.9)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(OUT / f"{NAME}.{ext}", dpi=600 if ext == "png" else None, facecolor="white")
    plt.close(fig)

    with (OUT / "costs_summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["measure", "baseline", "mean", "ci95_lo", "ci95_hi", "median", "total", "runs", "runs_missing", "successes"])
        for key in [m[0] for m in MEASURES] + ["usd_input", "usd_output"]:
            for p, label in PLANNERS:
                s = stats[key, p]
                w.writerow([key, label, s["mean"], s["lo"], s["hi"], s["median"], s["total"], s["n"],
                            s["n_missing"], s.get("successes", "")])
    print(f"Saved {NAME}.png/pdf/svg and costs_summary.csv to {OUT}")


if __name__ == "__main__":
    main()
