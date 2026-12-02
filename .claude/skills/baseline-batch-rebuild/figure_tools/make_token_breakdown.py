# Batch-agnostic token/cost breakdown (paper order ReAct, VLM-TAMP, TRU-POMDP). Reads BATCH_DIR / FIG_DIR from
# the environment, like the other figure_tools; run after the rows stage of rebuild_batch.sh.
"""Figure 13: where each baseline's LLM tokens and dollars go.

Panels (mean per run over all runs of a baseline, from each run's per-call llm_costs report):
  a) tokens per run, stacked by type: fresh input, cache write, cache read, reasoning output, visible output;
  b) LLM cost per run, stacked by the same types (per-call billed rates);
  c) output tokens per LLM call, by call type (VLM-TAMP: Turn 1 = English subgoals from images, Turn 2 =
     translation to predicate subgoals; identified by response id in vlm_tamp_pddl_log.jsonl).
ReAct's API responses do not report cache writes: its uncached input is all counted as fresh input.
Writes 13_token_breakdown.{png,pdf,svg} and token_breakdown.csv into FIG_DIR.
"""
import ast
import csv
import json
import os
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BATCH = Path(os.environ["BATCH_DIR"])
OUT = Path(os.environ["FIG_DIR"])
NAME = "13_token_breakdown"
PLANNERS = [("react", "ReAct"), ("vlm-tamp", "VLM-TAMP"), ("tru-pomdp", "TRU-POMDP")]
# Input types in slate (dark -> light = full price -> cheapest), output types in amber; lightness separates
# them for colour-blind readers and in greyscale.
TYPES = [("fresh_input", "Fresh input", "#475569"), ("cache_write", "Cache write", "#94A3B8"),
         ("cache_read", "Cache read", "#CBD5E1"), ("reasoning", "Reasoning output", "#B45309"),
         ("visible", "Visible output", "#F5A524")]
INK = "#1e293b"


def call_kinds(run_folder):
    """response id -> VLM-TAMP call type, from the planner's event log."""
    kinds = {}
    for log in Path(run_folder).rglob("vlm_tamp_pddl_log.jsonl"):
        for line in log.open(errors="ignore"):
            if "api_response" not in line:
                continue
            try:
                event = ast.literal_eval(line)
            except (ValueError, SyntaxError):
                continue
            api = event.get("api_response")
            if isinstance(api, dict) and api.get("response_id"):
                kinds[api["response_id"]] = event.get("event")
    return kinds


def main():
    rows = json.loads((BATCH / "baseline_results.json").read_text())
    tokens = defaultdict(lambda: defaultdict(float))  # planner -> type -> sum over runs
    dollars = defaultdict(lambda: defaultdict(float))
    runs = defaultdict(int)
    per_call = defaultdict(lambda: [0, 0, 0])  # (planner, kind) -> [calls, reasoning, visible]
    for r in rows:
        p = r["id"].split("/")[0]
        metrics = json.loads(Path(r["source_run_json"]).read_text()).get("metrics") or {}
        report = metrics.get("model_cost_report")
        runs[p] += 1
        if not report or not Path(report).exists():
            continue
        kinds = call_kinds(r["run_folder"]) if p == "vlm-tamp" else {}
        for call in json.loads(Path(report).read_text()).get("calls") or []:
            usage = call.get("usage") or {}
            if not usage:
                continue
            rates = (call.get("billing") or {}).get("rates_usd_per_million") or {}
            prompt = usage.get("prompt_tokens") or 0
            details = usage.get("prompt_tokens_details") or {}
            read = details.get("cached_tokens") or 0
            write = details.get("cache_write_tokens") or 0
            out = usage.get("completion_tokens") or 0
            reason = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
            parts = {"fresh_input": prompt - read - write, "cache_write": write, "cache_read": read,
                     "reasoning": reason, "visible": out - reason}
            price = {"fresh_input": rates.get("input", 0), "cache_write": rates.get("cache_write", 0),
                     "cache_read": rates.get("cached", 0), "reasoning": rates.get("output", 0),
                     "visible": rates.get("output", 0)}
            for k, v in parts.items():
                tokens[p][k] += v
                dollars[p][k] += v * price[k] / 1e6
            kind = {"vlm_english_subgoals": "VLM-TAMP\nTurn 1", "vlm_predicate_subgoals": "VLM-TAMP\nTurn 2"}.get(
                kinds.get(call.get("response_id")), "VLM-TAMP\nother") if p == "vlm-tamp" else dict(PLANNERS)[p]
            pc = per_call[kind]
            pc[0] += 1
            pc[1] += reason
            pc[2] += out - reason

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9.5,
                         "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 3.3), gridspec_kw=dict(width_ratios=[1, 1, 1.35]))

    def stacked(ax, values, keys, labels, scale, fmt, unit, title):
        for i, label in enumerate(labels):
            bottom = 0
            for k, _, color in TYPES:
                if k not in keys:
                    continue
                v = values[i].get(k, 0) * scale
                if v > 0:
                    ax.bar(i, v, bottom=bottom, width=.62, color=color, edgecolor="white", linewidth=1, zorder=3)
                bottom += v
            ax.text(i, bottom * 1.02, fmt(bottom), ha="center", va="bottom", fontsize=7.5, color=INK)
        ax.set_xticks(range(len(labels)), labels)
        ax.set_title(title, color="#0f172a")
        ax.set_ylabel(unit, color="#475569", labelpad=2)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.08)
        ax.grid(axis="y", color="#e2e8f0", linewidth=.8, zorder=0)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        for side in ["left", "bottom"]:
            ax.spines[side].set_color("#cbd5e1")
        ax.tick_params(axis="both", length=0, pad=4, colors="#334155")

    names = ["ReAct", "VLM-\nTAMP", "TRU-\nPOMDP"]
    all_keys = [k for k, _, _ in TYPES]
    stacked(axes[0], [{k: tokens[p][k] / runs[p] for k in all_keys} for p, _ in PLANNERS], all_keys, names,
            1e-3, lambda v: f"{v:.1f}k", "thousand tokens", "Tokens per run")
    stacked(axes[1], [{k: dollars[p][k] / runs[p] for k in all_keys} for p, _ in PLANNERS], all_keys, names,
            1, lambda v: f"${v:.3f}", "$", "LLM cost per run")
    kinds = ["ReAct", "VLM-TAMP\nTurn 1", "VLM-TAMP\nTurn 2", "TRU-POMDP"]
    shown = ["ReAct", "Turn 1", "Turn 2", "TRU-\nPOMDP"]
    stacked(axes[2], [{"reasoning": per_call[k][1] / per_call[k][0], "visible": per_call[k][2] / per_call[k][0]}
                      for k in kinds], ["reasoning", "visible"], shown, 1e-3, lambda v: f"{v:.2f}k",
            "thousand tokens", "Output tokens per LLM call")
    # One group label under VLM-TAMP's two call types.
    axes[2].annotate("VLM-TAMP", xy=(1.5, 0), xycoords=("data", "axes fraction"), xytext=(0, -24),
                     textcoords="offset points", ha="center", va="top", fontsize=8, color="#334155")
    axes[2].annotate("", xy=(.75, 0), xycoords=("data", "axes fraction"), xytext=(2.25, 0),
                     textcoords=("data", "axes fraction"), arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=.8,
                     shrinkA=0, shrinkB=0), annotation_clip=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in TYPES]
    fig.legend(handles, [n for _, n, _ in TYPES], loc="upper center", bbox_to_anchor=(.5, 1.0), ncol=5,
               frameon=False, fontsize=8, handlelength=1.1, columnspacing=1.2)
    calls = {k: per_call[k][0] for k in kinds}
    fig.text(.01, .012, "Means over all runs (450 per baseline). LLM calls: "
             + ", ".join(f"{k.replace(chr(10), ' ')} {v:,}" for k, v in calls.items()) + ".\n"
             "VLM-TAMP Turn 1: English subgoals from images; Turn 2: translation to predicates. "
             "ReAct's API reports no cache writes,\nso its uncached input counts as fresh input.",
             fontsize=6.8, color="#64748b")
    fig.tight_layout(rect=(0, .15, 1, .9), w_pad=1.0)
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(OUT / f"{NAME}.{ext}", dpi=600 if ext == "png" else None, facecolor="white")
    plt.close(fig)

    with (OUT / "token_breakdown.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scope", "who", "type", "tokens_mean", "usd_mean", "calls"])
        for p, label in PLANNERS:
            for k, _, _ in TYPES:
                w.writerow(["per_run", label, k, tokens[p][k] / runs[p], dollars[p][k] / runs[p], ""])
        for k in kinds:
            n, rs, vis = per_call[k]
            w.writerow(["per_call", k.replace("\n", " "), "reasoning", rs / n, "", n])
            w.writerow(["per_call", k.replace("\n", " "), "visible", vis / n, "", n])
    print(f"Saved {NAME}.png/pdf/svg and token_breakdown.csv to {OUT}")


if __name__ == "__main__":
    main()
