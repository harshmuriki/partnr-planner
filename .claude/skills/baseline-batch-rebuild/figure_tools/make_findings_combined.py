# Batch-agnostic combined failure + inefficiency heat grid (paper order ReAct, VLM-TAMP, TRU-POMDP), in the gold
# ramp of the CoRL workshop paper's figures. Reads BATCH_DIR / FIG_DIR from the environment; run after the
# findings stage of rebuild_batch.sh.
"""Figure 14: rule-based failure and inefficiency findings in one grid.

Cells are % of all runs per baseline (n=450). A failure finding counts only on an unsuccessful run; an
inefficiency finding counts on any run; findings can overlap. Rows where every baseline is below MIN_PCT are
left out (listed in the caption file). Same cell layout and gold ramp as the paper's figures 09/10.

Writes 14_findings_heatmap.{png,pdf,svg}, 14_findings_heatmap.caption.txt and findings_combined.csv into FIG_DIR.
"""
import collections
import csv
import json
import os
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

BATCH = Path(os.environ["BATCH_DIR"])
OUT = Path(os.environ["FIG_DIR"])
NAME = "14_findings_heatmap"
MIN_PCT = 4.0  # drop a finding when all baselines are below this
COLUMNS = [("react", "ReAct"), ("vlm-tamp", "VLM-TAMP"), ("tru-pomdp", "TRU-POMDP")]
SECTIONS = [
    ("failure", "Failures", ["object_not_placed", "missing_action", "placement_error", "object_not_found",
                             "insufficient_planning", "no_hypotheses", "wrong_object", "wrong_order",
                             "failure_to_stop"]),
    ("inefficiency", "Inefficiencies", ["unnecessary_actions", "precondition_error", "repeated_actions",
                                        "failure_to_stop", "hallucinated_object"]),
]
# Gold ramp of the CoRL workshop paper (cream -> olive gold) on a fixed 0-100% scale; the same stops as
# results/all_baselines_5reps_vlmtamp_t4basket_20261030/paper_figures_20261030/make_findings_heatmaps.py.
CMAP = LinearSegmentedColormap.from_list("cells", [(0, "#faf8f1"), (0.08, "#f2eedc"), (0.18, "#e7dfc4"),
                                                   (0.26, "#d9cca3"), (0.36, "#9a8a4f"), (1, "#4f4520")])
INK, MUTED, EDGE, RULE = "#111827", "#64748b", "#e3dccb", "#cbd5e1"
DISPLAY = {"placement_error": "Incorrect Placement"}  # display names; data keys are unchanged
WRAPPED = {"insufficient_planning", "unnecessary_actions", "hallucinated_object"}


def luminance(rgba):
    r, g, b = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgba[:3])
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def title_case(label):
    text = DISPLAY.get(label) or label.replace("_", " ").title()
    return "\n".join(textwrap.wrap(text, 13)) if label in WRAPPED else text


def load():
    rows = json.loads((BATCH / "baseline_results.json").read_text())
    findings = list(csv.DictReader((BATCH / "uncertainty_classifier/source/findings.csv").open()))
    planner = lambda run_id: run_id.split("/", 1)[0]  # noqa: E731
    keys = {k for k, _ in COLUMNS}
    rows = [r for r in rows if planner(r["id"]) in keys]
    runs = {k: {r["id"] for r in rows if planner(r["id"]) == k} for k in keys}
    failed = {k: {r["id"] for r in rows if planner(r["id"]) == k and r.get("task_state_success") != 1} for k in keys}
    hits = collections.defaultdict(set)
    for f in findings:
        if planner(f["run_id"]) in keys:
            hits[(f["category"], f["label"])].add(f["run_id"])
    return runs, failed, hits


def main():
    runs, failed, hits = load()
    table, dropped = [], []  # table: (category, section title, [(label, [values])])
    for cat, title, labels in SECTIONS:
        counted = failed if cat == "failure" else runs
        kept = []
        for lab in labels:
            vals = [100 * len(hits[(cat, lab)] & counted[k]) / len(runs[k]) for k, _ in COLUMNS]
            (kept if max(vals) >= MIN_PCT else dropped).append((lab, vals) if max(vals) >= MIN_PCT else (cat, lab, vals))
        table.append((cat, title, kept))

    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})
    ncol = len(COLUMNS)
    label_w, cell_w, cell_h, gap, top_h, right, sec_h = 3.55, 2.15, 0.72, 0.05, 0.05, 0.2, 0.5
    name_y, sub_y = 0.32, 0.58  # compact header: names and n / failed sit just above the first section
    head_h = sub_y + 0.3 * 2
    overlap = 0.42  # the first section heading sits beside the n / failed lines, so the header hugs the grid
    nrows = sum(len(kept) for _, _, kept in table)
    W = label_w + ncol * cell_w + right
    H = top_h + head_h - overlap + len(table) * sec_h + nrows * cell_h + 0.1
    fig = plt.figure(figsize=(W * 0.62, H * 0.62))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")

    y = top_h
    ax.text(0.15, y + name_y, "Finding", ha="left", va="center", fontsize=15, fontweight="bold", color=INK)
    for j, (key, header) in enumerate(COLUMNS):
        cx = label_w + (j + 0.5) * cell_w
        ax.text(cx, y + name_y, header, ha="center", va="center", fontsize=12.5, fontweight="bold", color=INK)
        ax.text(cx, y + sub_y, f"n={len(runs[key])}\n{len(failed[key])} failed", ha="center", va="top",
                fontsize=12, color=INK, linespacing=1.1)
    y += head_h - overlap
    for s, (cat, title, kept) in enumerate(table):
        # Section heading with a thin rule across the grid.
        ax.text(0.15, y + sec_h * .5, title, ha="left", va="center", fontsize=13, fontstyle="italic",
                fontweight="bold", color=MUTED)
        ax.plot([0.15, W - right], [y + sec_h * .97] * 2, color=RULE, linewidth=1)
        y += sec_h
        for label, row in kept:
            t = ax.text(0.15, y + cell_h / 2, title_case(label), ha="left", va="center", fontsize=12.5,
                        fontweight="bold", color=INK, linespacing=1.15)
            fig.canvas.draw()
            right_edge = ax.transData.inverted().transform((t.get_window_extent().x1, 0))[0]
            assert right_edge < label_w - 0.15, f"{label!r} overlaps the first column"
            for j, v in enumerate(row):
                x = label_w + j * cell_w
                ax.add_patch(FancyBboxPatch((x + gap, y + gap), cell_w - 2 * gap, cell_h - 2 * gap,
                                            boxstyle="round,pad=0,rounding_size=0.04", facecolor=CMAP(v / 100),
                                            edgecolor=EDGE, linewidth=0.8))
                ax.text(x + cell_w / 2, y + cell_h / 2, f"{v:.1f}%", ha="center", va="center", fontsize=14.5,
                        fontweight="bold", color="white" if luminance(CMAP(v / 100)) < 0.4 else INK)
            y += cell_h
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(OUT / f"{NAME}.{ext}", dpi=400, facecolor="white")
    plt.close(fig)

    dropped_txt = "; ".join(f"{title_case(lab).replace(chr(10), ' ')} ({cat}: " +
                            ", ".join(f"{h} {v:.1f}%" for (_, h), v in zip(COLUMNS, vals)) + ")"
                            for cat, lab, vals in dropped)
    (OUT / f"{NAME}.caption.txt").write_text(
        "Rule-based failure and inefficiency findings, as a percentage of all evaluated episodes per baseline "
        f"(n={len(runs['react'])}). Failure findings count only on unsuccessful episodes (failed counts under n); "
        "inefficiency findings count on all episodes. Findings may overlap, so a column does not sum to its failure "
        f"rate. Findings below {MIN_PCT:g}% for every baseline are omitted: {dropped_txt}.\n")
    with (OUT / "findings_combined.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["category", "label", "shown"] + [h for _, h in COLUMNS])
        for cat, _, kept in table:
            for lab, vals in kept:
                w.writerow([cat, lab, "yes"] + [f"{v:.1f}" for v in vals])
        for cat, lab, vals in dropped:
            w.writerow([cat, lab, "no"] + [f"{v:.1f}" for v in vals])
    print(f"Saved {NAME}.png/pdf/svg; dropped (<{MIN_PCT:g}% everywhere): {[(c, l) for c, l, _ in dropped]}")


if __name__ == "__main__":
    main()
