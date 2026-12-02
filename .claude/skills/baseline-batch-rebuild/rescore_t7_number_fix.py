#!/usr/bin/env python3
"""Rescore T7 runs of a baseline batch for the set_predicate number>1 evaluator bug (fixed in
habitat_llm/agent/env/evaluation/predicate_wrappers.py).

Bug: is_inside([toy_truck, stuffed_toy], [wardrobe_2], number=2, is_same_receptacle=True) returned the result of
the last object checked when fewer than 2 matched, so it was True whenever the stuffed toy (listed last) was inside,
whether or not the truck was. The agents never saw the evaluator (success_measure=zero, no planner reads it), so
the trajectories are valid; only the scores are wrong, and they can be recomputed from the evaluator's own state:

  buggy p0 (number=2)                      == stuffed toy inside wardrobe_2
  unrolled copy (number=1) names the truck == truck inside wardrobe_2   (truck is checked first)
  corrected p0                              = both

per evaluator record. Then the TerminalSatisfactionConstraint row, proposition_satisfied_at[0] (first record where
corrected p0 holds, at checkpoint granularity), task_percent_complete and task_state_success are recomputed the way
evaluation_functions.compute_percent_complete does. Every record is first recomputed WITHOUT the correction and must
reproduce the stored values (checks the recomputation itself).

Rewrites, per T7 run whose numbers change: dataset/evaluation-checkpoints.jsonl, dataset/evaluation-checkpoint.json,
dataset/evidence-*.jsonl, run.json metrics, and the attempt summary.json job metrics. Files are replaced (new inode),
never edited in place, so hardlinked originals in other batches are untouched. Usage: rescore_t7_number_fix.py <batch>
[--dry-run]
"""
import json
import os
import sys
from pathlib import Path

TRUCK, STUFFED = "FIRE_ENGINE_:0000", "b3e8be210978ec373be6eb5fcffec36c6a9712e6_:0000"


def indices(props):
    pair = [i for i, p in enumerate(props) if p["function_name"] == "is_inside"
            and p["args"]["object_handles"] == [TRUCK, STUFFED]]
    full = [i for i in pair if props[i]["args"]["number"] == 2]
    copy = [i for i in pair if props[i]["args"]["number"] == 1]
    assert len(full) == 1 and len(copy) == 1, pair
    return full[0], copy[0]


def recompute(es, sat0, value0):
    """Percent complete / success / terminal row for evaluator state es with p0 forced to value0 / sat0."""
    t = es["auto_eval_proposition_tracker"]
    sat = list(t["proposition_satisfied_at"])
    final = [s["is_satisfied"] for s in t["last_state"]]
    i0, _ = indices(t["propositions"])
    sat[i0], final[i0] = sat0, value0
    rows = [list(r) for r in es["task_constraint_validation"]]
    kinds = t["constraints"]
    assert len(rows) == len(kinds) == 2 and kinds[0].startswith("TemporalConstraint(dag_edges=[]") \
        and kinds[1].startswith("TerminalSatisfactionConstraint"), kinds
    rows[1] = [final[i] if sat[i] != -1 else True for i in range(len(sat))]
    met = [sat[i] != -1 and all(r[i] for r in rows) for i in range(len(sat))]
    pc = sum(met) / len(met)
    return sat, final, rows, pc, float(pc == 1.0)


def fix_timeline(records):
    """records: evaluator_only_state dicts in time order (each with a sim step). Returns new (pc, success) of the
    last one; mutates the records."""
    first_true = -1
    out = None
    for step, es in records:
        t = es["auto_eval_proposition_tracker"]
        i0, ic = indices(t["propositions"])
        ls = t["last_state"]
        # Self-check: recomputing with the stored (buggy) p0 reproduces the stored numbers.
        _, _, rows, pc, ok = recompute(es, t["proposition_satisfied_at"][i0], ls[i0]["is_satisfied"])
        assert rows == es["task_constraint_validation"] and abs(pc - es["task_percent_complete"]) < 1e-9 \
            and ok == es["task_state_success"], (step, pc, es["task_percent_complete"])
        truck = ls[ic]["is_satisfied"] and ls[ic]["info"].get("object_handles") == TRUCK
        value = bool(ls[i0]["is_satisfied"] and truck)
        if value and first_true == -1:
            first_true = step
        sat, _, rows, pc, ok = recompute(es, first_true, value)
        t["proposition_satisfied_at"][i0] = first_true
        if not value:
            ls[i0] = {"is_satisfied": False, "info": {"object_handles": "", "receptacle_handles": ""}}
        es["task_constraint_validation"] = rows
        es["task_percent_complete"], es["task_state_success"] = pc, ok
        out = (pc, ok)
    return out


def replace(path, text, batch, dry):
    path = Path(path)
    assert batch in path.resolve().parents, path
    if dry:
        return
    tmp = path.with_name(path.name + ".rescore_tmp")
    tmp.write_text(text)
    os.replace(tmp, path)  # new inode: the hardlinked original keeps its content


def jsonl_records(path):
    lines = path.read_text().splitlines()
    return lines, [json.loads(line) if line.strip() else None for line in lines]


def main():
    batch = Path(sys.argv[1]).resolve()
    dry = "--dry-run" in sys.argv
    log, skipped = [], []
    for summary in sorted(batch.glob("*/T7-*/repeat_*/attempt_*/summary.json")):
        jobs = json.loads(summary.read_text())
        changed_summary = False
        for job in jobs["jobs"]:
            run = summary.parent / "runs" / job["run_id"]
            if not (run / "run.json").exists():
                continue
            ds = run / "dataset"
            run_json = json.loads((run / "run.json").read_text())
            if not run_json.get("metrics") or not (run / "dataset" / "evaluation-checkpoint.json").exists():
                skipped.append((str(run.relative_to(batch)), job.get("status")))
                continue
            old = (run_json["metrics"]["task_percent_complete"], run_json["metrics"]["task_state_success"])
            result = {}
            # Timelines: checkpoints (one record per checkpoint) and evidence (boundary + terminal records).
            ck_lines, ck = jsonl_records(ds / "evaluation-checkpoints.jsonl")
            result["checkpoints"] = fix_timeline([(r["sim_step_count"], r["evaluator_only_state"]) for r in ck if r])
            final = json.loads((ds / "evaluation-checkpoint.json").read_text())
            # The final checkpoint is newer than the last jsonl record: replay the history before it so
            # first_true carries over.
            hist2 = [(r["sim_step_count"], r["evaluator_only_state"]) for r in [json.loads(x) for x in ck_lines if x.strip()]
                     if r["sim_step_count"] < final["sim_step_count"]] + [(final["sim_step_count"], final["evaluator_only_state"])]
            result["final"] = fix_timeline(hist2)
            ev_path = next(ds.glob("evidence-*.jsonl"))
            ev_lines, ev = jsonl_records(ev_path)
            ev_eval = [(i, r) for i, r in enumerate(ev) if r and "evaluator_only_state" in r]
            result["evidence"] = fix_timeline([(r.get("sim_step_count", i), r["evaluator_only_state"]) for i, r in ev_eval])
            new = result["final"]
            if ev_eval and ev_eval[-1][1]["event"] == "terminal":
                assert result["evidence"] == new, (run, result)
            else:  # killed run (timeout): no terminal record; the dashboard then reads run.json metrics
                print("no terminal evidence record:", run.relative_to(batch), job.get("status"), result)
            assert abs(old[0] - json.loads((ds / "evaluation-checkpoint.json").read_text())
                       ["evaluator_only_state"]["task_percent_complete"]) < 1e-9
            if abs(new[0] - old[0]) < 1e-9 and new[1] == old[1]:
                continue
            log.append(dict(run=str(run.relative_to(batch)), old_completion=old[0], old_success=old[1],
                            new_completion=new[0], new_success=new[1]))
            replace(ds / "evaluation-checkpoints.jsonl", "\n".join(json.dumps(r) if r else "" for r in ck) + "\n", batch, dry)
            replace(ds / "evaluation-checkpoint.json", json.dumps(final), batch, dry)
            replace(ev_path, "\n".join(json.dumps(r) if r else "" for r in ev) + "\n", batch, dry)
            note = "rescored offline for the set_predicate number>1 evaluator fix (rescore_t7_number_fix.py)"
            for metrics in (run_json["metrics"], job["metrics"]):
                metrics["task_percent_complete"], metrics["task_state_success"] = new
                metrics["rescore_note"] = note
            replace(run / "run.json", json.dumps(run_json, indent=2), batch, dry)
            changed_summary = True
        if changed_summary:
            replace(summary, json.dumps(jobs, indent=2), batch, dry)
    print(f"skipped {len(skipped)} runs without metrics or checkpoint (superseded attempts):",
          sorted({status for _, status in skipped}))
    for entry in log:
        print(entry)
    print(f"{len(log)} runs rescored{' (dry run, nothing written)' if dry else ''}")
    if not dry:
        (batch / "rescore_t7_number_fix.json").write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
