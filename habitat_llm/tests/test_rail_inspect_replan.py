#!/usr/bin/env python3
# Tests for RailPlanner's plan_config.replan_after_inspect: replan after the VLM's own opened-door/opened-drawer
# subgoal when opening showed new objects or ended the branch. No sim, GPU or API.

from types import SimpleNamespace

from habitat_llm.rail_planner import RailPlanner

OK = "Successful execution!"
OPEN = ("Open", "fridge_0", None)


class _Graph:
    def __init__(self, names):
        self.names = list(names)

    def get_all_objects(self):
        return [SimpleNamespace(name=n) for n in self.names]


def _rail(subgoals):
    p = RailPlanner.__new__(RailPlanner)
    p.replan_after_inspect = True
    p._inspect_known, p._inspect_replan_target = None, None
    p.is_done, p._mode = False, "interact"
    p.branches, p.branch_idx, p.subgoal_idx = [list(subgoals)], 0, 0
    p.last_high_level_actions = {}
    p.events = []
    p._log_event = p.events.append
    p._trace_append = lambda *a, **k: None
    return p


def _run_open(p, graph, revealed=(), subgoal_done=True, response=OK):
    """Simulate the Open of the current subgoal: one tick that issues it, one tick where it finishes."""
    sg_before = (p.branch_idx, p.subgoal_idx, list(p._active_subgoals))
    p.last_high_level_actions = {0: OPEN}  # the base just issued the Open
    p._note_inspect(None, {}, sg_before, graph, 0)
    graph.names += list(revealed)  # perception adds what is inside when the door opens
    sg_before = (p.branch_idx, p.subgoal_idx, list(p._active_subgoals))
    p.last_high_level_actions = {}  # the base clears it once the skill finishes
    if subgoal_done:
        p.subgoal_idx += 1
    p._note_inspect(OPEN, {"responses": {0: response}}, sg_before, graph, 0)


def test_last_open_subgoal_replans_even_without_new_objects():
    p = _rail(["opened-door(fridge_0)"])
    _run_open(p, _Graph(["apple_0"]))
    assert p._inspect_replan_target == "fridge_0"
    assert p.events[-1]["branch_finished"] and p.events[-1]["new_objects"] == []


def test_open_subgoal_that_reveals_objects_replans_mid_branch():
    p = _rail(["opened-door(fridge_0)", "closed-door(fridge_0)"])
    _run_open(p, _Graph(["apple_0"]), revealed=["jug_0"])
    assert p._inspect_replan_target == "fridge_0"
    assert p.events[-1]["new_objects"] == ["jug_0"] and not p.events[-1]["branch_finished"]


def test_open_subgoal_with_nothing_new_mid_branch_keeps_the_plan():
    p = _rail(["opened-door(fridge_0)", "picked(apple_0)"])
    _run_open(p, _Graph(["apple_0"]))
    assert p._inspect_replan_target is None and p.events[-1]["fired"] is False


def test_open_inside_another_subgoal_never_replans():
    # in(apple_0, fridge_0) expands to Navigate, Open, Place: the Open finishes but the subgoal does not.
    p = _rail(["in(apple_0, fridge_0)"])
    _run_open(p, _Graph(["apple_0"]), revealed=["jug_0"], subgoal_done=False)
    assert p._inspect_replan_target is None and p.events == []
    # Even when an expander's Open ends a non-open subgoal, it is not an inspection.
    p = _rail(["picked(jug_0)"])
    _run_open(p, _Graph(["apple_0"]), revealed=["jug_0"])
    assert p._inspect_replan_target is None and p.events == []


def test_failed_open_does_not_replan():
    p = _rail(["opened-door(fridge_0)"])
    _run_open(p, _Graph([]), response="Unexpected failure! The fridge is too far.", subgoal_done=False)
    assert p._inspect_replan_target is None and p.events == []


def test_pending_inspect_replan_is_consumed_with_its_target(monkeypatch):
    p = _rail(["opened-door(fridge_0)"])
    p._agents, p.two_phase = [], False
    p._replan_pending = p._end_replan_pending = p._task_advance_pending = False
    p._inspect_replan_target = "fridge_0"
    p._omap_observe = lambda *a: None
    p._vprint_header = lambda *a, **k: None
    p._trigger_snapshot = lambda wg, uid: None
    p._planner_info = lambda uid, **kw: dict(kw)
    calls = []
    p._observe_and_continue = lambda instr, obs, wg, reason, target=None: calls.append((reason, target))
    _, info, done = p.get_next_action("task", {}, {0: _Graph([])})
    assert calls == [("opened_furniture", "fridge_0")]
    assert p._inspect_replan_target is None and info["replanned"] == {0: True} and not done
