#!/usr/bin/env python3
"""SimBasedPredicates.set_predicate with number > 1 (no simulator needed).

Regression test: when fewer than `number` entities satisfied the predicate, set_predicate used to return the
result of the LAST pair it checked, so is_inside([a, b], [r], number=2) was True whenever only b (the last
listed object) was inside r. Baseline_evaluation_v3 T7's toy goal (truck + stuffed toy in wardrobe_2) hit this.
"""
import pytest

from habitat_llm.agent.env.evaluation.predicate_wrappers import (
    PropositionResult,
    SimBasedPredicates,
)


def _inside(satisfied_pairs):
    def predicate(sim, objs, recs=None, number=1, **kwargs):
        rec = recs[0] if recs else None
        return PropositionResult((objs[0], rec) in satisfied_pairs, {"object_handles": objs[0]})

    return predicate


@pytest.mark.parametrize("same_receptacle", [True, False])
@pytest.mark.parametrize(
    "inside, expected",
    [
        (set(), False),
        ({"a"}, False),
        ({"b"}, False),  # used to return True: b is checked last
        ({"a", "b"}, True),
    ],
)
def test_number_two_needs_both(inside, expected, same_receptacle):
    pairs = {(o, "r") for o in inside}
    res = SimBasedPredicates.set_predicate(
        _inside(pairs), None, ["a", "b"], ["r"], number=2, is_same_entity_b=same_receptacle
    )
    assert res.is_satisfied is expected


def test_same_receptacle_split_across_receptacles_is_false():
    # One object in each receptacle: 2 matches overall, but never 2 in the same receptacle.
    pairs = {("a", "r1"), ("b", "r2")}
    res = SimBasedPredicates.set_predicate(
        _inside(pairs), None, ["a", "b"], ["r1", "r2"], number=2, is_same_entity_b=True
    )
    assert not res.is_satisfied
    res = SimBasedPredicates.set_predicate(
        _inside(pairs), None, ["a", "b"], ["r1", "r2"], number=2, is_same_entity_b=False
    )
    assert res.is_satisfied


@pytest.mark.parametrize("inside", [{"a"}, {"b"}])
def test_number_one_any_object(inside):
    pairs = {(o, "r") for o in inside}
    res = SimBasedPredicates.set_predicate(_inside(pairs), None, ["a", "b"], ["r"], number=1)
    assert res.is_satisfied
