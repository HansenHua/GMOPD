"""Appendix C.3. Inputs are official per-domain scores, all on the same scale."""

from __future__ import annotations

import math


def recovery(student, initial, reference, tail=0.25):
    if (
        not 0 < tail <= 1
        or not student
        or student.keys() != initial.keys()
        or student.keys() != reference.keys()
    ):
        raise ValueError("need matching domains and a tail fraction in (0, 1]")
    values = {}
    for domain, score in student.items():
        gain = reference[domain] - initial[domain]
        if gain == 0:
            raise ValueError(f"undefined recovery for {domain}: zero reference gain")
        values[domain] = (score - initial[domain]) / gain
        if not math.isfinite(values[domain]):
            raise ValueError(f"non-finite recovery for {domain}")
    ordered = sorted(values.values())
    k = math.ceil(tail * len(ordered))
    return {
        "domains": values,
        "macro": sum(ordered) / len(ordered),
        "worst": ordered[0],
        "lower_tail": sum(ordered[:k]) / k,
        "tail_count": k,
    }


def evaluate(scores, tail=0.25):
    before = scores["student"]
    result = {
        key: recovery(before, scores["initial"], scores[ref], tail)
        for key, ref in (("RecT", "teacher"), ("RecOPD", "route_opd"))
    }
    if "after" in scores:
        interference = {}
        for source, after in scores["after"].items():
            if source not in before:
                raise ValueError(f"unrecognized update domain {source}")
            interference[source] = {d: after[d] - value for d, value in before.items() if d != source}
        result["interference"] = interference
    return result
