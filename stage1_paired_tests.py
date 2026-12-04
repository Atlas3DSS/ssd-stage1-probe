#!/usr/bin/env python3
"""Paired comparisons on the 128 shared evaluation questions of the SSD Stage 1 probe, from each run's eval_rollouts.jsonl.

Exact two-sided McNemar test on the discordant questions. Also counts replies that never closed their answer tag,
since a reply cut at the 1,024-token limit scores 0 whatever it was heading for. Writes stage1_paired_tests.json.
Usage: stage1_paired_tests.py [OUT_DIR]
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "vast_out_v3" / "out"


def rows(arm: str, step: int) -> list[dict]:
    r = [json.loads(line) for line in (OUT / arm / "eval_rollouts.jsonl").read_text().splitlines() if line.strip()]
    r = sorted((x for x in r if x["step"] == step), key=lambda x: x["idx"])
    assert len(r) == 128, (arm, step, len(r))
    return r


def right(r: list[dict]) -> int:
    return sum(1 for x in r if x["score"] >= 0.5)


def mcnemar(a: list[dict], b: list[dict]) -> dict:
    assert [x["question"] for x in a] == [x["question"] for x in b]
    only_a = sum(1 for x, y in zip(a, b) if x["score"] >= 0.5 > y["score"])
    only_b = sum(1 for x, y in zip(a, b) if y["score"] >= 0.5 > x["score"])
    n, k = only_a + only_b, min(only_a, only_b)
    p = min(1.0, sum(math.comb(n, i) for i in range(k + 1)) / 2 ** (n - 1)) if n else 1.0
    return {"only_first_right": only_a, "only_second_right": only_b, "exact_two_sided_p": round(p, 4)}


E = {"ssd_step12": rows("partA_ssd", 12), "ssd_step24": rows("partA_ssd", 24),
     "onpolicy_step12": rows("partA_onpolicy", 12), "onpolicy_step24": rows("partA_onpolicy", 24),
     "untrained_onpolicy_step1": rows("smoke_onpolicy", 1), "untrained_onpolicy_step2": rows("smoke_onpolicy", 2),
     "untrained_ssd_step2": rows("smoke_ssd", 2)}
PAIRS = [("ssd_step24", "onpolicy_step24"), ("ssd_step12", "onpolicy_step12"), ("ssd_step24", "untrained_ssd_step2"),
         ("onpolicy_step24", "untrained_onpolicy_step1"), ("untrained_onpolicy_step1", "untrained_onpolicy_step2"),
         ("untrained_onpolicy_step1", "untrained_ssd_step2"), ("ssd_step12", "ssd_step24"), ("onpolicy_step12", "onpolicy_step24")]
res = {"schema": "ssd1374-stage1-paired-tests/v1", "n_questions": 128, "out_dir": str(OUT),
       "correct": {k: right(v) for k, v in E.items()},
       "replies_without_closing_answer_tag": {k: sum(1 for x in v if "</answer>" not in x["response"]) for k, v in E.items()},
       "identical_replies_untrained_onpolicy_step1_vs_step2": sum(
           1 for x, y in zip(E["untrained_onpolicy_step1"], E["untrained_onpolicy_step2"]) if x["response"] == y["response"]),
       "pairs": {f"{a} vs {b}": mcnemar(E[a], E[b]) for a, b in PAIRS}}
(HERE / "stage1_paired_tests.json").write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps(res, indent=1))
