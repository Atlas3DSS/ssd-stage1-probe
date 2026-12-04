#!/usr/bin/env python3
"""Summarise the SSD Stage 1 probe from the copied-back run folder. Usage: summarize_stage1.py [OUT_DIR]

Reads only files the upstream trainers and part_b_inflection.py wrote; anything absent is reported as missing,
never filled in. Writes stage1_summary.json beside this script and prints the same content as text.
"""
import json
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "vast_out_v3" / "out"


def jsonl(p):
    if not p.exists():
        return None
    rows = []
    for line in p.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # torn last line from a killed job
    return rows


def load(p):
    return json.loads(p.read_text()) if p.exists() and p.read_text().strip() else None


def arm(name, prefix="partA"):
    d = OUT / f"{prefix}_{name}"
    m, ev = jsonl(d / "run_metrics.jsonl"), jsonl(d / "eval_online.jsonl")
    res = {"dir_exists": d.exists(), "run_metrics_rows": len(m) if m is not None else None, "evals": []}
    if m:
        last = m[-1]
        ratios = [r["student_ratio"] for r in m if r.get("student_ratio") is not None]
        res.update(
            last_step=last["step"], supervised_tokens=last["cum_tokens"], wall_s=last["cum_wall_s"],
            gpu_hours=last["cum_gpu_hours"], n_gpu=last["n_gpu"],
            mean_completion_len=st.mean(r["mean_completion_len"] for r in m if r.get("mean_completion_len") is not None)
            if any(r.get("mean_completion_len") is not None for r in m) else None,
            # Unweighted mean over logged steps of the trainer's own per-step student share.
            teacher_takeover_fraction=(1 - st.mean(ratios)) if ratios else None,
            teacher_takeover_first_last=[1 - ratios[0], 1 - ratios[-1]] if ratios else None,
            final_loss=last.get("loss"), final_learning_rate=last.get("learning_rate"),
        )
    for e in ev or []:
        p = e.get("prefix")
        n = e.get(f"{p}/n_total")
        mean = e.get(f"{p}/mean_score")
        res["evals"].append({"step": e.get("step"), "prefix": p, "n": n, "mean_score": mean,
                             "correct": round(mean * n) if mean is not None and n else None})
    return res


def main():
    s = {"schema": "ssd1374-stage1-summary/v1", "out_dir": str(OUT),
         "repo_commit": (OUT / "repo_commit.txt").read_text().strip() if (OUT / "repo_commit.txt").exists() else None,
         "gpus": (OUT / "gpus.txt").read_text().strip().splitlines() if (OUT / "gpus.txt").exists() else None,
         "phases": (OUT / "phases.log").read_text().strip().splitlines() if (OUT / "phases.log").exists() else None,
         "pick": load(OUT / "pick.json"),
         "eval_subset": {k: v for k, v in (load(OUT / "eval_subset.json") or {}).items() if k != "indices"} or None,
         "part_a": {"ssd": arm("ssd"), "onpolicy": arm("onpolicy")},
         # Two-step smoke runs: step 1 is at learning rate 0, so their evaluations are the untrained baseline.
         "smoke": {"ssd": arm("ssd", "smoke"), "onpolicy": arm("onpolicy", "smoke")},
         "spend": [load(HERE / "spend_attempt1_actual.json"), load(HERE / "spend_v2.json"), load(HERE / "spend_v3.json")]}
    b = load(OUT / "part_b" / "part_b_summary.json")
    if b:
        s["part_b"] = {k: b[k] for k in ("model", "n_items", "max_new_tokens", "decoding", "context_kwargs", "seconds_total")}
        s["part_b"]["modes"] = {
            m: {"tokens": v["tokens"], "items_correct": v["items_correct"], "items": v["items"],
                "items_truncated": v["items_truncated_at_max_new"], "teacher_token_fraction": v["teacher_token_fraction"],
                "fraction_tokens_above_tau": v["fraction_tokens_above_tau"],
                "by_category": {c: {"n": x["n"], "share_of_tokens": x["n"] / max(v["tokens"], 1),
                                    **{k: x[k] / max(x["n"], 1) for k in x if ">" in k},
                                    **{"mean_" + k[4:]: x[k] / max(x["n"], 1) for k in x if k.startswith("sum_")}}
                                for c, x in v["by_category"].items()}}
            for m, v in b["modes"].items()}
    else:
        s["part_b"] = None
    (HERE / "stage1_summary.json").write_text(json.dumps(s, indent=2) + "\n")

    print("commit", s["repo_commit"], "| gpus", s["gpus"])
    print("pick", json.dumps(s["pick"]) if s["pick"] else "MISSING")
    for label, group in (("SMOKE", s["smoke"]), ("PART A", s["part_a"])):
      for name, a in group.items():
        print(f"\n{label} {name}:", "MISSING" if not a.get("run_metrics_rows") else
              f"steps={a['last_step']} tokens={a['supervised_tokens']:.0f} wall={a['wall_s']:.0f}s "
              f"gpu_h={a['gpu_hours']:.3f} takeover={a['teacher_takeover_fraction']} "
              f"mean_len={a['mean_completion_len']} loss={a['final_loss']}")
        for e in a["evals"]:
            print("   eval", e)
    if s["part_b"]:
        for m, v in s["part_b"]["modes"].items():
            print(f"\nPART B {m}: tokens={v['tokens']} correct={v['items_correct']}/{v['items']} "
                  f"truncated={v['items_truncated']} teacher_tokens={v['teacher_token_fraction']:.4f}")
            for d, f in v["fraction_tokens_above_tau"].items():
                print("   ", d, {t: round(x, 4) for t, x in f.items()})
            for c, x in sorted(v["by_category"].items(), key=lambda kv: -kv[1]["n"]):
                print(f"      {c:14s} n={x['n']:6d} share={x['share_of_tokens']:.3f} "
                      f"kl_ts>1={x.get('kl_ts>1.0', 0):.4f} kl_st>1={x.get('kl_st>1.0', 0):.4f} mean_kl_ts={x.get('mean_kl_ts', 0):.4f}")
    else:
        print("\nPART B: MISSING")
    print("\nspend", json.dumps(s["spend"]))


if __name__ == "__main__":
    main()
