# Speculative Self-Distillation (`arXiv:2611.12016`) — Stage 1 Screening Probe & Token-Divergence Measurement

## What We Cannot Say

- `certifies_zero_unknowns: false`.
- **No full-schedule replication or refutation:** Part A ran `24` of the schedule's `1,336` optimizer steps (`192` rollouts, still in cosine warm-up at `LR = 8.58e-6` of `5.0e-5`) on `1` seed (`42`) and a seeded `128`-question subset (`seed 1374`) of the `507` SciKnowEval Chemistry L3 held-out questions (`out/eval_subset.json`). This repository does not establish or refute full-schedule (`1,336`-step) accuracy, convergence, or compute scaling of `arXiv:2611.12016`.
- **No established accuracy separation between arms:** Step-24 counts (`44/128` SSD vs `33/128` on-policy, exact two-sided McNemar `p = 0.0801`) reversed at step 12 (`32` vs `35`, `p = 0.69`), and evaluation sampled at `temperature = 1.0`, where two baseline evaluations disagreed on `14/128` questions (`stage1_paired_tests.json`). Much of both arms' movement reflects finishing inside the `1,024`-token cap (`75–83/128` missing `</answer>` early vs `33` SSD and `51` on-policy at step 24).
- **Smoke baseline caveat:** Only `smoke_onpolicy` step 1 ran at `LR = 0.0`; `smoke_onpolicy` step 2 and `smoke_ssd` step 2 (`18/128`, the only `smoke_ssd` evaluation) executed one optimizer step at `LR = 3.73e-7` (`out/smoke_*/run_metrics.jsonl`).
- **Part B truncation and taxonomy limits:** The `320`-token greedy cap truncated `95/96` bare-student replies before the answer (`2` `final_answer` tokens on the student path; `out/part_b/part_b_summary.json`). Part B does not measure final-answer token divergence or unconstrained accuracy, and tests only a coarse surface split (`function_word`, `content_word`, `markup_punct`, `number`, `final_answer`) on untrained `Qwen/Qwen3-4B-Instruct-2507` (rev `cdbee75f`) in Chemistry L3.
- **Hardware, software, and arm limits:** Measurements are bound to `2× NVIDIA A100-SXM4-80GB` (driver `595.91.07`, CUDA `13.0`, PyTorch `2.13.0`, vLLM `0.31.0`, `ShayanTalaei/SpeculativeSelfDistillation` commit `cccf657b6e67fb6f9a7f5353bf8062cc2bd16892`), with no off-policy SFT arm, no other models or domains, and no KL thresholds beyond `{0.5, 1.0, 2.0}`.
- **In-repo verification limits:** Local scripts (`summarize_stage1.py`, `stage1_paired_tests.py`) re-aggregate `out/` logs only. Trained weights (`save_strategy: "no"`, `save_final_model: false`), the Part B generation script (`part_b_inflection.py`), remote driver logs, and cloud rental receipts (`stage1_summary.json` has `"spend": [null, null, null]`) are not published here; the `$3.66` cost in `STAGE1_REPORT.md` is self-reported and unverified by in-repo billing records.

## What We Can Falsify

| Falsifiable Claim | Binary Kill Condition | Status | Repo Evidence |
|---|---|---|---|
| At `24` steps (`kl_switch`, reverse KL `> 1.0`, seed `42`), SSD cuts supervised tokens by `40–70%` without exceeding on-policy wall time or GPU-hours. | Supervised-token reduction `< 40%`, or SSD wall time `>` on-policy wall time, or SSD GPU-hours `>` on-policy GPU-hours in `stage1_summary.json`. | `falsified` | `stage1_summary.json`: `-14.8%` tokens (`129,993` vs `152,501`), `+10.3%` wall time (`560.5 s` vs `508.2 s`), `2.2×` GPU-hours (`0.311` vs `0.141`). |
| At step `24` on the `128` shared held-out questions, SSD outperforms on-policy at exact two-sided McNemar `p < 0.05`. | Exact two-sided McNemar `p >= 0.05` on discordant step-24 outcomes in `stage1_paired_tests.json`. | `falsified` | `stage1_paired_tests.json`: `22` only SSD vs `11` only on-policy (`p = 0.0801`); reversed at step 12 (`32` vs `35`, `p = 0.69`). |
| On untrained greedy `320`-token student paths (`96` questions), numeric tokens exceed function words in share of `KL(teacher ‖ student) > 1.0`. | `number` share above `1.0` `<=` `function_word` share above `1.0` in `out/part_b/part_b_summary.json`. | `falsified` | `out/part_b/part_b_summary.json` (`student`): `number` `0.6%` (`16/2,512`) vs `function_word` `5.0%` (`275/5,512`), `content_word` `3.6%`, `markup_punct` `2.6%`; same ordering under routing `KL(student ‖ teacher) > 1.0` (`0.9%` vs `5.6%`). |
| All `5` in-tree files listed in `SHA256SUMS.txt` match their recorded SHA-256 digests, and `stage1_summary.json` / `stage1_paired_tests.json` match the published `out/` logs and `step-timings.jsonl` medians. | Any SHA-256 mismatch on the `5` in-tree files, or any non-spend field mismatch when recomputing from `out/` with `summarize_stage1.py` and `stage1_paired_tests.py`. | `not yet falsified` | All `5` in-tree `SHA256SUMS.txt` digests verified against repository bytes; `out/partA_*/step-timings.jsonl` medians match `11.8 s` vs `13.4 s` (release asset `ssd1374_part_b_tokens.jsonl.gz` is hosted separately on `v0.1.0-stage1-data`). |
| Full-schedule SSD (`1,336` steps, multiple seeds, all `507` questions) improves accuracy or GPU-hour efficiency over on-policy, or uncapped Part B concentrates KL spikes on final-answer tokens. | Full-schedule multi-seed runs (`507` questions) fail to beat on-policy, or uncapped Part B (`0` pre-answer truncation confound) shows no concentration on answer tokens. | `untested` | Not executed in Stage 1 (`stop_after_steps: 24`, `n = 128`, `seed = 42`, `max_new_tokens = 320`, `95/96` student replies truncated before answer). |
| Total cloud rental spend across Stage 1 attempts equaled `$3.66` at instance rate. | Provider billing receipts for attempts 1–3 sum to a value `!= $3.66`. | `untested` | `stage1_summary.json` records `"spend": [null, null, null]`; rental receipts are not published in this repository. |

## What We Cannot Falsify

The following are chosen human commitments carrying zero weight inside formal or empirical verdicts:

- **Screening bar (`40–70%` compute/token savings):** Requiring `40–70%` short-horizon savings before funding a full `1,336`-step run is a local budget decision, not a paper claim.
- **Stage 1 probe budget and setup:** Stopping at `24` optimizer steps, `1` seed (`42`), `128` of `507` held-out questions (`seed 1374`), `temperature = 1.0` evaluation, and `320`-token greedy Part B rollouts are resource-allocation choices.
- **Coarse token taxonomy:** Grouping tokens into `{function_word, content_word, markup_punct, number, final_answer}` is a heuristic inspection scheme rather than a uniquely defined operationalization of "fact token."
- **Disclosure scope and licensing:** Releasing analysis scripts and summaries under [Apache License 2.0](LICENSE) (matching upstream `ShayanTalaei/SpeculativeSelfDistillation`), preserving MIT attribution for [`hicai-zju/SciKnowEval`](https://huggingface.co/datasets/hicai-zju/SciKnowEval) prompts/answers in `out/*/eval_rollouts.jsonl`, omitting checkpoints and billing receipts, and requesting prior-art counterexamples via NULSPEC are publication and governance choices.

## Overview & Scope

Short-horizon screening probe (`24` optimizer steps) and token-level KL divergence measurement on [`ShayanTalaei/SpeculativeSelfDistillation`](https://github.com/ShayanTalaei/SpeculativeSelfDistillation) (commit `cccf657b`), `Qwen3-4B-Instruct-2507`, SciKnowEval Chemistry L3, run on `2× A100 SXM4 80 GB` (`2026-11-30 UTC`).

> **Scope notice.** This is a `$3.66` (self-reported in `STAGE1_REPORT.md`; rental receipts not published) Stage 1 screening probe (`24` of the schedule's `1,336` steps, `1` seed, `128` of `507` held-out questions). **It is not a replication or refutation of the paper's full 1,336-step training results.** We publish the exact logs, paired tests, and token-level divergence data so other teams testing SSD for short-horizon compute savings or KL-based inflection/fact routing can see these measured numbers before spending GPU hours.

## Measured Screening Outcomes

1. **Short-horizon compute/token savings (Part A — falsified for our `40–70%` screening target):** At `24` steps (`192` rollouts, still in LR warm-up at `8.6e-6` of `5e-5`), SSD (`kl_switch`, reverse KL `> 1.0`) cut supervised tokens by **`14.8%`** (`129,993` vs `152,501`) while taking **`+10%` wall time** (`560.5 s` vs `508.2 s`) and **`2.2×` GPU-hours** (`0.311` vs `0.141`) because holding a dedicated teacher card doubles hardware footprint. Numerically SSD ended ahead (`44/128` vs `33/128`, exact paired `p = 0.08`, reversed at step 12: `32` vs `35`, `p = 0.69`), which is not established at one seed with `temperature = 1` evaluation (two evaluations of the untrained/near-untrained baseline disagreed on `14/128` questions). Much of both arms' gain came from finishing inside the `1,024`-token limit (`75–83/128` truncated early → `33` SSD, `51` on-policy).
2. **Coarse KL spikes as a fact-token detector (Part B — falsified on a coarse split, measured before the answer):** On `96` held-out questions (untrained model, greedy, first `320` tokens), `3.3%` of tokens along the student path had `KL(teacher || student) > 1.0` (`6.1%` above `0.5`, `1.8%` above `2.0`; teacher takeover under SSD routing `13.8% / 8.7% / 5.7%`). High-divergence tokens (`KL(teacher || student) > 1.0`) occurred most often on **function words (`5.0%`)** and **content words (`3.6%`)**, and **least on numbers (`0.6%`)** — so by this coarse four-class split, thresholding raw token KL does not single out fact tokens. **Limit:** the `320`-token cut ended `95` of `96` bare-student replies before the answer (`2` final-answer tokens on the student path, `0` above `1.0`), so this measures the reasoning text, not the answer tokens; Part B's answer counts measure reaching the answer in `320` tokens, not accuracy.

## Summary Tables

### Part A — 24 optimizer steps per arm (`128` shared held-out questions, seed `42`)

| Metric | SSD (`kl_switch`, reverse KL > 1.0) | On-policy |
|---|---:|---:|
| Correct of 128, untrained† | 18 (step 2) | 22, 22 (steps 1, 2) |
| Correct of 128, step 12 | 32 | 35 |
| Correct of 128, step 24 | **44** | **33** |
| Replies missing closing answer tag (step 24) | 33 | 51 |
| Supervised tokens | 129,993 | 152,501 |
| Teacher takeover share | 7.3% | none |
| Wall time (incl. startup + 2 evals) | 560.5 s | 508.2 s |
| Median training step | 11.8 s | 13.4 s |
| GPUs held / GPU-hours | 2 / 0.311 | 1 / 0.141 |

†Baseline note: `smoke_onpolicy` step 1 ran at `LR = 0.0`; step 2 (`smoke_ssd` and `smoke_onpolicy`) ran one optimizer step at `LR = 3.73e-7` (`out/smoke_*/run_metrics.jsonl`). Paired exact McNemar test at step 24: `22` questions only SSD correct, `11` only on-policy (`p = 0.0801`).

### Part B — Token-level divergence (`96` held-out questions, greedy, first `320` tokens)

| Divergence threshold | `> 0.5` | `> 1.0` | `> 2.0` |
|---|---:|---:|---:|
| `KL(teacher \|\| student)` along student path | 6.1% | 3.3% | 1.8% |
| `KL(student \|\| teacher)` (routing score, same path) | 6.3% | 3.6% | 1.9% |
| Teacher takeover under SSD routing | 13.8% | 8.7% | 5.7% |

Token-class share above `1.0` (`KL(teacher || student)`) on the student path: function words `5.0%`, content words `3.6%`, markup `2.6%`, numbers `0.6%` (`final_answer`: `0/2` tokens due to `95/96` truncation).

## Repository Contents & Reproducibility

- [`STAGE1_REPORT.md`](STAGE1_REPORT.md) — full one-page stage report including cost, faults, and explicit limits
- [`stage1_summary.json`](stage1_summary.json) & [`summarize_stage1.py`](summarize_stage1.py) — summary metrics recomputed directly from `out/`
- [`stage1_paired_tests.json`](stage1_paired_tests.json) & [`stage1_paired_tests.py`](stage1_paired_tests.py) — exact paired binomial tests recomputed from per-question evaluations in `out/`
- `out/` — per-question evaluations (`partA_ssd/`, `partA_onpolicy/`, `smoke_ssd/`, `smoke_onpolicy/`), Part B summary and examples (`part_b/part_b_summary.json`, `part_b/part_b_examples.json`), config diffs (`config_diff_*.txt`), held-out index subset (`eval_subset.json`), and pinned upstream commit (`repo_commit.txt` = `cccf657b6e67fb6f9a7f5353bf8062cc2bd16892`)
- **Full per-token Part B trace (`38 MB` uncompressed, `8.8 MB` gzipped):** attached to release `v0.1.0-stage1-data` as `ssd1374_part_b_tokens.jsonl.gz`; its checksum is the last line of `SHA256SUMS.txt`

To verify the summary and paired tests locally (both scripts re-aggregate `out/` and rewrite their `.json` file; the `spend` field stays empty because the rental records are not published, and re-running the GPU probe itself requires upstream `ShayanTalaei/SpeculativeSelfDistillation` at `cccf657b` plus an external Part B script because neither `part_b_inflection.py` nor trained checkpoints are included in this repo):

```bash
python3 summarize_stage1.py out
python3 stage1_paired_tests.py out
```

## License & Upstream Attribution

Original analysis scripts, reports, and probe summaries in this repository are released under the [Apache License 2.0](LICENSE), matching upstream [`ShayanTalaei/SpeculativeSelfDistillation`](https://github.com/ShayanTalaei/SpeculativeSelfDistillation) (`Apache-2.0`). Evaluation prompts and reference answers appearing inside `out/*/eval_rollouts.jsonl` come from [`hicai-zju/SciKnowEval`](https://huggingface.co/datasets/hicai-zju/SciKnowEval) (`MIT` license) and remain subject to its MIT license.

---

*Open frontier questions & prior-art calls: [nulspec.com/questions](https://nulspec.com/questions/) · Minimal Viable Corpus v1.1 (`btih:6bb952396faccd6d30d9b3e5b76d51b30582cc0b`) — pointers to earlier work or concrete counterexamples are welcome.*
