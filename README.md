# Speculative Self-Distillation (`arXiv:2611.12016`) — Stage 1 Screening Probe & Token-Divergence Measurement

Short-horizon screening probe (`24` optimizer steps) and token-level KL divergence measurement on [`ShayanTalaei/SpeculativeSelfDistillation`](https://github.com/ShayanTalaei/SpeculativeSelfDistillation) (commit `cccf657b`), [`Qwen/Qwen3-4B-Instruct-2507`](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) (pinned Hugging Face revision `cdbee75f17c01a7cc42f958dc650907174af0554`, `Apache-2.0`), SciKnowEval Chemistry L3, run on `2× A100 SXM4 80 GB` (`2026-11-30 UTC`).

> **Scope notice.** This is a `$3.66` Stage 1 screening probe (`24` of the schedule's `1,336` steps, `1` seed, `128` of `507` held-out questions). **It is not a replication or refutation of the paper's full 1,336-step training results.** We publish the exact logs, paired tests, and token-level divergence data so other teams testing SSD for short-horizon compute savings or KL-based inflection/fact routing can see these measured numbers before spending GPU hours.

## What We Tested and What Held

1. **Short-horizon compute/token savings (Part A — negative for our `40–70%` target):** At `24` steps (`192` rollouts, still in LR warm-up at `8.6e-6` of `5e-5`), SSD (`kl_switch`, reverse KL `> 1.0`) cut supervised tokens by **`14.8%`** (`129,993` vs `152,501`) while taking **`+10%` wall time** (`560.5 s` vs `508.2 s`) and **`2.2×` GPU-hours** (`0.311` vs `0.141`) because holding a dedicated teacher card doubles hardware footprint. Numerically SSD ended ahead (`44/128` vs `33/128`, exact paired `p = 0.08`, reversed at step 12: `32` vs `35`, `p = 0.69`), which is not established at one seed with `temperature = 1` evaluation (two evaluations of the untrained model disagreed on `14/128` questions). Much of both arms' gain came from finishing inside the `1,024`-token limit (`75–83/128` truncated untrained → `33` SSD, `51` on-policy).
2. **Coarse KL spikes as a fact-token detector (Part B — negative on a coarse split, measured before the answer):** On `96` held-out questions (untrained model, greedy, first `320` tokens), `3.3%` of tokens along the student path had `KL(teacher || student) > 1.0` (`6.1%` above `0.5`, `1.8%` above `2.0`; teacher takeover under SSD routing `13.8% / 8.7% / 5.7%`). High-divergence tokens (`> 1.0`) occurred most often on **function words (`5.0%`)** and **content words (`3.6%`)**, and **least on numbers (`0.6%`)** — so by this coarse four-class split, thresholding raw token KL does not single out fact tokens. **Limit:** the `320`-token cut ended `95` of `96` bare-student replies before the answer (`2` final-answer tokens on the student path), so this measures the reasoning text, not the answer tokens; Part B's answer counts measure reaching the answer in `320` tokens, not accuracy.

## Summary Tables

### Part A — 24 optimizer steps per arm (`128` shared held-out questions, seed `42`)

| Metric | SSD (`kl_switch`, reverse KL > 1.0) | On-policy |
|---|---:|---:|
| Correct of 128, untrained | 18 (step 2) | 22, 22 (steps 1, 2) |
| Correct of 128, step 12 | 32 | 35 |
| Correct of 128, step 24 | **44** | **33** |
| Replies missing closing answer tag (step 24) | 33 | 51 |
| Supervised tokens | 129,993 | 152,501 |
| Teacher takeover share | 7.3% | none |
| Wall time (incl. startup + 2 evals) | 560.5 s | 508.2 s |
| Median training step | 11.8 s | 13.4 s |
| GPUs held / GPU-hours | 2 / 0.311 | 1 / 0.141 |

Paired exact McNemar test at step 24: `22` questions only SSD correct, `11` only on-policy (`p = 0.0801`).

### Part B — Token-level divergence (`96` held-out questions, greedy, first `320` tokens)

| Divergence threshold | `> 0.5` | `> 1.0` | `> 2.0` |
|---|---:|---:|---:|
| `KL(teacher \|\| student)` along student path | 6.1% | 3.3% | 1.8% |
| `KL(student \|\| teacher)` (routing score, same path) | 6.3% | 3.6% | 1.9% |
| Teacher takeover under SSD routing | 13.8% | 8.7% | 5.7% |

Token-class share above `1.0` on the student path: function words `5.0%`, content words `3.6%`, markup `2.6%`, numbers `0.6%`.

## Repository Contents & Reproducibility

- [`STAGE1_REPORT.md`](STAGE1_REPORT.md) — full one-page stage report including cost, faults, and explicit limits
- [`stage1_summary.json`](stage1_summary.json) & [`summarize_stage1.py`](summarize_stage1.py) — summary metrics recomputed directly from `out/`
- [`stage1_paired_tests.json`](stage1_paired_tests.json) & [`stage1_paired_tests.py`](stage1_paired_tests.py) — exact paired binomial tests recomputed from per-question evaluations in `out/`
- `out/` — per-question evaluations (`partA_ssd/`, `partA_onpolicy/`, `smoke_ssd/`, `smoke_onpolicy/`), Part B summary and examples (`part_b/part_b_summary.json`, `part_b/part_b_examples.json`), config diffs (`config_diff_*.txt`), held-out index subset (`eval_subset.json`), and pinned upstream commit (`repo_commit.txt` = `cccf657b6e67fb6f9a7f5353bf8062cc2bd16892`)
- **Full per-token Part B trace (`38 MB` uncompressed, `8.8 MB` gzipped):** attached to release `v0.1.0-stage1-data` as `ssd1374_part_b_tokens.jsonl.gz`; its checksum is the last line of `SHA256SUMS.txt`

To verify the summary and paired tests locally (both scripts rewrite their `.json` file; the `spend` field stays empty because the rental records are not published):

```bash
python3 summarize_stage1.py out
python3 stage1_paired_tests.py out
```

## License & Upstream Attribution

Original analysis scripts, reports, and probe summaries in this repository are released under the [Apache License 2.0](LICENSE), matching upstream [`ShayanTalaei/SpeculativeSelfDistillation`](https://github.com/ShayanTalaei/SpeculativeSelfDistillation) (commit `cccf657b6e67fb6f9a7f5353bf8062cc2bd16892`, `Apache-2.0`). All runs evaluated base weights from [`Qwen/Qwen3-4B-Instruct-2507`](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) (Qwen Team / Alibaba Cloud, pinned Hugging Face revision `cdbee75f17c01a7cc42f958dc650907174af0554`, `Apache-2.0` license; model weights are not redistributed in this repository). Evaluation prompts and reference answers appearing inside `out/*/eval_rollouts.jsonl` come from [`hicai-zju/SciKnowEval`](https://huggingface.co/datasets/hicai-zju/SciKnowEval) (`MIT` license) and remain subject to its MIT license.
