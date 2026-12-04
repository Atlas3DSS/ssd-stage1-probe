# Stage 1: Speculative Self-Distillation against on-policy, and the inflection-token probe

2026-11-30 UTC. Repository `ShayanTalaei/SpeculativeSelfDistillation` at `cccf657b`, `Qwen/Qwen3-4B-Instruct-2507` (rev `cdbee75f17c01a7cc42f958dc650907174af0554`, `Apache-2.0`), SciKnowEval
Chemistry L3, one rented machine with two A100 SXM4 80 GB. One run per arm, seed 42.

**Result.** Part B gave a clean measurement. Part A ran both arms to 24 steps: SSD ended ahead (44 against 33 of 128),
but that difference is not established at this size, and SSD did not come near the 40 to 70 % saving in the brief.

## Part A: 24 optimizer steps per arm (192 rollouts), same learning-rate schedule

| | SSD (`kl_switch`, reverse KL > 1.0) | On-policy |
|---|---:|---:|
| Correct of 128, untrained | 18 (step 2) | 22 and 22 (steps 1, 2) |
| Correct of 128, step 12 | 32 | 35 |
| Correct of 128, step 24 | **44** | **33** |
| Supervised tokens | 129,993 | 152,501 |
| Teacher takeover, share of tokens | 7.3 % | none |
| Wall time, with start-up and two evaluations | 560.5 s | 508.2 s |
| Median training step | 11.8 s | 13.4 s |
| Cards held, GPU-hours | 2, 0.311 | 1, 0.141 |

- **Step 24, SSD against on-policy:** 22 questions only SSD got right, 11 only on-policy; exact paired test p = 0.08. At
  step 12 the order was the other way (32 against 35, p = 0.69). Evaluation samples at temperature 1: two evaluations
  of the untrained model agreed on the count and disagreed on 14 of the 128 questions.
- **Both arms moved off the untrained score:** SSD 18 to 44 (p < 0.001), on-policy 22 to 33 (p = 0.06). Much of that is
  finishing inside the 1,024-token limit: replies with no closing answer tag fell from 75 to 83 of 128 untrained to 33
  (SSD) and 51 (on-policy).
- **Against the brief's target:** 14.8 % fewer supervised tokens at equal steps, 10 % more wall time, and 2.2 times the
  GPU-hours, because SSD holds a second card for the teacher.

## Part B: token-level divergence, untrained model, 96 held-out questions, greedy, first 320 tokens

| Share of tokens with divergence above | 0.5 | 1.0 | 2.0 |
|---|---:|---:|---:|
| KL(teacher ‖ student), along the student's own path | 6.1 % | 3.3 % | 1.8 % |
| KL(student ‖ teacher), the routing score, same path | 6.3 % | 3.6 % | 1.9 % |
| Teacher takeover when SSD routes at that threshold | 13.8 % | 8.7 % | 5.7 % |

- **Where the high-divergence tokens are (above 1.0, student path):** function words 5.0 %, content words 3.6 %, markup
  2.6 %, numbers 0.6 %. By this coarse split they do not single out fact tokens.
- **Limit of Part B:** the 320-token cut ended 95 of 96 bare-student replies before the answer, so its answer counts
  (1, 40, 37, 32, 25 of 96 across the five modes) measure reaching the answer in 320 tokens, not accuracy.

## What this does not show

24 of the schedule's 1,336 steps, with the learning rate still in warm-up (8.6e-6 of 5e-5). A seeded 128 of the 507
held-out questions, because all 507 take about ten minutes through SSD's engine and hit its fixed 600 s limit. One
seed. No off-policy SFT arm. Part B used SciKnowEval only: the trace file named in the brief is an image-texturing
trajectory.

## Cost and faults

Three attempts, 3.66 USD at the instance rate (0.36, 1.46, 1.85); account credit fell 4.07 USD over the period, which
also covers another instance. All three machines are destroyed and confirmed gone.
Attempt 1: the image had no Python headers, and my driver's destroy call lacked the no-prompt flag, so the machine ran
about 8 minutes unmanaged until the lead destroyed it. Attempt 2: the 507-question evaluation exceeded the 600 s limit,
and my copy-back stalled on 15 GB of staged weights. Attempt 3 ran to the end in 41 of its 60 minutes.

## Files

`vast_out_v3/out/` (run folders, per-question evaluations, `part_b/`, `eval_subset.json`, `config_diff_*.txt`),
`stage1_summary.json` (`summarize_stage1.py`), `stage1_paired_tests.json` (`stage1_paired_tests.py`), `driver_v3.log`,
`spend_attempt1_actual.json`, `spend_v2.json`, `spend_v3.json`. Earlier attempts: `vast_out_attempt1/`, `vast_out_v2_manual/`.
