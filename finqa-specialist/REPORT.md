# REPORT — FinQA specialist post-training sprint (2026-11-26, RL run added 2026-12-02)

> Research prototype, not financial advice. All numbers below were measured in this session unless
> explicitly labeled *estimate* or *pending*. No results were fabricated; frontier baselines are pending.

## 0. TL;DR
* **Environment reality:** the session container is CPU-only (4 vCPU, 15 GB RAM, no GPU) with no frontier-API keys.
  Mid-session the user authorized a **$10 Vast.ai credit**; all 9B/27B work ran on rented 1x A100 instances (40 GB; the
  RL run on 80 GB). I first set myself an $8 total cap; the work before the RL run cost $4.69. The user then approved
  using the whole $10 credit ("you can use the $10 credits"), and the RL run was budgeted against the remaining $5.31
  with a per-run cap of $5.20. It slightly overran that cap (≈ $5.23 by the credit drop) because the watcher priced the
  run at the listed $0.87/h while billing was ~$1.00/h. Total spend: **$9.92 of the $10** (balance $0.08). Paid frontier APIs were **not** used (no keys) — frontier baselines remain pending.
* **Built and verified:** canonical data pipeline (FinQA / TAT-QA / ConvFinQA / FinanceBench + a fresh
  SEC-XBRL set), restricted DSL interpreter that reproduces the official FinQA evaluator on **all** gold programs
  (train 6,251 · dev 883 · test 1,147), numeric answer matcher, resumable/cached evaluation runner with
  local + API adapters and budget guards, TRL SFT/GRPO scripts, verifiable reward with adversarial tests,
  verified synthetic generator, cloud launch kit with dollar and time caps (the RL run overran its dollar cap by ~$0.03,
  §7), RLVR environment (reward v2, data pool,
  pre-registered gates). 234 tests pass (4 skip when optional data is absent).
* **Main measured result (GPU, Qwen3.5-9B QLoRA SFT, 1 epoch on FinQA train, full FinQA dev n=883, identical prompt,
  greedy):** raw-answer accuracy **61.7% → 76.0%** (paired +14.3 pts, 95% CI [+11.3, +17.3], McNemar p≈3e-20);
  with the model's program executed by the interpreter (tool-assisted) **41.6% → 77.7%**. On the fresh 2026 SEC
  set (n=303): raw **81.5% → 88.1%** (+6.6, p=0.0002), program-executed **64.4% → 97.0%**. On FinanceBench numeric
  (n=52, out-of-distribution long PDF text): raw 53.8% → 42.3% (−11.5, n.s.), program-executed 21.2% → 55.8%.
  The fine-tuned 9B answering directly (31 output tokens) is not significantly better than the base 9B with
  step-by-step reasoning on val100 (72% vs 65%, p=0.19) while using ~6x fewer output tokens.
* **Strong open baseline:** the fine-tuned 9B (76.0%) is statistically indistinguishable from **Qwen3.8-27B** (Aug 2026,
  3x larger; run 4-bit, direct, no thinking) on FinQA dev raw accuracy (75.0%; Δ +1.0 [−1.4, +3.6], p=0.48) and on SEC
  fresh (88.1% vs 87.8%), at ~2.3x lower latency; with program execution it is far ahead (77.7% vs 45.0%).
* **Synthetic-data ablation (9B, matched 1,600-example budget):** no significant effect on FinQA dev (74.9% → 73.6%,
  p=0.16) but +7.3 pts on the templated SEC set (82.2% → 89.4%, p<1e-6; program-executed 86.8% → 100%) — likely
  template alignment, not broad gains. 1,600 FinQA examples already reach 74.9% vs 76.0% with all 6,160.
* **RL (GRPO with a hardened verifiable reward, 2026-12-02, §6.2):** environment, data pool and gates worked as designed
  (1,600 in-band prompts from FinQA + TAT-QA train; RL-val headroom 8.25 pts; no reward hacking detected: the tripwire
  that stops training if reward is ever paid on a completion the official metric scores wrong, checked every step, never
  fired). But only 59 GRPO steps fit the budget (≈130 s/step) and FinQA dev `prog` moved **77.80 → 78.37 (+5 of 883).
  The adoption test (G3) could not be computed because per-item results were lost, but from these counts it could only
  have passed if exactly those 5 answers changed; the run is treated as not adopted.** TAT-QA dev rose 81.3 → 85.1
  (exploratory; confounded by TAT-QA train data in the RL pool). The per-item results were lost with the instance
  (log transport failure, mitigated in the scripts), so no paired test could be computed for any set.
* **Cost:** main SFT = 82.6 min on 1x A100 40GB (≈$1.0); GPU work before the RL run (main SFT run, synthetic ablation,
  27B baseline, GRPO smoke test, failed or aborted launches) **$4.69**; the RL run ≈ **$5.23** (5.26 h at $1.00/h);
  total **$9.92 of the $10 credit**. Inference (unoptimized HF batch-8): 0.48 s/question
  ≈ **$0.10 per 1,000 questions**.
* **CPU proxy (0.8B, LoRA SFT on 630 examples in 5.6 h on 4 vCPU):** FinQA dev val100 raw **6.0% → 45.0%** (+39 pts
  [+29, +49]); SEC fresh 4.3% → 58.4%.
* **Not answered:** frontier comparison (no API keys/budget) — commands and cost estimates in `NEXT_STEPS.md`.

## 1. Setup and provenance
See `docs/DECISIONS.md` for model revisions, licenses, environment, and price sources.
* Models: `Qwen/Qwen3.5-0.8B@2fc0636` (CPU proxy), `Qwen/Qwen3.5-2B@15852e8` (CPU baseline, stopped; not reported),
  `Qwen/Qwen3.5-9B@c202236` (GPU fine-tuning target), `Qwen/Qwen3.8-27B@3756181` (strong open baseline, 4-bit eval).
  All Apache-2.0. `transformers 5.24.1`, `trl 1.19.0`, `peft 0.22.0`, `torch 2.9.1` (CPU).
* Data (official splits preserved; hashes in `results/data_manifest.json`):

| set | n | use |
|---|---|---|
| FinQA train | 6,194 (57 exact duplicates removed; 30 with a table shared verbatim with dev/test excluded from SFT) | training |
| FinQA dev | 883 | validation (smoke20 ⊂ val100 ⊂ val300 fixed subsets; select60 disjoint, for checkpoint selection) |
| FinQA test | 1,147 | **held out, never evaluated** (runner refuses without `--final-test`) |
| TAT-QA train/dev/test (numeric subset) | 8,475 / 1,073 / 1,054 | secondary (ingested, not trained tonight) |
| ConvFinQA train/dev | 10,884 / 1,490 | leakage analysis only (0 train documents overlap FinQA dev/test) |
| FinanceBench open-source | 150 (52 numerically scorable) | external eval only; CC BY-NC 4.0 |
| SEC-XBRL fresh (templated) | 303 items, 40 companies, 10-Ks filed 2026-01..2026-11 | fresh external eval |
| Synthetic pilot | 1,600 items / 400 docs (1,412 train, 188 synth-dev) | ablation |

* Leakage checks: FinQA splits are document-disjoint (0 shared filenames) and question-disjoint; ConvFinQA
  train documents ⊄ FinQA dev/test; all eval subsets are dev-only; SFT train ids disjoint from dev/test (tests in
  `tests/test_split_leakage.py`). Frontier models' training corpora are unknown, so no contamination-free claim is
  made for them; the SEC set (filings after most cutoffs) is the closest to fresh.
* Label noise: in FinQA dev, 152/883 answer strings fail the lenient match against `exe_ans`; 72 are pure rounding,
  **~68 (7.7%) are material disagreements** (program/label errors). Gold = `exe_ans` (official).

## 2. Evaluator
* `src/finqa/dsl.py`: regex-parsed, guarded interpreter (no `eval`), mirrors official `eval_program` semantics;
  `tests/test_dsl.py::test_agrees_with_official_evaluator_on_all_gold_programs` passes on all three splits.
* `src/finqa/answers.py`: primary match = 1% relative tolerance, percent-aware (a `%` answer may match either
  gold convention), sign-sensitive; lenient adds ×100/÷100 confusions; exact5 = official execution-accuracy style.
  Missing/malformed answers are failures; coverage reported as `parsed`.
* Scores reported separately: **raw** (model's own stated answer — no tools), **prog** (model's program executed
  by the interpreter — a tool-assisted harness score), **assisted** (prog if the program executes, else raw).

## 3. Baselines (identical prompt, greedy, non-thinking unless noted; hardware per row)
| model (hardware) | set | n | raw | prog | parsed | valid program | latency s/ex | out tok/ex |
|---|---|---|---|---|---|---|---|---|
| Qwen3.5-0.8B base (CPU, batch 1) | smoke20 | 20 | 10.0 [0.0, 25.0] | 5.0 [0.0, 15.0] | 95.0 | 25.0 | 10.9 | 48.8 |
| Qwen3.5-0.8B base (CPU, batch 1) | val100 | 100 | 6.0 [2.0, 11.0] | 1.0 [0.0, 3.0] | 88.0 | 30.0 | 10.3 | 53.6 |
| Qwen3.5-9B base, direct (A100, batch 8) | FinQA dev | 883 | 61.7 [58.4, 65.0] | 41.6 [38.3, 45.0] | 99.4 | 78.5 | 0.68 | 37.4 |
| Qwen3.5-9B base, step-by-step (A100, batch 8) | val100 | 100 | 65.0 [56.0, 75.0] | 27.0 [18.0, 36.0] | 99.0 | 49.0 | 3.21 | 186.9 |
| **Qwen3.8-27B base, 4-bit NF4, direct** (A100, batch 8) | FinQA dev | 883 | 75.0 [72.1, 77.7] | 45.0 [41.7, 48.4] | 99.8 | 95.7 | 1.10 | 32.7 |
| Qwen3.8-27B base, 4-bit NF4, direct (A100, batch 8) | SEC fresh | 303 | 87.8 [83.8, 91.4] | 65.0 [59.4, 71.0] | 100.0 | 100.0 | 1.0 | 41.0 |

Qwen3.8-27B (`Qwen/Qwen3.8-27B@3756181`, Apache-2.0) is the strong open baseline: same `qwen3_5` architecture family,
released Aug 2026. It ran 4-bit (to fit a 40GB GPU) with thinking disabled (its default is thinking, effort `xhigh`),
so this is a lower bound on what it can do; a bf16 run with thinking needs an 80GB GPU and more budget.

Error profile of the base 0.8B model (val100): 12% no parseable answer (repetition loops that hit the 128-token cap:
13 truncations), 70% of programs invalid (algebraic notation instead of the DSL, placeholder copying such as
`table_sum(row, none)`), and arithmetic/selection errors in the rest. Frontier baselines (GPT / Claude / Gemini):
**pending** (no keys / budget).

## 4. SFT results
### 4.1 Qwen3.5-9B QLoRA on 1x A100 40GB (Vast.ai)
Recipe (`configs/sft_gpu_q35_9b.yaml` + overrides in `scripts/cloud/vast_job.sh`): 4-bit NF4 base (double quant),
bf16 compute, LoRA r=32 / α=64 / dropout 0.05 on all linear layers, lr 1e-4 cosine with 3% warmup, paged AdamW 8-bit,
effective batch 16 (1 × 16 accumulation), max length 4096 (0 examples dropped), gradient checkpointing, 1 epoch over
**6,160** verified, deduplicated, leak-filtered FinQA train examples (8.87M tokens, 199k supervised), prompt tokens
masked. 385 optimizer steps in **82.6 min (~1,790 tokens/s)**. Train loss 0.46 → 0.09. Held-out loss on
`select60` (dev ids disjoint from all reporting subsets): 0.0571 (step 100) → 0.0491 → 0.0436 → **0.0433 (step 385,
selected)**. Training log: `results/cloud/train_log.jsonl`; selection: `results/cloud/selection.json`.

| eval set | n | base raw | **SFT raw** | paired Δ raw [95% CI], McNemar p | base prog | **SFT prog** | paired Δ prog |
|---|---|---|---|---|---|---|---|
| FinQA dev (full) | 883 | 61.7 [58.4, 65.0] | **76.0 [73.0, 78.7]** | **+14.3 [+11.3, +17.3]**, 3e-20 | 41.6 | **77.7** | +36.1 [+32.7, +39.5] |
| SEC-XBRL fresh (2026 filings) | 303 | 81.5 [76.9, 85.8] | **88.1 [84.5, 91.7]** | **+6.6 [+3.3, +10.2]**, 2e-4 | 64.4 | **97.0** | +32.7 [+27.4, +38.3] |
| FinanceBench numeric (OOD) | 52 | 53.8 [40.4, 67.3] | 42.3 [28.8, 55.8] | −11.5 [−23.1, 0.0], 0.11 | 21.2 | **55.8** | +34.6 [+21.2, +48.1] |

`raw` = the model's own final number (no tools); `prog` = its program executed by the restricted interpreter
(tool-assisted; reported separately — this is a harness gain, not a weight gain). Base 9B with step-by-step
reasoning on FinQA val100: raw 65.0% vs SFT direct 72.0% on the same 100 ids (+7.0 [−2, +16], p=0.19): **not
significantly different, at ~6x fewer output tokens** (31 vs 187) and ~6.7x lower latency (0.48 vs 3.21 s).
Exactness (official FinQA style, `exact5` on executed programs) is in `results/summary.md`.

**Error analysis (FinQA dev, 883).** Base: 545 correct; 102 invalid/missing programs; 198 wrong numbers/operations;
25 correct program but wrong stated answer; 8 sign errors; 5 unparseable. SFT: 671 correct; **2** invalid programs;
165 wrong numbers/operations; 17 correct program/wrong stated answer; 15 sign errors; 13 percent/fraction scale errors.
SFT mostly removes format/program failures; remaining errors are value selection/operation choice. **59 of the SFT
model's 212 errors (28%) fall on items whose FinQA answer string disagrees with `exe_ans`** (label noise).

**FinanceBench.** Out-of-distribution (raw PDF text evidence, definitions in the question, gold rounded to 2 dp). The
SFT model sets up the calculation much better (prog 21.2 → 55.8) but its *own* multi-step arithmetic is unreliable
there (e.g. program 17.98244 vs stated answer "17.00112"), so the stated-answer score does not improve. Practical
implication: deploy the specialist with program execution. *Evaluator correction disclosed:* FinanceBench percent
golds were first stored in percent units (65.4 for "65.4%") while FinQA golds and the prompt use/allow decimal
fractions; I normalised them to fractions (`tests/test_split_leakage.py::test_percent_golds_are_fractions`) **after
seeing the first scores**. Before the fix: base raw 53.8 / SFT raw 28.8 (SFT lenient 42.3); after: 53.8 / 42.3. The
base model's raw score is unchanged by the fix; pre-fix summaries are kept in `results/cloud/prefix_financebench/`.
Some FinanceBench golds are coarsely rounded (e.g. ROA 0.0147 stored as "0.01"), which fails a 1% tolerance for any
model; the primary metric was not loosened.

**Fine-tuned 9B vs the strong open baseline (Qwen3.8-27B, 4-bit, direct).** FinQA dev raw 76.0 vs 75.0 (Δ +1.0
[−1.4, +3.6], p=0.48); SEC fresh raw 88.1 vs 87.8 (Δ +0.3, p=1.0); program-executed 77.7 vs 45.0 and 97.0 vs 65.0
(the base 27B writes valid but often inexact programs). Latency 0.48 vs 1.10 s/question. A 9B specialist trained for
≈$1 matches a 3x larger general model here — not a frontier comparison, and the 27B was handicapped (4-bit, no thinking).

**Caveats.** One seed, one epoch; GPU decoding used batch 8 (identical for base and SFT); the fine-tuned adapter was
not retrieved (instance destroyed after results; ~200 MB adapter can be regenerated with the same command, ~$1).

### 4.3 FinQA dev label audit (blind) and corrected-label scores
All 80 dev items whose two official labels disagree materially (68) or whose answer text is empty (12) were re-solved
from the document **without access to any model outputs** (four reviewer sub-agents + six items and a spot check by the
main session; two reviewers overlapped on six items and agreed on all six). Verdicts: **39 official labels confirmed,
33 corrected, 8 ambiguous** (excluded). The 72 rounding-only disagreements were left unchanged. Typical official errors:
programs that average three numbers as `add(a,b), add(c,#0), add(#1, const_3), divide(#2, const_2)`, billions/millions
mix-ups, missing final division, and a "which year" question whose gold is an amount. Corrections with reasons:
`data/labels/finqa_dev_corrections.jsonl`; corrected set: `data/processed/finqa_dev_corrected.jsonl` (875 items).
Official labels and official scores are unchanged; all numbers elsewhere in this report use official labels.

| run (FinQA dev) | raw, official (883) | raw, corrected (875) | prog, official | prog, corrected |
|---|---|---|---|---|
| Qwen3.5-9B base | 61.7 | 64.1 | 41.6 | 43.8 |
| **Qwen3.5-9B SFT** | **76.0** | **78.9** | **77.7** | **80.5** |
| Qwen3.8-27B 4-bit base | 75.0 | 77.8 | 45.0 | 46.5 |
| 9B SFT, 1,600 FinQA (ablation A) | 74.9 | 77.5 | 75.5 | 78.1 |
| 9B SFT, 1,200 FinQA + 400 synthetic (B) | 73.6 | 76.1 | 74.6 | 76.8 |

Every model gains ~2–3 points and every ranking/difference is unchanged (SFT vs base ≈ +14.8; SFT vs 27B ≈ +1.1),
so the conclusions do not depend on the label noise. Full table: `results/label_audit_rescore.md`.
**Training labels:** 563 of 6,194 train items (9.1%) have materially inconsistent labels; their ids are in
`data/labels/finqa_train_flagged_ids.txt` and can be excluded from future SFT/RL with `exclude_ids_file:` in the
config (the runs reported here did not exclude them). The FinQA test split was not audited (still held out).

### 4.2 Qwen3.5-0.8B LoRA on CPU (proxy)
Recipe (`configs/sft_cpu_q35_0.8b.yaml`): bf16 LoRA r=16/α=32 on all linear layers (no 4-bit on CPU), lr 2e-4 cosine,
effective batch 16, gradient checkpointing (turning it off was OOM-killed on 15 GB), max length 2,560 (10 of 640 selected
examples dropped as too long), 1 epoch over **630** FinQA train examples = 40 optimizer steps in **5.6 h** on 4 vCPU.
Held-out loss (select60): 0.361 → 0.298 → 0.252 → **0.245 (step 40, selected)**.

| model (FinQA dev val100, same 100 ids) | raw | prog | exact5 (raw) | valid program |
|---|---|---|---|---|
| Qwen3.5-0.8B base | 6.0 [2.0, 11.0] | 1.0 [0.0, 3.0] | 2.0 | 30% |
| Qwen3.5-0.8B + CPU LoRA SFT (630 ex) | **45.0 [35.0, 54.0]** | **53.0 [43.0, 62.0]** | 15.0 | 98% |

Paired: raw **+39 pts [+29, +49]** (40 items fixed, 1 broken; exact McNemar p<1e-10); prog +52 pts [+42, +62]. The tiny
model learns the output format and number selection quickly; its own arithmetic stays weak (prog > raw; exact5 15%).
Latency here (mean 23 s, median 7 s per question) is inflated: a GRPO API check ran concurrently on the same 4 vCPUs.
On the fresh SEC set (n=303) the same 0.8B pair goes from **4.3% to 58.4%** raw (+54.1 [+48.2, +60.1]) and from 0% to
83.8% program-executed. On FinanceBench numeric (n=52): raw 9.6% → 17.3% (+7.7 [−5.8, +21.2], n.s.), program-executed
0% → 15.4% (p=0.008). A planned 2B CPU baseline was stopped part-way at the user's request (redundant with the GPU results); no 2B numbers are reported. The CPU synthetic ablation and CPU
GRPO smoke were skipped as superseded by the 9B GPU runs (§5, §6).

## 5. Synthetic data (Phase 3)
* Generator: `src/finqa/synth/generator.py` builds fictional multi-year statements with accounting identities
  (gross profit = revenue − COGS, operating income, interest, tax, net income incl. losses; capex as negative
  outflows; segments; share counts), renders them FinQA-style (text + table, FinQA cell conventions), samples a
  **program first** from 12 templates (growth, margin, change in margin, average, table aggregates, ratio, share of
  total, revenue-weighted average, CAGR, per-share with thousands→millions unit conversion, multi-step growth
  comparison → yes/no, free-cash-flow share with negative values), executes it with the restricted interpreter,
  and only then realises a question from several phrasings.
* Automatic checks: program executes; every literal appears in the document; unique row names; no near-zero
  denominators; multi-step answers must not equal a table cell; bounded magnitudes; no duplicate questions per
  document. Document-level split (train / synth_dev by hash).
* Pilot: **1,600 items / 400 documents** (1,412 train, 188 synth-dev); difficulty easy 629 / medium 708 /
  hard 263; 86 candidates rejected (80 template-not-applicable, 2 implausible growth, 2 zero division,
  2 trivial). Audit sheet with 25 samples for **human review**: `docs/SYNTH_AUDIT.md`. Known weaknesses visible in
  the audit: 2-year `table_max/min` questions are near-trivial; growth of negative outflows (capex) is
  arithmetically right but semantically ambiguous. Automated checks do not guarantee semantic correctness.
* **Ablation at 9B on GPU (matched budget: 1,600 examples, 1 epoch, same recipe as §4.1, final checkpoint, no selection):**
  A = 1,600 FinQA train; B = the first 1,200 of A + 400 synthetic (train split). The synthetic file regenerated on the GPU
  host had the same SHA-256 prefix (`dd39b8a7000c83d3`) as the audited pilot.

  | eval | A: FinQA-only raw | B: +synthetic raw | Δ raw [95% CI], p | A prog | B prog |
  |---|---|---|---|---|---|
  | FinQA dev (883) | 74.9 [72.0, 77.7] | 73.6 [70.7, 76.2] | −1.2 [−2.9, +0.3], 0.16 | 75.5 | 74.6 |
  | SEC fresh (303) | 82.2 [77.9, 86.5] | **89.4 [85.8, 92.7]** | **+7.3 [+4.6, +10.2]**, 5e-7 | 86.8 | **100.0** |

  Interpretation: replacing 25% of FinQA examples with verified synthetic ones does not help (or slightly hurts, n.s.)
  on FinQA itself, but clearly helps on the SEC set. The SEC questions are templated over clean statement tables with
  the same operation types the generator covers (growth, margins, ratios, comparisons), so this is most likely
  **template/format alignment rather than evidence of broad generalization**. Recommendation: do not scale synthetic
  data for FinQA-style accuracy; consider it for well-structured statement-table workloads, after the human audit.
  Also note: 1,600 FinQA examples reach 74.9% vs 76.0% for all 6,160 (§4.1) — strongly diminishing returns.
* The planned CPU ablation at 0.8B (480 FinQA + 160 synthetic vs 640 FinQA, ~6 h of CPU) was **skipped**: the 9B GPU
  ablation above answers the same question at the scale that matters.

### Fresh SEC-XBRL evaluation set
`src/finqa/sec/xbrl_eval.py` pulls the latest two 10-K filings per company from `data.sec.gov` company facts
(40 large US companies; latest filings dated 2026-01 to 2026-11), keeps a value only if the prior-year comparative
in the latest 10-K equals the current-year value in the previous 10-K (restated values dropped), and computes
each templated answer twice (DSL on the rendered table vs float arithmetic on raw XBRL values); disagreeing items
are dropped. **303 items** (growth, margins, change in margin, R&D intensity, FCF, cash conversion, leverage,
yes/no growth comparison). It is *templated* — it tests arithmetic grounding on fresh numbers, not open-ended
document understanding — and is grouped by company for analysis.

## 6. RL / harness (Phase 4, stretch)
* Verifiable reward (`src/finqa/train/rewards.py`): correctness 1.0 when both the executed program and the
  stated answer match gold, 0.5 when exactly one does, else 0; +0.2 × grounding (share of program literals found
  in the document) **only when correctness > 0**, so formatting or copying alone never pays. Hedged answers
  (several numbers on the Answer line), outputs > 4,000 chars, sign and scale errors, and injected instructions
  earn 0 — 14 adversarial tests in `tests/test_reward.py`.
* GRPO script (`src/finqa/train/grpo.py`, TRL `GRPOTrainer`, DAPO loss, no KL, group-scaled rewards, masked
  truncations), validated end to end on CPU (0.8B, 1 step) and then **smoke-tested at 9B on 1x A100 40GB**
  (`scripts/cloud/vast_job_c.sh`, `configs/grpo_gpu_smoke_9b.yaml`): init = the 1,600-example SFT adapter merged into the
  bf16 base; prompts = FinQA train examples disjoint from that SFT data; 8 generations per prompt, 4 prompts (32
  completions) per optimizer step, lr 1e-6, HF `generate` rollouts (no vLLM).
  * **Memory:** micro-batch 8 completions → CUDA OOM immediately (needed +5.3 GB on top of ~34 GB); micro-batch 2 ran
    **15 of 30 steps** and then OOM'd (+3.6 GB on top of ~36 GB), most likely on a batch containing one of the longest
    (~3.7k-token) FinQA prompts. Cause: bf16 9B weights (~18 GB) plus full-vocabulary (248k) logits per sequence.
  * **Throughput:** **40.4 s/step = 0.8 completions/s** (rollout + scoring + update). 1,000 steps would take ~11 h
    (~$8 at $0.69/h) with HF generation.
  * **Reward dynamics (15 steps, 60 prompts):** mean reward 0.86 of a maximum 1.2 (the SFT init already solves most
    prompts), within-group std ≈0.5, completion length 25–38 tokens (none truncated), and on average **37% of prompts had
    zero reward variance** across their 8 samples (no learning signal). 15 steps are far too few to move accuracy, and no
    adapter was saved, so **no accuracy claim is made for RL**.
  * **What scaling needs:** vLLM rollouts (5–10x throughput — *forecast*; the 2026-12-02 run measured ≈1.0 vs 0.8
    completions/s end to end, about 1.25x, because generation was a small part of each step; see §6.2), a prompt-length cap (~2,048 tokens drops ~4% of train) or an
    80 GB GPU / 4-bit base, prompt filtering by pass rate (drop prompts the SFT model always or never solves), and periodic
    checkpoints. Per-step log: `results/cloud/train_log_grpo_smoke.jsonl`; job logs: `results/cloud/job_log_full_c.txt`.
* Harness vs weights: the `prog` score is the tool-assisted (interpreter) score and is reported separately from
  `raw`; any frontier comparison must give frontier models the same interpreter. Harness gains are not claimed
  as weight-training gains.

### 6.2 RLVR run with reward v2 (GRPO, 2026-12-02) — design in `docs/RL_ENVIRONMENT.md`
**Setup.** One rented 1x A100 PCIe 80GB (Vast.ai, billed $1.00/h), image `vllm/vllm-openai:v0.30.0`, TRL 1.19 GRPO
with vLLM colocate rollouts, job `scripts/cloud/vast_job_rl.sh`. Everything ran on one instance that lived 5.26 h (≈ $5.23 by the credit drop):
toolchain gate G0 → SFT re-creation → step-0 evals → pass@8 pre-pass → gate G1 → GRPO → final evals.

**Outcome in one line:** GRPO trained cleanly (no reward hacking detected) but only for 59 steps, and moved FinQA dev
`prog` by **+0.6 points (77.80 → 78.37, net +5 of 883)** — below the pre-registered adoption bar. It is **not adopted**.
TAT-QA dev rose **+3.8 points** (exploratory, confounded; see below). The per-item predictions were lost (see
"Failure"), so paired tests could not be computed; the significance statements below are bounds from aggregate counts.

| stage | measured |
|---|---|
| G0 toolchain | vLLM 0.30.0 runs Qwen3.5-9B (20-prompt smoke: raw/prog 0.65); 2-step GRPO with vLLM colocate OK |
| SFT re-creation (bf16 LoRA r32/α64, 1 epoch, 6,160 FinQA train) | 82.1 min; FinQA dev **prog 77.80 / raw 77.12** with vLLM greedy (original QLoRA run: 77.7 / 76.0 with HF batch-8 greedy) |
| pre-pass: 8 samples × 5,109 prompts at T=1.0 | 40,872 completions in 24 min = **28.5 completions/s** (vLLM generation only) |
| difficulty bands (4,709 train candidates) | A (2–5 of 8 correct) 1,224 · B (1 or 6) 860 · C (7) 1,054 · remainder 0/8 or 8/8 (unused) |
| GRPO prompt pool after caps | 1,600 = A 1,156 + B 444; FinQA 798 / TAT-QA 802; 160 one-step subtractions |
| RL-val (400 prompts from 283 held-out documents) | measured with reward-v2 P: sampled pass@8 **93.0%**, greedy pass@1 84.75% → headroom **8.25 pts** (≥ 4 required) → **G1 GO** (greedy under the official `prog` metric: 85.75%) |
| GRPO | 59 steps × 128 completions (944 prompt draws: under one pass over the 1,600-prompt pool, so no repeats expected; prompt ids were not logged) in 127.8 min ≈ **130 s/step** (logged step time ≈ 122 s after the 218 s first step); stopped by the wall-clock deadline at step 59 of 200; the final adapter is the last step (pre-registered, no checkpoint selection) |
| RFT fallback arm | not run (only ~30 min left after GRPO) |

**Training dynamics** (logged every 5 steps; each step is a fresh batch of 16 pool prompts × 8 samples at T=1.0;
`results/cloud/train_log_grpo_rl_every5.jsonl`):

| step | 1 | 6 | 11 | 16 | 21 | 26 | 31 | 36 | 41 | 46 | 51 | 56 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| program correct (P) | .66 | .59 | .63 | .63 | .68 | .66 | .77 | .90 | .73 | .80 | .85 | .74 |
| any hard gate failed | .08 | .14 | .10 | .14 | .09 | .06 | .01 | .02 | .05 | .00 | .01 | .02 |
| token entropy | .085 | .139 | .097 | .111 | .128 | .081 | .059 | .063 | .059 | .028 | .034 | .038 |

Mean P on the first three logged batches 0.63 → last three 0.80; gate failures 10.7% → 1.0%; entropy fell about 3x.
`p_not_official` (reward paid where the official metric disagrees) was **0 at all 12 logged steps** (1,536 of the 7,552
completions), and the tripwire that checks it at every step never stopped training. Mean completion length stayed 34–42
tokens at the logged steps (no length drift); completions over 128 tokens were masked from the loss, but the truncation
rate was not logged. Batches differ, so single steps are noisy.

**Evaluation, step 0 (re-created SFT) vs GRPO step 59** (vLLM greedy, identical prompts; `prog` = executed program,
the official metric; counts are correct items):

| set | n | prog step 0 | prog GRPO | net | raw step 0 | raw GRPO | one-sided exact McNemar p < 0.05 possible only if discordant items ≤ |
|---|---|---|---|---|---|---|---|
| FinQA dev (pre-registered primary) | 883 | 77.80 (687) | 78.37 (692) | +5 | 77.12 | 77.35 | **5** (i.e. all changes in RL's favour) |
| SEC fresh 2026 | 303 | 96.70 (293) | 96.70 (293) | 0 | 86.80 | 87.13 | — |
| FinanceBench numeric | 52 | 57.69 (30) | 63.46 (33) | +3 | 44.23 | 46.15 | — (cannot reach 0.05 with net +3) |
| TAT-QA dev (DSL-convertible) | 717 | 81.31 (583) | 85.08 (610) | +27 | 81.45 | 83.68 | any feasible count (≤ 241); two-sided: ≤ 175 |

* **G3 (adoption): could not be computed.** The on-host G3 file and the per-item predictions were lost. With net +5 on
  FinQA dev, the pre-registered one-sided test could only have passed if exactly 5 items changed, all in RL's favour
  (p = 1/32), and the corrected-label guard also held; we consider that very unlikely, treat the run as **not adopted**,
  and make no claim of an RL gain on FinQA. The job evaluates the FinQA test split only after ADOPT; whether it did so on
  the host cannot be confirmed, but no test results were retrieved or seen, and none informed any decision.
* **TAT-QA dev +3.8 points** is the largest movement. From the counts alone (134 step-0 errors, so at most 241
  discordant items), a one-sided exact McNemar p is at most 0.047 for any flip pattern; a two-sided test, the default for
  a non-pre-registered endpoint, could be as high as 0.094 and is below 0.05 only if at most 175 items flipped. The exact
  p is unknown. It is also **exploratory and confounded**: TAT-QA dev was not a pre-registered
  endpoint, and half of the GRPO pool was TAT-QA *train* questions while the SFT model had only seen FinQA. The gain may
  come from exposure to TAT-QA-style questions rather than from RL itself; an SFT/RFT control on the same TAT-QA items is
  needed to separate the two.
* **Interpretation (hypothesis, not tested).** On fresh training batches (in-band prompts, sampled at T=1), P rose
  from ~0.63 to ~0.80 and entropy fell about 3x. That fits the policy sharpening toward answers it already favoured (the
  RLVR pattern where pass@k turns into pass@1), which would move greedy accuracy little. This run could not test it: the
  direct test, the final RL-val greedy and sampled scores, was lost, and training-batch sampled P is not comparable to
  greedy dev accuracy. The RL-val headroom (8.25 pts between pass@8 and greedy) is a heuristic ceiling for that
  mechanism, measured on a different distribution, not a bound. The main practical limiter was throughput: ≈130 s per
  128-completion step allowed 59 steps instead of the planned 200.
* **Where the time probably went (back-of-envelope estimate, not profiled).** A GRPO step processed 128/130 ≈ 1.0
  completions/s end to end — barely more than the HF-generation smoke test (0.8/s). The offline pre-pass generated
  28.5 completions/s, which would be ≈ 5 s per step (colocate rollouts at 0.35 GPU memory are likely slower than that,
  so this is a lower bound). Most of the rest is plausibly the policy forward/backward pass over 128 sequences of
  ~1.6k tokens (≈ 200k tokens per step ≈ 1.5–1.6k tokens/s, close to the SFT rate of ≈ 1.8k tokens/s), since each of the
  8 completions re-processes its ~1.5k-token prompt. If so, shared-prefix logprobs, shorter documents, fewer samples
  per prompt or a larger GPU would help more than faster generation; the next run should log per-phase timings first.

**Failure — results payload lost.** The job prints its results (per-item predictions, G3 file, full training log,
pre-pass summary) into the instance log, which the local watcher reads through Vast's log API. From 07:09 UTC log
fetches returned nothing; at 07:54 the watcher reached its time cap and destroyed the instance, and with it the stored
log. What survives is the log tail captured up to 07:09 (`results/cloud/job_log_rl_tail.txt`): every aggregate number
above except the final RL-val score. The cause on Vast's side is unknown (earlier runs also saw stale log copies).
Fixed since: the job now prints an early payload after G1 and another after the final evals, the watcher extracts every
complete payload as it appears, makes one last long fetch before any cap- or status-triggered destroy, never lets a
network error skip the destroy (which retries), reports empty fetches, prices its caps at the listed rate × 1.15 or the
live instance price if higher, and payloads no longer re-ship earlier payloads (tests in `tests/test_vast_payload.py`). The robust fix is persistent storage (a
private HF repo or bucket), which needs a credential.

## 7. Cost model (inference) — API list price vs self-hosted
Workload per FinQA question (measured with the Qwen3.5 tokenizer on dev): **~1,400 prompt tokens** (system +
document + DSL spec), **~30–55 output tokens** in direct mode; reasoning/CoT modes typically add 300–2,000
output tokens (not measured here). Other tokenizers may count ~1.0–1.35x more prompt tokens.

**API (list prices; Claude from Anthropic's model table cached 2026-11-03; OpenAI/Gemini from third-party
snapshots of their pricing pages, unverified — confirm before use).** USD per 1,000 questions:

| model (exact ID to confirm on the day) | $/M in | $/M out | direct (1.4k in + 50 out) | reasoning (1.4k in + 1.5k out) |
|---|---|---|---|---|
| Claude Opus 5.5 (`claude-opus-5-5`) | 4.00 | 20.00 | 6.6 | 35.6 |
| Claude Sonnet 5.5 (`claude-sonnet-5-5`) | 2.00 | 10.00 | 3.3 | 17.8 |
| Claude Haiku 5.5 (`claude-haiku-5-5`) | 0.10 | 0.50 | 0.17 | 0.89 |
| GPT-5.5 (snapshot, unverified) | 5.00 | 30.00 | 8.5 | 52.0 |
| Gemini 3.x Flash (intro price to 2026-12-31, unverified) | 0.75 | 3.75 | 1.2 | 6.7 |

**Self-hosted (estimate = GPU $/h ÷ measured throughput at stated utilization).**
* Measured here (CPU, single stream, batch 1): Qwen3.5-0.8B = 10.3 s/question on 4 vCPU → at an assumed
  $0.20/h for a 4-vCPU instance, **$0.57 per 1,000 questions** — but at 6% accuracy this is not a usable system.
* **Measured, Qwen3.5-9B on 1x A100 40GB, HF `generate`, batch 8, bf16 (unoptimized):** SFT direct = 0.48 s per
  question (≈2.1 questions/s) → at the instance's all-in $0.74/h: **$0.10 per 1,000 questions**. Base direct 0.68 s
  ($0.14/1k); base step-by-step 3.21 s ($0.66/1k). Serving with vLLM/continuous batching would raise throughput
  several-fold (not measured), so these are upper bounds on self-hosted cost at this utilization.

**Implication (measured self-hosted cost vs list API prices):** at ~$0.10/1k questions the fine-tuned 9B is ~33x cheaper
than Claude Sonnet 5.5 direct ($3.3/1k), ~66x cheaper than Opus 5.5 direct ($6.6/1k), and ~350–520x cheaper than
Opus/GPT-class models answering with ~1.5k reasoning tokens — *if* accuracy were comparable, which is untested here.
The advantage is roughly **nil against the cheapest frontier tier** (Claude Haiku 5.5 ≈ $0.17–0.9 per 1k questions). The commercial case therefore requires the specialist to reach
the accuracy of the expensive tiers, or to win on data control/latency — not merely to beat Haiku-tier price.

**Training cost (measured):** 9B QLoRA SFT, 1 epoch = 8.87M tokens in 82.6 min on 1x A100 40GB (~1,790 tokens/s) at
$0.74/h ≈ **$1.0** (2 epochs ≈ $2; the whole job incl. setup and all evaluations was 2.56 h ≈ $1.9).
**Actual spend: $9.92** (Vast.ai credit $10.00 → $0.08; the credit drop is authoritative): $4.69 before the RL run
(below) and ≈ $5.23 for the RL run (§6.2: 5.26 h on 1x A100 PCIe 80GB billed at $1.00/h; the offer listed $0.87/h, and
the watcher's dollar estimate used the listed price, so its time cap, not its dollar cap, ended the run). Approximate breakdown from
instance-hours × rate: main 9B SFT + evals ≈ $1.9; synthetic ablation + 27B baseline ≈ $1.1; two GRPO smoke attempts
≈ $0.8; four failed launches ≈ $0.6 (a China-located host destroyed within minutes, a stuck dataset download, a stuck pip
install, a missing `unzip`); the remainder is storage and rounding.

## 8. Limitations
* **No frontier baselines** (no API keys/budget): every frontier statement is a cost estimate, not an accuracy
  comparison. Published leaderboard numbers are not comparable (different context/retrieval/metrics).
* CPU results use a 0.8B proxy and short budgets; they validate the pipeline and give a small-model data point,
  not evidence about 9B or frontier performance.
* Single seed, single run per configuration; 100-example subsets have ±~9-point CIs.
* FinQA has material label noise: a blind audit of dev found 33 wrong and 8 ambiguous official labels (§4.3); conclusions are unchanged on corrected labels. Train noise (563 flagged items) was not removed for the reported runs.
* Contamination: FinQA is public since 2021; frontier and open models may have seen it. The SEC set (2026 filings)
  is the freshest check but is templated.
* GPU batched decoding (batch 8) can differ from batch-1 decoding on rare near-tie tokens (observed on CPU);
  applied identically to base and SFT.
* Synthetic data quality is only automatically checked; the human audit sheet is unreviewed.
* RL run (§6.2): one seed, 59 steps; per-item predictions, the G3 file and the final RL-val score were lost, so its
  significance statements are bounds from aggregate counts; the TAT-QA gain is confounded with TAT-QA training exposure; no adapter weights were kept.
