# RL environment for FinQA-style numerical reasoning (FinQA-RLVR v1)

Design date 2026-12-02. Built from a multi-agent research + design pass and two independent adversarial reviews
(scratch notes, not in the repo). Every number below was measured locally unless marked *forecast*.

## 1. Task, action, observation
* **Observation (prompt):** the exact evaluation prompt (`finqa.prompts.build_messages`, variant `direct`): untrusted
  document (pre-text, table, post-text) + question, Qwen3.5 chat template, `enable_thinking=False`.
* **Action (completion):** two lines, `Program: <FinQA DSL>` and `Answer: <number | yes | no>`, at most 128 tokens.
  The program is executed by our restricted interpreter (`finqa.dsl`, no `eval`); the executed value is the
  deployed answer (`prog` metric).
* **Episode:** single turn. No tools at generation time; the interpreter runs inside the reward.

## 2. Reward v2 (`src/finqa/train/rewards_v2.py`, 135 adversarial tests in `tests/test_reward_v2.py`)
`R = 0` if any hard gate fails; otherwise `R = 1.0·P·C + 0.5·P·(1−C)`, so `R ∈ {0, 0.5, 1}`.
No credit without a verified program, no grounding bonus, no format credit.

| gate | rule |
|---|---|
| F1 | 0 < length ≤ 400 characters |
| F2 | exactly one `Program:` line then one `Answer:` line; no `<think>`, no `\boxed` |
| G1 | program parses and executes; ≤ 6 steps; no duplicate steps |
| G2 | every literal is a plain ASCII decimal that is a document/question number, `x%` of one, or a whitelisted constant (−1, 1–10, 12, 100, 1e3…1e6, 1e9) |
| G3 | no constant-only step, no self-cancelling step, no identity operand (+0, ×1, ÷1), no dead step, no round-trip padding (`add(x, 2), subtract(#0, 2)`), no dataflow padding (a step whose value depends on a single document number or table-op result and equals it, e.g. `multiply(x, 2), multiply(#0, 5), divide(#1, 10)`) |
| G4 | `greater()` only on document literals / refs, never two years |

* **P (program correct):** executed value within max(1e-5·|g|, 1.5e-5) of gold AND within the official 1%
  tolerance (gold labels equal exact program execution to ≤ 1e-6), no percent/fraction canonicalisation. Hence **P ⇒ official `prog` metric** (0 violations on all gold programs, 30,248 perturbed
  programs and the 883 stored SFT dev outputs).
* **C (stated answer consistent):** the Answer agrees with the program's own value (0.1%, or correctly rounded
  within 1%). `X%` means X/100 and is accepted only on explicit percent/ratio items.

Red-team history: v1 (`rewards.py`, kept for reproducibility) paid 1.2 for `add(const_-0.03219, const_0)`, accepted
wrong cells within its 1% tolerance on 583 train items, and gave 0.5 for answer-only guesses. The first v2 still
accepted ×100 convention flips (4,495 train items scored P=1 that the official metric rejects) and grounded
round-trip padding; a second review found that the 0.1% tolerance still accepted wrong cells (185 items), that
 tiny golds (|g| < 1.5e-3) made the absolute floor looser than the official metric, and dataflow padding. All are
closed and pinned by tests.

Monitors logged every step (weight 0): `program_ok`, `answer_consistent`, `official_prog`, `gate_fail`,
`sign_flip`, `p_not_official`. Tripwire: training stops if `p_not_official` is ever > 0.

## 3. Data (`scripts/build_rl_candidates.py` → `data/rl/`)
Sources, train splits only: FinQA train (MIT; HF card CC BY 4.0) and TAT-QA train arithmetic converted to the DSL
(`src/finqa/data/tatqa_dsl.py`; 5,519/5,538 convert and verify; CC BY 4.0, attribution: Zhu et al., ACL 2021).

Exclusions (counts in `data/rl/candidates_stats.json`): 563 flagged FinQA labels, leak rows, yes/no, zero gold,
×100 percent-number golds, TAT percentage-point conversions, decrease/decline-magnitude questions (sign convention
is a coin flip in the labels; TAT-QA signed 'increase / (decrease)' questions are kept), prompts > 2,048 tokens, tables that near-duplicate any evaluation table (≥ 50% of
informative numeric rows found in FinQA dev/test, TAT-QA dev/test or SEC-fresh tables), tables whose informative
numbers are ≥ 60% contained in one evaluation table (same company for FinQA, e.g. adjacent-year filings) or ≥ 75% in
one FinanceBench evidence document, and items whose own gold
does not score 1.0 under reward v2.

Result: 4,709 pre-pass candidates (FinQA hard 809 / mid 1,200 / easy 300; TAT-QA hard 1,300 / mid 900 /
easy 200, 1-step subtract capped) + 400 **RL-val** prompts on held-out documents (never trained on).

Rejected sources (with reasons in the research notes): DocFinQA (contains FinQA dev/test pages), MultiHiertt
(FinTabNet page overlap with FinQA eval, ~12% templated nonsense), ConvFinQA (97% duplicates FinQA train programs),
FinanceReasoning / BizBench test (contain FinQA test), Fino1 / FinCoT / cerebras CoT (non-commercial and/or GPT-4o
distilled), TAT-HQA (deferred: same tables as TAT-QA under different ids; needs content-keyed dedup).

## 4. Difficulty filter (pre-pass, `scripts/vllm_generate.py passk` + `scripts/build_rl_pool.py`)
8 samples per candidate from the SFT model at T=1.0 (the GRPO rollout settings). Band on k = #samples with P=1:
k ∈ 2..5 first, then 1 and 6, then 7 as filler; never 0/8 (no signal, mostly label errors) or 8/8 (zero
advantage; 37% of prompts in the earlier smoke run). Caps: ≤ 3 prompts per document, ≤ 60% per source, ≤ 10%
1-step subtract. The same pass writes `rft_train.jsonl` (≤ 2 distinct verified self-generated programs per in-band
prompt) for the RFT fallback arm.

## 5. Algorithm (`configs/grpo_rl_9b_a100.yaml`, TRL 1.19 `GRPOTrainer`)
Merged SFT model + fresh LoRA r16/α32; vLLM colocate rollouts (0.35 GPU memory); G = 8, 16 prompts × 8 = 128
completions per step; fully on-policy (`num_iterations=1`); `loss_type=dapo`, `beta=0`, `epsilon_high=0.28`,
`scale_rewards=batch`; lr 1e-5 constant (5 warm-up steps); prompts ≤ 2,048 tokens; completions ≤ 128 tokens.
Training stops at a wall-clock deadline derived from the remaining budget; the last checkpoint is used
(pre-registered; no checkpoint selection on any evaluation set).

## 6. Gates (pre-registered)
* **G0 toolchain:** re-save the base model and run vLLM on 20 prompts; 2-step GRPO with vLLM colocate. vLLM
  failure → SFT re-creation + HF evals only; colocate failure → RFT arm.
* **G1 signal:** GRPO only if ≥ 800 in-band prompts survive the pool caps AND RL-val headroom (sampled pass@8 − greedy pass@1) ≥ 4 points;
  otherwise the RFT arm.
* **G3 adoption** (`scripts/gonogo.py`): FinQA dev `prog` (official labels) one-sided exact McNemar p < 0.05 vs the
  re-created step-0 model, AND guards (fail closed if a set is missing): corrected-label dev net > 0, SEC fresh
  prog/raw net ≥ −3, FinanceBench prog net ≥ −2. GRPO is the primary arm; the RFT arm is exploratory whenever GRPO
  ran (reported, never adopted). If adopted, FinQA **test** is run once (step 0 and final) as the confirmatory result.

## 7. What it can and cannot fix (forecast)
Targets (SFT dev error analysis): wrong evidence cell/row/year (51 errors), missing steps (30), scale ×1000/×1e6
(12), operation semantics (14), stated-answer arithmetic (17), part of wrong-plan errors (31). Cannot fix: label
noise (59 of 212 errors sit on noisy items), the ×100 percent-number and decrease-sign label conventions,
FinanceBench DSL coverage (extraction needs an identity op; long formulas exceed 6 steps). RLVR mostly converts
pass@k into pass@1 (Yue et al. 2025), so the measured pass@8 headroom bounds the gain. Minimum detectable gain on
FinQA dev (883) is about +1.6–2.0 points; a real but smaller gain may not reach significance.

## 8. First run (2026-12-02; details and tables in `REPORT.md` §6.2)
G0 passed; the re-created SFT model scored FinQA dev prog 77.80 (step 0). Pre-pass: 40,872 samples in 24 min; bands
A 1,224 / B 860 / C 1,054; pool 1,600 (A 1,156, B 444; FinQA 798, TAT-QA 802). RL-val pass@8 93.0 vs greedy 84.75 →
headroom 8.25 → G1 GO. GRPO ran 59 steps (≈130 s/step; deadline-stopped). Training batches: P 0.63 → 0.80, gate failures
10.7% → 1.0%, entropy ~3x lower, `p_not_official` 0 at all 12 logged steps (tripwire never fired). Greedy evals (step 0 → step 59): FinQA dev 77.80 → 78.37
(net +5/883; G3 could not be computed — per-item results lost — and could only have passed
if exactly 5 items changed; treated as not adopted), SEC fresh 96.70 → 96.70, FinanceBench 57.69 → 63.46 (+3/52), TAT-QA dev
81.31 → 85.08 (exploratory; confounded with TAT-QA train exposure). Per-item results were lost with the instance (log
transport); the job and watcher now emit/extract early payloads and fetch once more before a cap- or status-triggered destroy.

Lessons: (1) end-to-end throughput (≈1.0 completions/s) was barely above the HF-generation smoke test, so generation is
probably not the bottleneck; a back-of-envelope estimate (not profiled) points at the forward/backward pass over 8 copies
of a ~1.5k-token prompt; (2) entropy and sampled P on in-band training prompts moved far more than greedy dev accuracy,
which fits sharpening but was not tested (the final RL-val scores were lost);
(3) the TAT-QA movement needs an SFT/RFT-on-the-same-items control before it can be attributed to RL.
