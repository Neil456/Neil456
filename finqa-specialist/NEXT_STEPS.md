# NEXT_STEPS — exact commands, blockers, and the next highest-value experiment

## Status (2026-12-02)
* Done: data pipeline + leakage checks, verified evaluator, runner; 0.8B CPU baseline + LoRA SFT; **9B QLoRA SFT on a
  rented A100** with full FinQA-dev / SEC-fresh / FinanceBench evaluation; synthetic-data ablation at 9B; Qwen3.8-27B
  4-bit baseline; GRPO smoke test at 9B; **RLVR environment** (reward v2 with 135 adversarial tests, FinQA + TAT-QA
  train pool with decontamination, pass@8 difficulty banding, pre-registered gates; `docs/RL_ENVIRONMENT.md`) and **one
  full GRPO run** (REPORT §6.2): 59 steps, FinQA dev prog 77.80 → 78.37 — not adopted; TAT-QA dev 81.3 → 85.1
  (exploratory). 232 tests pass.
* GPU spend **$9.92 of the $10 Vast credit** ($0.08 left); all instances destroyed. Results: `REPORT.md`,
  `results/summary.md`, `results/paired_comparisons.json`, `results/cloud/job_log_rl_tail.txt`. Draft PR: Neil456/Neil456#2.

## Blockers (need a human decision)
1. **Frontier baselines (GPT / Claude / Gemini) — pending.** Need API keys + a small budget (≈$1–5 per model for
   val100). The runner refuses paid runs without `--allow-paid --max-usd`. This is the comparison that answers the
   commercial question; nothing in REPORT claims frontier parity.
2. **Vast.ai key rotation.** The key used tonight was pasted in chat; rotate it (the user planned to). It is stored only
   in `~/.config/vastai/vast_api_key` inside this ephemeral container and is not in the repository.
3. **Human review of synthetic data** (`docs/SYNTH_AUDIT.md`, 25 samples) before scaling synthetic data.
4. **More GPU budget** is needed for any further GPU experiment (the credit is spent). A repeat of the RL run with the
   fixes below costs ≈ $6–8 at $1.00/h for an 80 GB A100.
5. **Persistent result storage.** The RL run's per-item predictions were lost because results travel only through the
   instance log. A private HF repo or bucket (needs a write token as a Vast secret, not in this repo) would also keep the
   adapters. The scripts now print early payloads and fetch once more before any cap-triggered destroy, which reduces
   but does not remove the risk.
6. The fine-tuned 9B adapter was not retrieved (instance destroyed after evaluation; the log channel cannot carry ~200 MB).
   Re-create with the command below (~$1) on a host where you can keep the files (persistent volume or a private HF repo,
   which needs an HF token).

## Reproduce
```bash
cd finqa-specialist
make setup download data synth sec      # environment, raw data at pinned commits, canonical data, synthetic pilot, SEC set
make test                               # 83 tests
bash scripts/cpu_queue.sh               # CPU: overfit smoke, 0.8B SFT, selection, paired evals, synth ablation, 2B baseline
# GPU (Vast.ai; needs ~/.config/vastai/vast_api_key; key is sent as a query parameter because the agent proxy strips
# Authorization headers). plan = no spend; launch refuses if worst case > --max-usd; watch fetches results + destroys.
python scripts/cloud/vast_run.py plan --gpus "A100 SXM4" --max-usd 8
python scripts/cloud/vast_run.py launch --confirm --gpus "A100 SXM4" --max-usd 8            # 9B SFT + evals (bundle mode)
python scripts/cloud/vast_run.py watch
python scripts/cloud/vast_run.py launch --confirm --clone --job scripts/cloud/vast_job_b.sh \
       --payload-dir results/cloud/payload_b --gpus "A100 SXM4" --max-usd 5.4 --max-hours 4   # ablation + 27B baseline
python scripts/cloud/vast_run.py watch --payload-dir results/cloud/payload_b
python scripts/rescore_payload.py results/cloud/payload      # rescore with the local evaluator
python scripts/make_tables.py                                # results/summary.md + paired comparisons
```
Lessons encoded in the scripts: exclude hosts where HF/GitHub are blocked; network preflight + timeouts on every
download; sparse FinanceBench checkout (its repo holds ~360 PDFs); Vast env ≤32KB and onstart ≤16KB (bundle split, or
clone the pushed branch); the logs API returns `temp_download_url` and reuses one S3 key per instance (wait before
reading); never place API keys on the rented host.

## Frontier baselines (prepared)
```bash
export FINQA_ANTHROPIC_API_KEY=...   # never commit
python -m finqa.eval.runner --adapter anthropic --model claude-sonnet-5-5 --price-in 2 --price-out 10 \
  --data data/processed/finqa_dev.jsonl --ids-file results/subsets/finqa_dev_val300.txt --variant direct --max-new-tokens 512 \
  --allow-paid --max-usd 5 --out results/preds/claude-sonnet-5-5_direct_val300.jsonl
# also: --adapter openai_compat --base-url https://api.openai.com/v1 (host must be allowed) and --adapter gemini
```
Give frontier models the same interpreter (score `prog`) for a matched-tool comparison; report raw and assisted
separately. Verify exact model IDs and prices on the providers' pages on the day.

## Next highest-value experiments (in order)
1. **Frontier comparison** on FinQA dev val300 + SEC fresh with matched prompt/tools (≈$5–15 total). Decides whether
   "comparable accuracy at ≥30x lower cost" holds.
2. **Separate "TAT-QA data" from "RL" (cheap, decisive for the +3.8 TAT-QA dev movement).** SFT on FinQA train + the
   same TAT-QA train items (or RFT on the 2,050 verified self-generated programs the pre-pass already produced:
   `data/rl/rft_train.jsonl` is rebuilt by `scripts/build_rl_pool.py`), then evaluate on FinQA dev and TAT-QA dev.
   If SFT/RFT matches GRPO, the gain is data, not RL. ≈ $2 on one A100.
3. **GRPO, second attempt, only if 2 leaves room.** The first run was limited by step time (122 s for 128 completions,
   dominated by the forward/backward pass over long prompts, not by generation). Options, cheapest first: 4 samples per
   prompt instead of 8 with 32 prompts per step (same compute, more prompts), drop table-irrelevant pre/post text to
   halve prompt length, Liger/fused-loss kernels, and an H100 (~1.6–2x). Keep the pre-registered gates; run the job with
   the fixed payload transport (`scripts/cloud/vast_job_rl.sh`, `scripts/cloud/vast_run.py`) and persistent storage.
   Expect at most a few points on FinQA dev (RL-val headroom 8.25 pts between pass@8 and greedy bounds it).
4. **Program-execution deployment**: serve the executed-program answer (FinQA dev 77.8%, SEC 96.7%); fall back to the
   stated answer when the program fails.
5. Serve with vLLM to measure real throughput and $/1k questions (vLLM greedy evals generated 6–19 answers/s on one
   A100 80GB, excluding model load; the $0.10/1k figure is an HF batch-8 upper bound).
6. Only after a configuration is frozen and adopted on dev: run the FinQA **test** split once (`--final-test`).

## RL run: reproduce
```bash
make data && python scripts/build_rl_candidates.py      # data/rl/candidates*.jsonl, rl_val_ids.txt (no GPU)
python scripts/cloud/vast_run.py launch --confirm --clone --job scripts/cloud/vast_job_rl.sh --image vllm/vllm-openai:v0.30.0 \
       --min-cuda 13.0 --min-gpu-ram 80 --label finqa-rl --payload-dir results/cloud/payload_rl --max-usd <cap> --max-hours <h>
python scripts/cloud/vast_run.py watch --payload-dir results/cloud/payload_rl --poll 240
```
