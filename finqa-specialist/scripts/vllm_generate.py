"""vLLM generation for evaluation (greedy) and pass@k pre-passes (sampled), scored with the repo's evaluator.

Prompts are the exact evaluation prompts (finqa.prompts.build_messages, variant "direct", Qwen chat template with
enable_thinking=False), identical to finqa.eval.runner and to the GRPO rollouts.

  # greedy eval -> runner-compatible preds JSONL + .summary.json
  python scripts/vllm_generate.py eval --model /workspace/merged_sft --label q35-9b_rl0 \
      --data data/processed/finqa_dev.jsonl --out results/preds/q35-9b_rl0_direct_finqa_dev.jsonl
  # pass@k pre-pass over the RL candidates (n samples at T=1.0, same settings as the GRPO rollouts)
  python scripts/vllm_generate.py passk --model /workspace/merged_sft --n 8 --temperature 1.0 --max-tokens 128 \
      --data data/processed/finqa_train.jsonl data/processed/tatqa_train_dsl.jsonl \
      --ids-file data/rl/candidates_ids.txt --out results/rl/prepass.jsonl

Test splits are refused unless --final-test is given.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["eval", "passk"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", default=None, help="model label stored in eval records")
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--ids-file", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--max-model-len", type=int, default=4608)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--final-test", action="store_true")
    a = ap.parse_args()

    from finqa.eval.metrics import load_jsonl, summarize
    from finqa.eval.scoring import score_output
    from finqa.prompts import build_messages
    from finqa.train.rewards_v2 import score_completion_v2

    rows = []
    for f in a.data:
        rows += load_jsonl(f)
    if any(r.get("split") == "test" for r in rows) and not a.final_test:
        sys.exit("refusing to run on a test split without --final-test")
    if a.ids_file:
        want = [l.strip() for l in open(a.ids_file) if l.strip()]
        by = {r["id"]: r for r in rows}
        missing = [i for i in want if i not in by]
        if missing:
            sys.exit(f"{len(missing)} ids not found, e.g. {missing[:3]}")
        rows = [by[i] for i in want]

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(a.model)
    prompts, keep, skipped = [], [], 0
    for r in rows:
        t = tok.apply_chat_template(build_messages(r, "direct"), tokenize=False, add_generation_prompt=True,
                                    enable_thinking=False)
        ids = tok(t, add_special_tokens=False)["input_ids"]
        mt = a.max_tokens or (160 if a.mode == "eval" else 128)
        if len(ids) + mt > a.max_model_len:
            skipped += 1
            continue
        prompts.append({"prompt_token_ids": ids})
        keep.append(r)
    print(f"[vllm] {a.mode}: {len(keep)} prompts ({skipped} skipped as too long)", flush=True)
    llm = LLM(model=a.model, dtype="bfloat16", max_model_len=a.max_model_len, seed=a.seed,
              gpu_memory_utilization=a.gpu_memory_utilization, enable_prefix_caching=True)
    if a.mode == "eval":
        sp = SamplingParams(temperature=0.0, max_tokens=a.max_tokens or 160, n=1)
    else:
        sp = SamplingParams(temperature=a.temperature if a.temperature is not None else 1.0, top_p=1.0,
                            max_tokens=a.max_tokens or 128, n=a.n)   # engine-level seed (LLM(seed=...))
    t0 = time.time()
    outs = llm.generate(prompts, sp)
    wall = time.time() - t0
    n_out = sum(len(o.outputs) for o in outs)
    print(f"[vllm] generated {n_out} completions in {wall:.0f}s ({n_out / max(wall, 1e-9):.1f}/s)", flush=True)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    recs = []
    with open(out, "w") as f:
        for r, p, o in zip(keep, prompts, outs):
            if a.mode == "eval":
                c = o.outputs[0]
                rec = {"id": r["id"], "model": a.label or a.model, "variant": "direct", "engine": "vllm-greedy",
                       "output": c.text, "input_tokens": len(p["prompt_token_ids"]), "output_tokens": len(c.token_ids),
                       "finish_reason": c.finish_reason, "latency_s": wall / max(len(keep), 1)}
                rec.update(score_output(r, c.text))
                recs.append(rec)
            else:
                samples = []
                for c in o.outputs:
                    s = score_completion_v2(c.text, r)
                    so = score_output(r, c.text)
                    samples.append({"text": c.text, "reward": s["reward"], "P": s["program_ok"],
                                    "C": s["answer_consistent"], "reason": s["reason"].split(":")[0],
                                    "official_prog": bool(so.get("prog_correct")), "raw": bool(so.get("correct")),
                                    "value": so.get("program_value"), "finish": c.finish_reason})
                vals = Counter(str(x["value"]) for x in samples)
                rec = {"id": r["id"], "n": len(samples), "k_prog": sum(x["P"] for x in samples),
                       "k_full": sum(x["reward"] == 1.0 for x in samples),
                       "k_official": sum(x["official_prog"] for x in samples),
                       "k_raw": sum(x["raw"] for x in samples), "distinct_values": len(vals),
                       "gate_reasons": dict(Counter(x["reason"] for x in samples)), "samples": samples}
            f.write(json.dumps(rec, default=str) + "\n")
    if a.mode == "eval":
        summary = summarize(recs)
        summary.update({"engine": "vllm-greedy", "model": a.label or a.model, "skipped_too_long": skipped,
                        "wall_s": wall})
        Path(str(out) + ".summary.json").write_text(json.dumps(summary, indent=2))
        print(f"[vllm] {out.name}: raw {summary.get('correct', {}).get('mean')}, "
              f"prog {summary.get('prog_correct', {}).get('mean')} (n={summary.get('n')})", flush=True)
    else:
        print(f"[vllm] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
