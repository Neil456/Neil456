"""Turn the pass@k pre-pass into the GRPO prompt pool, the go/no-go decision (G1) and RFT data.

Inputs : data/rl/candidates.jsonl (scripts/build_rl_candidates.py), the pre-pass JSONL
         (scripts/vllm_generate.py passk, n=8, T=1.0, same settings as the GRPO rollouts) and, for the headroom
         check, a greedy eval of the RL-val prompts (scripts/vllm_generate.py eval).
Outputs: <out>/pool_inband_ids.txt  ordered prompt list consumed by grpo.py (include_ids_file); best band first
         <out>/rft_train.jsonl      up to 2 distinct verified self-generated programs per in-band prompt (RFT arm)
         <out>/gate1.json           band counts, RL-val headroom, GO/NO-GO for GRPO

Band on k_prog = number of the n samples whose executed program is correct (reward v2 P; P implies the
official metric). 0/n prompts give no signal (and are dominated by label errors); n/n prompts give zero
advantage. Priority: 2..n-3 (A) > 1 and n-2 (B) > n-1 (C, filler only). RL-val prompts are never used.
G1 (pre-registered): GO iff in-band (A+B) prompts in the capped pool >= --min-inband AND RL-val headroom (sampled pass@n minus greedy
pass@1, in points) >= --min-headroom.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default="data/rl/candidates.jsonl")
    ap.add_argument("--prepass", required=True)
    ap.add_argument("--val-greedy", default=None, help="greedy eval JSONL on data/rl/rl_val_ids.txt")
    ap.add_argument("--out", default="data/rl")
    ap.add_argument("--target", type=int, default=1600)
    ap.add_argument("--max-per-doc", type=int, default=3)
    ap.add_argument("--max-source-frac", type=float, default=0.6)
    ap.add_argument("--max-subtract-frac", type=float, default=0.10)
    ap.add_argument("--min-inband", type=int, default=800)
    ap.add_argument("--min-headroom", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from finqa.answers import extract_program
    from finqa.eval.metrics import load_jsonl
    from finqa.prompts import format_answer_value

    cands = {c["id"]: c for c in load_jsonl(a.candidates)}
    pre = {r["id"]: r for r in load_jsonl(a.prepass)}
    n = max(r["n"] for r in pre.values())

    def band(k):
        if k == 0 or k == n:
            return None
        if 2 <= k <= n - 3:
            return "A"
        return "C" if k == n - 1 else "B"

    st = Counter()
    for i, r in pre.items():
        c = cands.get(i)
        if c is None:
            continue
        st[f"{'val' if c['rl_val'] else 'train'}_{c['source']}_k{r['k_prog']}"] += 1
    rng = random.Random(a.seed)
    groups = {"A": [], "B": [], "C": []}
    for i, r in sorted(pre.items()):
        c = cands.get(i)
        if c is None or c["rl_val"]:
            continue
        b = band(r["k_prog"])
        if b:
            groups[b].append(c)
    for g in groups.values():
        rng.shuffle(g)
    picked, per_doc, per_src, n_sub = [], Counter(), Counter(), 0
    for b in ("A", "B", "C"):
        for c in groups[b]:
            if len(picked) >= a.target:
                break
            if per_doc[c["doc_key"]] >= a.max_per_doc or per_src[c["source"]] >= a.max_source_frac * a.target:
                continue
            is_sub = c["op_sig"] == "subtract"
            if is_sub and n_sub >= a.max_subtract_frac * a.target:
                continue
            picked.append((b, c))
            per_doc[c["doc_key"]] += 1
            per_src[c["source"]] += 1
            n_sub += is_sub
    ab = [c for b, c in picked if b in "AB"]
    cc = [c for b, c in picked if b == "C"]
    rng.shuffle(ab)
    order = ab + cc   # training may stop on a wall-clock deadline: filler (7/8) goes last
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "pool_inband_ids.txt").write_text("\n".join(c["id"] for c in order) + "\n")

    # RFT data: distinct verified programs (reward v2 == 1.0 AND official prog metric) from in-band prompts
    from finqa.eval.metrics import load_jsonl as _l  # noqa: F401
    src_rows = {}
    for f in ["data/processed/finqa_train.jsonl", "data/processed/tatqa_train_dsl.jsonl"]:
        p = ROOT / f
        if p.exists():
            src_rows.update({r["id"]: r for r in load_jsonl(p)})
    n_rft = 0
    with open(out / "rft_train.jsonl", "w") as f:
        for c in ab:
            r = pre[c["id"]]
            seen = set()
            for s in r["samples"]:
                if s["reward"] != 1.0 or not s["official_prog"] or s["value"] is None:
                    continue
                prog = extract_program(s["text"])
                key = re.sub(r"\s+", "", prog or "").lower()
                if not prog or key in seen or len(seen) >= 2:
                    continue
                seen.add(key)
                ex = json.loads(json.dumps(src_rows[c["id"]]))
                ex["id"] = f"rft:{c['id']}:{len(seen)}"
                ex["source"] = "rft"
                ex["program"] = prog
                ex["answer"] = float(s["value"])
                ex["answer_text"] = format_answer_value(float(s["value"]))
                ex["meta"] = dict(ex["meta"], rft_from=c["id"], program_verified=True)
                f.write(json.dumps(ex) + "\n")
                n_rft += 1

    # RL-val headroom: sampled pass@n (any correct program) vs greedy pass@1 (P under reward v2)
    val_ids = [i for i, c in cands.items() if c["rl_val"] and i in pre]
    pass_n = sum(pre[i]["k_prog"] > 0 for i in val_ids) / max(1, len(val_ids))
    mean_p1_sampled = sum(pre[i]["k_prog"] / pre[i]["n"] for i in val_ids) / max(1, len(val_ids))
    greedy = None
    if a.val_greedy and Path(a.val_greedy).exists():
        from finqa.train.rewards_v2 import score_completion_v2
        g = [r for r in load_jsonl(a.val_greedy) if r["id"] in set(val_ids)]
        greedy = sum(score_completion_v2(r["output"], src_rows[r["id"]])["program_ok"] for r in g) / max(1, len(g))
    p1 = greedy if greedy is not None else mean_p1_sampled
    headroom = 100 * (pass_n - p1)
    n_inband = len(groups["A"]) + len(groups["B"])
    n_pool_ab = len(ab)   # in-band prompts that survived the caps: this is what GRPO actually trains on
    go = n_pool_ab >= a.min_inband and headroom >= a.min_headroom
    gate = {"n": n, "bands_available": {b: len(g) for b, g in groups.items()}, "n_inband_AB": n_inband,
            "n_pool_AB": n_pool_ab,
            "pool_size": len(order), "pool_by_band": dict(Counter(b for b, _ in picked)),
            "pool_by_source": dict(per_src), "pool_subtract_only": n_sub, "rft_examples": n_rft,
            "rl_val_n": len(val_ids), "rl_val_pass_at_n": pass_n, "rl_val_greedy_p1": greedy,
            "rl_val_sampled_p1": mean_p1_sampled, "rl_val_headroom_points": headroom,
            "rule": f"GO iff n_pool_AB >= {a.min_inband} and headroom >= {a.min_headroom} points",
            "GO": go, "k_hist": dict(sorted(st.items()))}
    (out / "gate1.json").write_text(json.dumps(gate, indent=1))
    print(json.dumps({k: v for k, v in gate.items() if k != "k_hist"}, indent=1))


if __name__ == "__main__":
    main()
