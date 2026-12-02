"""Build the RL candidate pool (pre-pass input) and the document-level RL-val holdout.  CPU only, free.

Sources (train splits only):
  * FinQA train        data/processed/finqa_train.jsonl      MIT (czyssrs/FinQA@0f16e28; HF card: CC BY 4.0)
  * TAT-QA train, DSL  data/processed/tatqa_train_dsl.jsonl  CC BY 4.0, attribution required (NExTplusplus/TAT-QA@870accc)

Exclusions (each counted in data/rl/candidates_stats.json):
  flagged FinQA labels (data/labels/finqa_train_flagged_ids.txt), leak_doc/leak_table, no/unverified program,
  yes/no items, zero gold, gold in the x100 percent-NUMBER convention (gold program ends with multiply(#k, 100)),
  TAT pct_points / ungrounded conversions, decrease/decline-magnitude questions (sign convention is a coin flip
  in the labels), prompts > --max-prompt-tokens, near-duplicate tables of any evaluation set (>= 50% of the
  table's numeric rows found in FinQA dev/test, TAT-QA dev/test or SEC-fresh tables), and items whose own gold
  program + canonical answer does not score exactly 1.0 under reward v2 (finqa.train.rewards_v2).

Outputs:
  data/rl/candidates.jsonl   one row per candidate: id, source, stratum, steps, evidence, op_sig, scale_const,
                             from_to, ntok, doc_key, rl_val, license
  data/rl/candidates_ids.txt all candidate ids (train sample + RL-val), the pre-pass input
  data/rl/rl_val_ids.txt     held-out RL-val prompts (documents with sha1(doc_key) % 10 == 0; never trained on)
  data/rl/candidates_stats.json

Usage: PYTHONPATH=src python scripts/build_rl_candidates.py [--tokenizer Qwen/Qwen3.5-0.8B --revision <sha>]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from finqa import dsl  # noqa: E402
from finqa.prompts import build_messages, format_answer_value  # noqa: E402
from finqa.train.rewards_v2 import score_completion_v2  # noqa: E402

P = ROOT / "data/processed"
OUT = ROOT / "data/rl"
# evaluation / held-out data that must never enter RL training (checked by tests/test_rl_pool.py)
FORBIDDEN_FILES = ["finqa_dev.jsonl", "finqa_test.jsonl", "finqa_dev_corrected.jsonl", "tatqa_dev.jsonl",
                   "tatqa_test.jsonl", "tatqa_dev_dsl.jsonl", "convfinqa_dev.jsonl", "financebench_eval.jsonl",
                   "sec_fresh_eval.jsonl"]
LICENSE = {"finqa": "MIT (czyssrs/FinQA@0f16e28); HF card ibm-research/finqa: CC BY 4.0",
           "tatqa": "CC BY 4.0, attribution: Zhu et al. ACL 2021 (NExTplusplus/TAT-QA@870accc)"}
DEC = re.compile(r"\b(decrease[sd]?|decline[sd]?|drop(?:ped|s)?|reduction|reduced|fell|fall)\b", re.I)
# TAT-QA 'increase / (decrease) in X from Y1 to Y2' questions have a consistent signed convention (later - earlier):
# they train the sign/direction skill and are kept; FinQA 'percentage decrease' magnitude questions are not.
SIGNED_CHANGE = re.compile(r"increase\s*\.?/\s*\(?\s*decrease\)?", re.I)
FROM_TO = re.compile(r"\bfrom\b.{1,60}\bto\b", re.I)
NUM = re.compile(r"-?\(?\$?\d[\d,]*\.?\d*\)?")
# pre-pass sample sizes per (source, stratum); 'all' strata are taken whole
SAMPLE = {("finqa", "hard"): None, ("finqa", "mid"): 1200, ("finqa", "easy"): 300,
          ("tatqa", "hard"): 1300, ("tatqa", "mid"): 900, ("tatqa", "easy"): 200}
RL_VAL_MAX = 400


def load(name):
    return [json.loads(l) for l in open(P / name)]


def row_fingerprints(table) -> list[tuple]:
    out = []
    for row in table or []:
        nums = []
        for cell in row[1:]:
            for t in NUM.findall(str(cell)):
                t = t.replace("$", "").replace(",", "").replace("(", "-").replace(")", "")
                try:
                    nums.append(round(abs(float(t)), 4))
                except ValueError:
                    pass
        # ignore header-like rows made only of years / day-of-month / small counters (shared by many tables)
        informative = [x for x in nums if not (x == int(x) and (x <= 31 or 1900 <= x <= 2100))]
        if len(nums) >= 3 and informative:
            out.append(tuple(nums))
    return out


def eval_fingerprints() -> set[tuple]:
    fp = set()
    for name in ["finqa_dev.jsonl", "finqa_test.jsonl", "tatqa_dev.jsonl", "tatqa_test.jsonl", "sec_fresh_eval.jsonl"]:
        if (P / name).exists():
            for r in load(name):
                fp.update(row_fingerprints(r["context"].get("table")))
    return fp


def near_dup_of_eval(table, fp: set) -> bool:
    rows = row_fingerprints(table)
    return bool(rows) and sum(r in fp for r in rows) / len(rows) >= 0.5


def informative_numbers(text: str) -> set[float]:
    out = set()
    for t in NUM.findall(text):
        t = t.replace("$", "").replace(",", "").replace("(", "").replace(")", "").lstrip("-")
        try:
            x = round(abs(float(t)), 4)
        except ValueError:
            continue
        if x == int(x) and (x <= 31 or 1900 <= x <= 2100) or x == 100.0:
            continue
        out.add(x)
    return out


def table_numbers(r) -> set[float]:
    return informative_numbers("\n".join(" ".join(str(c) for c in row[1:]) for row in r["context"].get("table") or []))


def eval_number_sets() -> list[tuple[str, str, set]]:
    """(kind, key, numbers) for every evaluation document: FinQA dev/test tables (key = ticker), TAT-QA dev/test
    tables, FinanceBench evidence text (no tables; key = company)."""
    out = []
    for name, kind in [("finqa_dev.jsonl", "finqa"), ("finqa_test.jsonl", "finqa"), ("tatqa_dev.jsonl", "tatqa"),
                       ("tatqa_test.jsonl", "tatqa"), ("financebench_eval.jsonl", "fb")]:
        if not (P / name).exists():
            continue
        seen = set()
        for r in load(name):
            if r["document_id"] in seen:
                continue
            seen.add(r["document_id"])
            if kind == "fb":
                txt = "\n".join(r["context"].get("pre_text") or []) + "\n".join(r["context"].get("post_text") or [])
                nums = informative_numbers(txt)
            else:
                nums = table_numbers(r)
            if nums:
                out.append((kind, r["document_id"].split("/")[0], nums))
    return out


def contained_in_eval(r, source, ev_sets) -> bool:
    """>= 60% of the candidate table's informative numbers (>= 4 of them) inside ONE evaluation table of the same
    company (FinQA; adjacent-year filings) or any TAT-QA dev/test table; or >= 75% (>= 10 numbers) inside one
    FinanceBench evidence document."""
    nums = table_numbers(r)
    if len(nums) < 4:
        return False
    ticker = r["document_id"].split("/")[0]
    for kind, key, ev in ev_sets:
        frac = len(nums & ev) / len(nums)
        if kind == "finqa" and source == "finqa" and key == ticker and frac >= 0.6:
            return True
        if kind == "tatqa" and frac >= 0.6:
            return True
        if kind == "fb" and len(nums) >= 10 and frac >= 0.75:
            return True
    return False


def doc_key(r) -> str:
    """Canonical document key: hash of the normalised table cells + first paragraph (ids differ across releases)."""
    t = "\n".join("|".join(" ".join(str(c).lower().split()) for c in row) for row in r["context"].get("table") or [])
    pre = " ".join(" ".join(r["context"].get("pre_text") or []).lower().split())[:300]
    return hashlib.sha1((t + "\n" + pre).encode()).hexdigest()[:16]


def gold_ok(r) -> bool:
    t = f"Program: {r['program']}\nAnswer: {format_answer_value(r['answer'])}"
    return score_completion_v2(t, r)["reward"] == 1.0


def features(r, source):
    steps = dsl.parse_program(r["program"])
    ops = "-".join(s.op for s in steps)
    if source == "finqa":
        keys = list((r["meta"].get("gold_inds") or {}).keys())
        has_t = any(k.startswith("table") for k in keys)
        has_x = any(k.startswith("text") for k in keys)
        evidence = "table+text" if has_t and has_x else ("text" if has_x else "table")
    else:
        evidence = {"table-text": "table+text"}.get(r["meta"].get("answer_from"), r["meta"].get("answer_from") or "table")
    scale = bool(re.search(r"const_1000\b|const_1000000\b", r["program"]))
    hard = len(steps) >= 3 or evidence == "table+text" or scale
    mid = len(steps) == 2 or evidence == "text"
    return {"steps": len(steps), "op_sig": ops, "evidence": evidence, "scale_const": scale,
            "from_to": bool(FROM_TO.search(r["question"])),
            "stratum": "hard" if hard else ("mid" if mid else "easy")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="Qwen/Qwen3.5-0.8B")   # same tokenizer as Qwen3.5-9B
    ap.add_argument("--revision", default="2fc06364715b967f1860aea9cf38778875588b17")
    ap.add_argument("--max-prompt-tokens", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer, revision=a.revision)

    def ntok(r):
        t = tok.apply_chat_template(build_messages(r, "direct"), tokenize=False, add_generation_prompt=True,
                                    enable_thinking=False)
        return len(tok(t, add_special_tokens=False)["input_ids"])

    flagged = {l.strip() for l in open(ROOT / "data/labels/finqa_train_flagged_ids.txt") if l.strip()}
    fp = eval_fingerprints()
    ev_sets = eval_number_sets()
    st, cands = Counter(), []
    for source, fname in [("finqa", "finqa_train.jsonl"), ("tatqa", "tatqa_train_dsl.jsonl")]:
        assert fname not in FORBIDDEN_FILES
        for r in load(fname):
            st[f"{source}_loaded"] += 1
            m = r["meta"]

            def drop(why):
                st[f"{source}_drop_{why}"] += 1

            if r["split"] != "train":
                drop("not_train"); continue
            if r["id"] in flagged:
                drop("flagged_label"); continue
            if m.get("leak_doc") or m.get("leak_table"):
                drop("leak"); continue
            if not r.get("program") or not m.get("program_verified", True):
                drop("no_program"); continue
            if isinstance(r["answer"], str):
                drop("yes_no"); continue
            if r["answer"] == 0:
                drop("zero_gold"); continue
            try:
                steps = dsl.parse_program(r["program"])
            except dsl.DSLError:
                drop("unparseable"); continue
            if steps and steps[-1].op == "multiply" and any(x.strip() in ("const_100", "100") for x in steps[-1].args):
                drop("x100_percent_number_gold"); continue
            if source == "tatqa":
                conv = m.get("dsl_conversion", {})
                if conv.get("outcome") in ("pct_points", "round_ok_pct_points"):
                    drop("pct_points"); continue
                if not conv.get("grounded", False):
                    drop("ungrounded"); continue
            if DEC.search(r["question"]) and not (source == "tatqa" and SIGNED_CHANGE.search(r["question"])):
                drop("decrease_sign_ambiguous"); continue
            if near_dup_of_eval(r["context"].get("table"), fp):
                drop("near_dup_eval_table"); continue
            if contained_in_eval(r, source, ev_sets):
                drop("numbers_contained_in_eval_doc"); continue
            if not gold_ok(r):
                drop("gold_fails_reward_v2"); continue
            n = ntok(r)
            if n > a.max_prompt_tokens:
                drop("too_long"); continue
            f = features(r, source)
            dk = doc_key(r)
            row = {"id": r["id"], "source": source, **f, "ntok": n, "doc_key": dk,
                   "rl_val": int(hashlib.sha1(dk.encode()).hexdigest(), 16) % 10 == 0, "license": LICENSE[source]}
            st[f"{source}_kept_{f['stratum']}"] += 1
            cands.append(row)

    rng = random.Random(a.seed)
    train_c = [c for c in cands if not c["rl_val"]]
    val_c = [c for c in cands if c["rl_val"]]
    picked = []
    for (src, stratum), n in SAMPLE.items():
        pool = sorted([c for c in train_c if c["source"] == src and c["stratum"] == stratum], key=lambda c: c["id"])
        if src == "tatqa" and stratum == "easy":  # 1-step subtract is ~39% of TAT-QA: keep it rare
            pool = [c for c in pool if c["op_sig"] != "subtract"] + \
                   [c for c in pool if c["op_sig"] == "subtract"][: max(0, (n or 0) // 4)]
        rng.shuffle(pool)
        picked += pool if n is None else pool[:n]
        st[f"sampled_{src}_{stratum}"] = len(pool) if n is None else min(n, len(pool))
    val_c.sort(key=lambda c: c["id"])
    rng.shuffle(val_c)
    val_c = val_c[:RL_VAL_MAX]
    picked.sort(key=lambda c: c["id"])
    rng.shuffle(picked)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "candidates.jsonl", "w") as f:
        for c in picked + val_c:
            f.write(json.dumps(c) + "\n")
    (OUT / "rl_val_ids.txt").write_text("\n".join(c["id"] for c in val_c) + "\n")
    (OUT / "candidates_ids.txt").write_text("\n".join(c["id"] for c in picked + val_c) + "\n")  # pre-pass input
    st["candidates_train"] = len(picked)
    st["rl_val"] = len(val_c)
    st["mean_ntok_train"] = round(sum(c["ntok"] for c in picked) / max(1, len(picked)), 1)
    (OUT / "candidates_stats.json").write_text(json.dumps(dict(sorted(st.items())), indent=1))
    print(json.dumps(dict(sorted(st.items())), indent=1))


if __name__ == "__main__":
    main()
