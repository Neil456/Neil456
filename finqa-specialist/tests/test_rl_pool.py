"""Leakage / quality guards on the RL candidate pool (data/rl/), built by scripts/build_rl_candidates.py."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data/processed"
RL = ROOT / "data/rl"
pytestmark = pytest.mark.skipif(not (RL / "candidates.jsonl").exists() or not (P / "finqa_train.jsonl").exists(),
                                reason="run `make data` and scripts/build_rl_candidates.py first")


def load(p):
    return [json.loads(l) for l in open(p)]


@pytest.fixture(scope="module")
def cands():
    return load(RL / "candidates.jsonl")


@pytest.fixture(scope="module")
def examples():
    ex = {}
    for f in ["finqa_train.jsonl", "tatqa_train_dsl.jsonl"]:
        if (P / f).exists():
            ex.update({r["id"]: r for r in load(P / f)})
    return ex


def test_ids_unique_and_resolvable(cands, examples):
    ids = [c["id"] for c in cands]
    assert len(ids) == len(set(ids))
    assert all(i in examples for i in ids)


def test_only_train_split(cands, examples):
    assert all(examples[c["id"]]["split"] == "train" for c in cands)


def test_no_eval_document_or_question(cands, examples):
    from finqa.data.build import norm_q
    ev_docs, ev_q = set(), set()   # generic questions recur across documents: compare (question, document) pairs
    for f in ["finqa_dev.jsonl", "finqa_test.jsonl", "tatqa_dev.jsonl", "tatqa_test.jsonl", "sec_fresh_eval.jsonl",
              "financebench_eval.jsonl"]:
        if (P / f).exists():
            for r in load(P / f):
                ev_docs.add(r["document_id"])
                ev_q.add((norm_q(r["question"]), r["document_id"]))
    for c in cands:
        r = examples[c["id"]]
        assert r["document_id"] not in ev_docs, c["id"]
        assert (norm_q(r["question"]), r["document_id"]) not in ev_q, c["id"]


def test_no_near_duplicate_eval_tables(cands, examples):
    sys.path.insert(0, str(ROOT / "scripts"))
    from build_rl_candidates import eval_fingerprints, near_dup_of_eval
    fp = eval_fingerprints()
    assert not [c["id"] for c in cands if near_dup_of_eval(examples[c["id"]]["context"].get("table"), fp)]


def test_no_flagged_label(cands):
    bad = {l.strip() for l in open(ROOT / "data/labels/finqa_train_flagged_ids.txt") if l.strip()}
    assert not bad & {c["id"] for c in cands}


def test_every_gold_scores_full_reward(cands, examples):
    from finqa.eval.scoring import score_output
    from finqa.prompts import format_answer_value
    from finqa.train.rewards_v2 import score_completion_v2
    for c in cands:
        r = examples[c["id"]]
        t = f"Program: {r['program']}\nAnswer: {format_answer_value(r['answer'])}"
        assert score_completion_v2(t, r)["reward"] == 1.0, c["id"]
        assert score_output(r, t)["prog_correct"], c["id"]   # and the official metric agrees


def test_licence_recorded(cands):
    assert all(c.get("license") for c in cands)


def test_rl_val_disjoint_by_document(cands):
    val = {l.strip() for l in open(RL / "rl_val_ids.txt") if l.strip()}
    assert val and val <= {c["id"] for c in cands}
    val_docs = {c["doc_key"] for c in cands if c["id"] in val}
    train_docs = {c["doc_key"] for c in cands if c["id"] not in val}
    assert not val_docs & train_docs
    assert all(c["rl_val"] == (c["id"] in val) for c in cands if c["rl_val"] or c["id"] in val)


def test_pool_ids_never_include_rl_val():
    pool = RL / "pool_inband_ids.txt"
    if not pool.exists():
        pytest.skip("pool not built yet (needs the GPU pre-pass)")
    val = {l.strip() for l in open(RL / "rl_val_ids.txt") if l.strip()}
    ids = [l.strip() for l in open(pool) if l.strip()]
    assert ids and not set(ids) & val


def test_forbidden_sources_not_used():
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_rl_candidates as b
    src = (ROOT / "scripts/build_rl_candidates.py").read_text()
    used = {"finqa_train.jsonl", "tatqa_train_dsl.jsonl"}
    assert not used & set(b.FORBIDDEN_FILES)
    assert 'load(name)' in src  # eval files are read only for fingerprints, never as candidates
