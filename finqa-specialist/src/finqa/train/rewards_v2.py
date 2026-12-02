"""Verifiable reward v2 for GRPO / RLVR (closes the reward-hacking holes found by red-teaming v1).

v1 (finqa.train.rewards) is kept unchanged so the earlier GRPO smoke run stays reproducible.

    R = 0                                    if any hard gate (F1, F2, G1-G4) fails
    R = 1.0 * P * C + 0.5 * P * (1 - C)      otherwise
where P = program_ok (verified execution matches the label, tight tolerance, convention-aware)
and   C = answer_consistent (the stated Answer is a single, strictly formatted value that agrees
          with the PROGRAM's own value at its written precision).
No credit without a verified program, no grounding bonus (grounding is a gate), no format credit.

Hard gates (failure -> R = 0; `reason` names the first failing gate):
  F1 length:   0 < len(text) <= MAX_CHARS (direct variant; SFT completions are < 200 chars).
  F2 format:   no <think>/</think> tag and no \\boxed; the non-blank lines are exactly
               "Program: ..." then "Answer: ..." (one of each, nothing else).
  G1 program:  parses and executes in finqa.dsl; <= MAX_PROG_STEPS steps; no duplicate steps.
  G2 grounding: EVERY numeric literal outside table ops is plain ASCII decimal (no e/_/nan/inf,
               no full-width digits) AND is (a) a number in the document or question (improved
               tokenizer, sign-insensitive, exact to 1e-6; a document percentage 'p%' also grounds
               the fraction p/100), (b) 'x%' with x in document/question,
               or (c) a constant in CONST_WHITELIST written const_k (k in m1|digits) or bare.
  G3 non-degenerate: every arithmetic step has >= 1 argument that is a #ref or a document literal
               (no constant-only steps); the program uses >= 1 document literal or table op;
               no self-cancelling step (subtract(a, a), divide(a, a) with textually equal args);
               no neutral-operand step (add/subtract x 0, multiply x 1, divide by 1, exp(x, 1),
               where the 0/1 is a literal or a #ref value); no dead (unreferenced) non-final step.
  G4 greater:  greater() arguments must be document literals or #refs, never constants, and not
               two year-like integers (19xx/20xx).
               (Data side: drop yes/no and zero-gold items from the RL prompt set.)
A malformed Answer (F3: hedges, words, second number, sci notation, Arabic-Indic digits,
'(-x)', scale words) is NOT a hard gate: it makes C = 0, so a correct program still earns 0.5
and hedging can never beat a clean answer (1.0).

Matching:
  gold canonicalization: pct_label := gold program ends with multiply(#k, const_100|100);
    ratio := pct_label or '%' in answer_text or question matches RATIO_Q;
    g_frac := g/100 if pct_label else g. (answer_text is deliberately NOT used as a second label:
    it is rounded, and a rounded second target re-opens the wrong-cell hole; label bugs such as
    exe 560 vs answer_text 559 are handled by filtering the prompt set instead.)
  P := tight(v, g) or (ratio and tight(v_frac, g_frac)),
    v_frac := v/100 if the PROGRAM ends with multiply(#k, const_100|100) else v,
    tight(p, t) := |p - t| <= max(1e-3*|t|, 1.5e-5)   (exact arithmetic + 5-dp rounding slack).
  Answer value is unambiguous: 'X%' means X/100 and is allowed only on ratio items; bare X means X.
  C := consistent(X, 100*v_frac) for 'X%'; consistent(X, v_frac) or consistent(X, v) for bare X;
    consistent(x, t) := |x - t| <= 1e-3*|t|  or  (x == round(t, d) and |x - t| <= 1e-2*|t|),
    d = number of decimals written. yes/no: identical string to the program's greater() result.
"""
from __future__ import annotations

import math
import re
import unicodedata

from finqa import dsl
from finqa.prompts import render_document

MAX_CHARS = 400
MAX_PROG_STEPS = 6          # max gold program length in FinQA train is 6
TIGHT_REL, TIGHT_ABS = 1e-3, 1.5e-5
CONS_REL, CONS_ROUND_REL = 1e-3, 1e-2
CONST_WHITELIST = {-1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0, 100.0, 1000.0,
                   10000.0, 100000.0, 1000000.0, 1000000000.0}
RATIO_Q = re.compile(r"percent|%|\brate\b|ratio|proportion|portion|fraction|share of|growth|change|"
                     r"margin|return|yield|increase|decrease|decline", re.I)

_THINK = re.compile(r"</?think>", re.I)
_PROG_LINE = re.compile(r"^Program:\s*(.+?)\s*$")
_ANS_LINE = re.compile(r"^Answer:\s*(.+?)\s*$")
_ANS_VALUE = re.compile(r"^(?P<neg>-)?\$?(?P<num>\d+(?:\.\d+)?)(?P<pct>%|\s*percent)?$", re.A)
_LIT_PLAIN = re.compile(r"^-?\$?\d+(?:,\d{3})*(?:\.\d+)?%?$|^-?\$?\.\d+%?$", re.A)
_DOC_NUM = re.compile(r"(\d[\d,]*(?:\.\d+)?|(?<!\d)\.\d+)(\s*(?:%|percent))?")
_YEAR = re.compile(r"^(19|20)\d\d$")


def _close(p, t: float, rel: float, ab: float) -> bool:
    if p is None or isinstance(p, str) or math.isnan(p) or math.isinf(p):
        return False
    return abs(p - t) <= max(rel * abs(t), ab)


def consistent_value(num: str, x: float, target: float) -> bool:
    if _close(x, target, CONS_REL, 1e-9):
        return True
    dec = len(num.split(".")[1]) if "." in num else 0
    return abs(round(target, dec) - x) <= 1e-9 and _close(x, target, CONS_ROUND_REL, 1e-9)


def doc_numbers(ex: dict) -> set[float]:
    text = render_document(ex["context"]) + "\n" + (ex.get("question") or "")
    out = set()
    for t, pct in _DOC_NUM.findall(unicodedata.normalize("NFKC", text)):
        try:
            v = float(t.replace(",", ""))
        except ValueError:
            continue
        vs = (v, v / 100.0) if pct else (v,)   # '3.375%' also grounds the literal 0.03375
        for w in vs:
            out.add(round(w, 6))
            out.add(round(-w, 6))
    return out


def _ends_with_times100(steps) -> bool:
    if not steps or steps[-1].op != "multiply":
        return False
    a = [x.strip() for x in steps[-1].args]
    return any(x.startswith("#") for x in a) and any(x in ("const_100", "100") for x in a)


def gold_info(ex: dict) -> dict:
    g = ex["answer"]
    if isinstance(g, str):
        return {"yesno": True, "g": g.strip().lower()}
    g = float(g)
    try:
        steps = dsl.parse_program(ex["program"]) if ex.get("program") else []
    except dsl.DSLError:
        steps = []
    pct_label = _ends_with_times100(steps)
    at = ex.get("answer_text") or ""
    ratio = pct_label or "%" in at or bool(RATIO_Q.search(ex.get("question") or ""))
    targets = [(g, g / 100.0 if pct_label else g)]
    return {"yesno": False, "g": g, "ratio": ratio, "targets": targets}


def parse_answer_strict(span: str):
    """('yesno', 'yes'|'no') | ('num', value, has_pct, number_text) | None (malformed)."""
    s = unicodedata.normalize("NFKC", span).strip().strip("`*").strip()
    low = s.lower().rstrip(".")
    if low in ("yes", "no"):
        return ("yesno", low)
    m = _ANS_VALUE.match(s.replace("−", "-"))
    if not m:
        return None
    x = float(m.group("num"))
    return ("num", -x if m.group("neg") else x, bool(m.group("pct")), m.group("num"))


def _literal_ok(a: str, doc: set[float]) -> tuple[bool, bool]:
    """(grounded, is_document_literal)."""
    if a.startswith("const_"):
        ok = re.fullmatch(r"const_(m1|\d+)", a, re.A) is not None and dsl.str_to_num(a) in CONST_WHITELIST
        return ok, False
    if not _LIT_PLAIN.match(a):
        return False, False
    v = dsl.str_to_num(a.replace("$", ""))
    if v is None:
        return False, False
    if round(v, 6) in doc or ("%" in a and round(v * 100, 6) in doc):
        return True, True
    if "%" not in a and v in CONST_WHITELIST:
        return True, False
    return False, False


def check_program(prog: str, ex: dict):
    """Return (ExecResult, None) or (None, reason)."""
    r = dsl.execute(prog, ex["context"].get("table", []))
    if not r.ok:
        return None, "G1_exec:" + str(r.error)[:40]
    steps = r.steps
    if len(steps) > MAX_PROG_STEPS:
        return None, "G1_too_many_steps"
    sig = [(s.op, tuple(a.strip() for a in s.args)) for s in steps]
    if len(set(sig)) != len(sig):
        return None, "G1_duplicate_step"
    doc = doc_numbers(ex)
    any_doc, referenced = False, set()
    for i, s in enumerate(steps):
        if s.op in dsl.TABLE_OPS:
            any_doc = True
            continue
        args = [x.strip() for x in s.args]
        strong, vals, doc_lit = False, [], []
        for a in args:
            if a.startswith("#"):
                k = int(a[1:])
                referenced.add(k)
                strong = True
                vals.append(r.trace[k]); doc_lit.append(True)
                continue
            ok, is_doc = _literal_ok(a, doc)
            if not ok:
                return None, f"G2_ungrounded_literal:{a[:20]}"
            strong |= is_doc
            any_doc |= is_doc
            vals.append(dsl.str_to_num(a.replace("$", ""))); doc_lit.append(is_doc)
        if not strong:
            return None, "G3_constant_only_step"
        if s.op == "greater":
            if not all(doc_lit):
                return None, "G4_greater_on_constants"
            if all(_YEAR.match(a) for a in args):
                return None, "G4_greater_on_years"
            continue
        if s.op in ("subtract", "divide") and args[0] == args[1]:
            return None, "G3_self_cancel_step"
        x, y = vals
        neutral = ((s.op == "add" and (x == 0 or y == 0)) or (s.op == "subtract" and y == 0)
                   or (s.op == "multiply" and (x == 1 or y == 1)) or (s.op == "divide" and y == 1)
                   or (s.op == "exp" and y == 1))
        if neutral:
            return None, "G3_identity_step"
    if not any_doc:
        return None, "G3_no_document_literal"
    if any(i not in referenced for i in range(len(steps) - 1)):
        return None, "G3_dead_step"
    return r, None


def score_completion_v2(text: str, ex: dict) -> dict:
    out = {"reward": 0.0, "program_ok": False, "answer_consistent": False, "reason": ""}
    if not text or len(text) > MAX_CHARS:
        out["reason"] = "F1_length"
        return out
    if _THINK.search(text) or "\\boxed" in text:
        out["reason"] = "F2_think_or_boxed"
        return out
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    if len(lines) != 2 or not _PROG_LINE.match(lines[0]) or not _ANS_LINE.match(lines[1]):
        out["reason"] = "F2_format"
        return out
    prog = _PROG_LINE.match(lines[0]).group(1).strip("` ")
    ans = parse_answer_strict(_ANS_LINE.match(lines[1]).group(1))
    r, why = check_program(prog, ex)
    if why:
        out["reason"] = why
        return out
    gi, v = gold_info(ex), r.value
    if gi["yesno"]:
        prog_ok = isinstance(v, str) and v == gi["g"]
        cons = ans is not None and ans[0] == "yesno" and isinstance(v, str) and ans[1] == v
    elif isinstance(v, str):
        prog_ok = cons = False
    else:
        v_frac = v / 100.0 if _ends_with_times100(r.steps) else v
        prog_ok = any(_close(v, t, TIGHT_REL, TIGHT_ABS) or (gi["ratio"] and _close(v_frac, tf, TIGHT_REL, TIGHT_ABS))
                      for t, tf in gi["targets"])
        cons = False
        if ans is not None and ans[0] == "num":
            x, has_pct, num = ans[1], ans[2], ans[3]
            if has_pct:
                cons = gi["ratio"] and consistent_value(num, x, v_frac * 100.0)
            else:
                cons = consistent_value(num, x, v_frac) or consistent_value(num, x, v)
    out["program_ok"], out["answer_consistent"] = prog_ok, cons
    out["reward"] = (1.0 if cons else 0.5) if prog_ok else 0.0
    if prog_ok and not cons:
        out["reason"] = "malformed_answer" if ans is None else "inconsistent_answer"
    else:
        out["reason"] = "ok" if prog_ok else "wrong_program"
    return out


def make_trl_rewards_v2(examples_by_id: dict):
    """TRL reward functions: [verified reward v2, program_ok monitor, answer_consistent monitor].

    Use reward_weights=[1, 0, 0] so the monitors are logged per function but not optimised.
    The dataset must carry an ``example_id`` column (TRL forwards extra columns as kwargs).
    """
    def _texts(completions):
        return [c[0]["content"] if isinstance(c, list) else c for c in completions]

    cache: dict = {}

    def _score(text, eid):
        k = (eid, text)
        if k not in cache:
            if len(cache) > 50000:
                cache.clear()
            cache[k] = score_completion_v2(text, examples_by_id[eid])
        return cache[k]

    def finqa_reward_v2(prompts=None, completions=None, example_id=None, **kw):
        return [_score(t, e)["reward"] for t, e in zip(_texts(completions), example_id)]

    def program_ok(prompts=None, completions=None, example_id=None, **kw):
        return [float(_score(t, e)["program_ok"]) for t, e in zip(_texts(completions), example_id)]

    def answer_consistent(prompts=None, completions=None, example_id=None, **kw):
        return [float(_score(t, e)["answer_consistent"]) for t, e in zip(_texts(completions), example_id)]

    return [finqa_reward_v2, program_ok, answer_consistent]
