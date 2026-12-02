"""Convert TAT-QA arithmetic 'derivation' strings into the FinQA DSL and verify them.

Usage (from the repo root):
  PYTHONPATH=src python -m finqa.data.tatqa_dsl \
      --in data/processed/tatqa_train.jsonl \
      --raw data/raw/TAT-QA/dataset_raw/tatqa_dataset_train.json \
      --out data/processed/tatqa_train_dsl.jsonl --stats results/tatqa_train_dsl_stats.json
TAT-QA: CC BY 4.0 (attribution: Zhu et al., ACL 2021, https://github.com/NExTplusplus/TAT-QA).

Pipeline per item (answer_type == 'arithmetic' only):
 1. Tokenize + recursive-descent parse the derivation (numbers with ',', '$', '%', parentheses,
    unary minus, + - * / x × ÷). Anything else -> failure 'parse:<reason>'.
 2. Emit DSL steps in post-order: n-ary sums become add-chains, a / k with k a small integer not
    in the document becomes const_k, unary minus on a sub-expression -> multiply(#k, const_m1).
 3. Execute with finqa.dsl.execute and compare with the processed gold (TAT-QA percent golds are
    stored as fractions, other scales in document units) using finqa.answers.match('primary').
    Outcomes:
      exact          program value matches gold (1% rel)              -> keep
    For every kept item rl_answer = the executed program value (FinQA convention: gold = exe_ans), so
    the reward does not penalise answers more precise than TAT-QA's 2-dp rounded label; the original
    label is kept in meta.dsl_conversion.orig_answer.
      dropped_x100   last step is multiply(#k, const_100) and #k matches the fraction gold
                     -> drop the step (FinQA fraction convention), keep
      pct_points     value/100 matches the fraction gold (e.g. '37.77-43.68' -> -5.91 points, gold
                     stored -0.0591): keep, rl_answer = program value (FinQA convention: gold =
                     program output; the matcher still accepts '-5.91%' or '-5.91')
      round_ok       only matches with a rounding-aware tolerance (|v-g| <= 0.005 in the units
                     of TAT-QA's 2-dp answer): keep but flagged
      scale_x1000 / sign_flip / mismatch / exec_error -> reject
 4. Grounding: share of non-constant literals that appear in the rendered document.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter

from finqa import dsl
from finqa.answers import ParsedAnswer, match
from finqa.prompts import render_document

_TOK = re.compile(r"\s*(?:(?P<num>\$?\s*\d[\d,]*(?:\.\d+)?%?|\$?\s*\.\d+%?)|(?P<op>[-+*/()x×÷−–]))")


class ConvError(ValueError):
    pass


def tokenize(s: str) -> list[tuple[str, str]]:
    s = s.strip()
    # common harmless noise
    s = s.replace("−", "-").replace("–", "-").replace("[", "(").replace("]", ")")
    s = s.rstrip("=").strip().replace("$", "")
    toks, pos = [], 0
    while pos < len(s):
        if s[pos].isspace():
            pos += 1
            continue
        m = _TOK.match(s, pos)
        if not m or m.end() == pos:
            raise ConvError(f"bad char {s[pos:pos+12]!r}")
        if m.group("num") is not None:
            t = m.group("num").replace("$", "").replace(" ", "").replace(",", "")
            toks.append(("num", t))
        else:
            o = m.group("op")
            o = {"x": "*", "×": "*", "÷": "/", "−": "-", "–": "-"}.get(o, o)
            toks.append(("op", o))
        pos = m.end()
    if not toks:
        raise ConvError("empty")
    return toks


# AST: ("num", "123.4") | ("neg", node) | ("+", [nodes]) | ("-", a, b) | ("*", a, b) | ("/", a, b)
class Parser:
    def __init__(self, toks, accounting: bool = False):
        # accounting=True reads a parenthesised single number '(6,919)' as -6919 (statement convention)
        self.t, self.i, self.accounting = toks, 0, accounting

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else (None, None)

    def eat(self, v=None):
        tok = self.peek()
        if tok[0] is None or (v is not None and tok[1] != v):
            raise ConvError(f"expected {v!r} got {tok[1]!r}")
        self.i += 1
        return tok

    def parse(self):
        n = self.expr()
        if self.i != len(self.t):
            raise ConvError(f"trailing tokens at {self.i}")
        return n

    def expr(self):
        node = self.term()
        while self.peek() in (("op", "+"), ("op", "-")):
            op = self.eat()[1]
            rhs = self.term()
            if op == "+":
                node = ("+", (node[1] if node[0] == "+" else [node]) + [rhs])
            else:
                node = ("-", node, rhs)
        return node

    def term(self):
        node = self.factor()
        while True:
            p = self.peek()
            if p in (("op", "*"), ("op", "/")):
                op = self.eat()[1]
                node = (op, node, self.factor())
            elif p == ("op", "(") or p[0] == "num":  # implicit multiplication e.g. 2(3+4) -> reject
                raise ConvError("implicit multiplication")
            else:
                return node

    def factor(self):
        p = self.peek()
        if p == ("op", "-"):
            self.eat()
            f = self.factor()
            if f[0] == "num":
                return ("num", f[1][1:] if f[1].startswith("-") else "-" + f[1])
            return ("neg", f)
        if p == ("op", "+"):
            self.eat()
            return self.factor()
        if p == ("op", "("):
            self.eat()
            if self.accounting and self.peek()[0] == "num" and self.i + 1 < len(self.t) \
                    and self.t[self.i + 1] == ("op", ")"):
                num = self.eat()[1]
                self.eat(")")
                return ("num", num[1:] if num.startswith("-") else "-" + num)
            n = self.expr()
            self.eat(")")
            return n
        if p[0] == "num":
            self.eat()
            return ("num", p[1])
        raise ConvError(f"unexpected {p[1]!r}")


def _num_val(s: str) -> float:
    v = dsl.str_to_num(s)
    if v is None:
        raise ConvError(f"bad number {s!r}")
    return v


def doc_number_strings(ctx: dict) -> set[str]:
    text = render_document(ctx).replace(",", "").replace("$", " ")
    out = set()
    for t in re.findall(r"\d+(?:\.\d+)?", text):
        out.add(t)
        try:
            out.add(repr(float(t)))
        except ValueError:
            pass
    return out


def _in_doc(lit: str, docnums: set[str]) -> bool:
    core = lit.lstrip("-").rstrip("%")
    if core in docnums:
        return True
    try:
        return repr(float(core)) in docnums
    except ValueError:
        return False


CONST_OK = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 100, 1000, 1000000}


def emit(node, docnums) -> tuple[list[str], int, list[str]]:
    """Return (steps, ref_index_of_result_or_-1, literal_args) -- builds steps in post-order."""
    steps: list[str] = []

    def arg(n):
        """Return an argument string for node n (literal or #ref)."""
        if n[0] == "num":
            lit = n[1]
            try:
                v = float(lit.rstrip("%"))
            except ValueError:
                raise ConvError(f"bad literal {lit!r}")
            if (not lit.endswith("%") and v == int(v) and int(v) in CONST_OK and not _in_doc(lit, docnums)):
                return f"const_{int(v)}"
            if (not lit.endswith("%") and v == -1 and not _in_doc(lit, docnums)):
                return "const_m1"
            return lit
        return f"#{rec(n)}"

    def push(s):
        steps.append(s)
        if len(steps) > dsl.MAX_STEPS:
            raise ConvError("too many steps")
        return len(steps) - 1

    def rec(n) -> int:
        k = n[0]
        if k == "num":
            raise ConvError("bare number cannot be a step")
        if k == "neg":
            a = arg(n[1])
            return push(f"multiply({a}, const_m1)")
        if k == "+":
            terms = n[1]
            a = arg(terms[0])
            b = arg(terms[1])
            idx = push(f"add({a}, {b})")
            for t in terms[2:]:
                b = arg(t)
                idx = push(f"add(#{idx}, {b})")
            return idx
        op = {"-": "subtract", "*": "multiply", "/": "divide"}[k]
        a = arg(n[1])
        b = arg(n[2])
        # FinQA style: small integer divisors/multipliers (average counts, x100, /1000) are constants
        if n[2][0] == "num" and not n[2][1].endswith("%") and b != "const_m1" and not b.startswith(("#", "const_")):
            try:
                bv = float(b)
                if bv == int(bv) and int(bv) in CONST_OK and (op in ("divide", "multiply") or int(bv) == 1):
                    b = f"const_{int(bv)}"
            except ValueError:
                pass
        return push(f"{op}({a}, {b})")

    if node[0] == "num":
        raise ConvError("derivation is a single number (lookup)")
    rec(node)
    return steps


def convert(derivation: str, ctx: dict, accounting: bool = False) -> str:
    toks = tokenize(derivation)
    ast = Parser(toks, accounting).parse()
    steps = emit(ast, doc_number_strings(ctx))
    return ", ".join(steps)


def _m(v, g) -> bool:
    return match(ParsedAnswer(str(v), v, False), g, "primary")


def check(ex: dict, program: str) -> tuple[str, str, float | None]:
    """Return (outcome, final_program, rl_answer)."""
    g = float(ex["answer"])
    r = dsl.execute(program, ex["context"].get("table", []))
    if not r.ok:
        return f"exec_error", program, None
    v = r.value
    if isinstance(v, str):
        return "mismatch", program, None
    if _m(v, g):
        return "exact", program, v
    steps = r.steps
    pct = ex.get("scale") == "percent"
    if pct and len(steps) >= 2 and steps[-1].op == "multiply" and steps[-1].args[1] in ("const_100", "100") \
            and steps[-1].args[0] == f"#{len(steps)-2}" and _m(round(r.trace[-2], 5), g):
        return "dropped_x100", dsl.format_program(steps[:-1]), round(r.trace[-2], 5)
    if pct and _m(v / 100.0, g):
        return "pct_points", program, v
    # rounding-aware: TAT-QA answers are rounded to 2 decimals in the displayed unit
    unit_v = v * 100 if pct else v
    unit_g = g * 100 if pct else g
    if abs(unit_v - unit_g) <= 0.0051:
        return "round_ok", program, v
    if pct and abs(v - unit_g) <= 0.0051:
        return "round_ok_pct_points", program, v
    if _m(-v, g) or (pct and _m(-v / 100, g)):
        return "sign_flip", program, None
    if any(_m(v * f, g) for f in (1000, 1e-3, 1e6, 1e-6)):
        return "scale_x1000", program, None
    return "mismatch", program, None


KEEP = {"exact", "dropped_x100", "pct_points", "round_ok", "round_ok_pct_points"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--raw", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stats", required=True)
    ap.add_argument("--examples", type=int, default=6)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.inp)]
    raw_der = {}
    if a.raw:
        for doc in json.load(open(a.raw)):
            for q in doc["questions"]:
                raw_der[q["uid"]] = q["derivation"]
    st = Counter()
    fails = {}
    nlit = nground = 0
    out = []
    for ex in rows:
        st["total"] += 1
        if ex["meta"]["answer_type"] != "arithmetic":
            st[f"skip_{ex['meta']['answer_type']}"] += 1
            continue
        st["arithmetic"] += 1
        der = ex["meta"].get("derivation") or ""
        oid = ex["provenance"].get("original_id")
        if raw_der and oid in raw_der and raw_der[oid] != der:
            st["derivation_differs_from_raw"] += 1
        try:
            prog = convert(der, ex["context"])
        except ConvError as e:
            reason = "parse:" + re.sub(r"[\d'\"].*", "", str(e)).strip()
            st[reason] += 1
            fails.setdefault(reason, []).append((ex["id"], der, ex["answer"], ex["scale"]))
            continue
        outcome, prog2, rl_ans = check(ex, prog)
        if outcome not in KEEP and re.search(r"\(\s*-?[\d.,]+%?\s*\)", der.replace("$", "")):
            # retry with accounting negatives; accepted only if it verifies against the gold
            try:
                p_acc = convert(der, ex["context"], accounting=True)
                o2, pr2, ra2 = check(ex, p_acc)
                if o2 in KEEP:
                    st["accounting_negative_used"] += 1
                    outcome, prog2, rl_ans, prog = o2, pr2, ra2, p_acc
            except ConvError:
                pass
        st[outcome] += 1
        if outcome not in KEEP:
            fails.setdefault(outcome, []).append((ex["id"], der, prog, ex["answer"], ex["scale"]))
            continue
        docnums = doc_number_strings(ex["context"])
        lits = [x.strip() for s in dsl.parse_program(prog2) for x in s.args
                if not x.strip().startswith(("#", "const_"))]
        g_ok = sum(_in_doc(x, docnums) for x in lits)
        nlit += len(lits)
        nground += g_ok
        grounded = (g_ok == len(lits))
        st["kept_fully_grounded" if grounded else "kept_ungrounded_literal"] += 1
        new = json.loads(json.dumps(ex))
        new["program"] = prog2
        new["meta"]["dsl_conversion"] = {"outcome": outcome, "derivation": der, "grounded": grounded,
                                         "orig_answer": ex["answer"]}
        new["answer"] = rl_ans
        new["meta"]["steps"] = len(dsl.parse_program(prog2))
        out.append(new)
    with open(a.out, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    st["kept"] = len(out)
    st["literal_grounding_rate"] = round(nground / max(nlit, 1), 4)
    res = {"counts": dict(sorted(st.items())),
           "kept_fraction_of_arithmetic": round(len(out) / max(st["arithmetic"], 1), 4),
           "failure_examples": {k: v[: a.examples] for k, v in fails.items()}}
    json.dump(res, open(a.stats, "w"), indent=1)
    print(json.dumps(res["counts"], indent=1))
    print("kept_fraction_of_arithmetic", res["kept_fraction_of_arithmetic"])


if __name__ == "__main__":
    main()
