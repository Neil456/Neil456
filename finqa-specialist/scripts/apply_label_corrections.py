"""Apply the blind FinQA-dev label audit and rescore every saved prediction on official vs corrected labels.

Input : data/labels/finqa_dev_corrections.jsonl  (one verdict per audited item; produced blind to model outputs)
Output: data/processed/finqa_dev_corrected.jsonl (corrected answers; 'ambiguous' items removed)
        results/label_audit_rescore.md / .json  (accuracy per run: official labels vs corrected labels)
Official labels and official scores are never overwritten.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from finqa.eval.metrics import load_jsonl, summarize  # noqa: E402
from finqa.eval.scoring import score_output  # noqa: E402


def main():
    corr = {r["id"]: r for r in load_jsonl(ROOT / "data/labels/finqa_dev_corrections.jsonl")}
    dev = load_jsonl(ROOT / "data/processed/finqa_dev.jsonl")
    fixed, dropped = [], 0
    for r in dev:
        c = corr.get(r["id"])
        if c and c["verdict"] == "ambiguous":
            dropped += 1
            continue
        r = dict(r)
        if c and c["verdict"] == "corrected":
            r["meta"] = dict(r["meta"], original_answer=r["answer"], label_corrected=True, correction_reason=c["reason"])
            r["answer"] = c["corrected_value"]
        fixed.append(r)
    with open(ROOT / "data/processed/finqa_dev_corrected.jsonl", "w") as f:
        for r in fixed:
            f.write(json.dumps(r) + "\n")
    ex = {r["id"]: r for r in fixed}
    rows, out = [], {}
    for p in sorted((ROOT / "results/preds").glob("*.jsonl")):
        recs = load_jsonl(p)
        if not recs or not recs[0]["id"].startswith("finqa:"):
            continue
        off = summarize(recs, n_boot=500)
        new = []
        for r in recs:
            e = ex.get(r["id"])
            if e is None:
                continue
            rr = {k: r.get(k) for k in ("id", "latency_s", "input_tokens", "output_tokens", "finish_reason", "cost_usd")}
            rr.update(score_output(e, r.get("output") or ""))
            new.append(rr)
        cs = summarize(new, n_boot=500)
        out[p.stem] = {"official": off, "corrected": cs}
        f = lambda s, k: f"{100*s[k]['mean']:.1f}" if k in s else "-"
        rows.append(f"| {p.stem} | {off['n']} | {f(off,'correct')} | {cs['n']} | {f(cs,'correct')} | {f(off,'prog_correct')} | {f(cs,'prog_correct')} |")
    n_corr = sum(1 for c in corr.values() if c["verdict"] == "corrected")
    n_ok = sum(1 for c in corr.values() if c["verdict"] == "exe_ans_correct")
    md = ["# FinQA dev: official vs corrected labels", "",
          f"Audited {len(corr)} items (blind to model outputs): {n_ok} official label confirmed, {n_corr} corrected, "
          f"{dropped} ambiguous (excluded). Corrections: `data/labels/finqa_dev_corrections.jsonl`.", "",
          "| run | n (official) | raw % official | n (corrected) | raw % corrected | prog % official | prog % corrected |",
          "|---|---|---|---|---|---|---|"] + rows
    (ROOT / "results/label_audit_rescore.md").write_text("\n".join(md) + "\n")
    (ROOT / "results/label_audit_rescore.json").write_text(json.dumps(out, indent=1, default=str))
    print("\n".join(md))


if __name__ == "__main__":
    main()
