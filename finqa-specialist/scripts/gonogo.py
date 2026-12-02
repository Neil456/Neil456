"""Pre-registered paired comparison (G3 adoption rule) between a baseline and a candidate model.

  python scripts/gonogo.py --pair finqa_dev results/preds/A.jsonl results/preds/B.jsonl [--pair sec ...] --out results/rl/g3.json

Per set and metric (prog_correct, correct): n, accuracies, discordant pairs (b = base right / cand wrong,
c = base wrong / cand right), net = c - b, ONE-SIDED exact McNemar p = P(X >= c | X ~ Bin(b + c, 1/2)) (the
hypothesis is directional: RL improves), two-sided p, and a paired bootstrap 95% CI of the accuracy difference.
G3 (fixed before the run; guards FAIL CLOSED when a set is missing; --exploratory arms never ADOPT): ADOPT iff PRIMARY = finqa_dev prog one-sided p < 0.05 AND guards hold:
  finqa_dev_corrected prog net > 0; sec prog net >= -3 and raw net >= -3; financebench prog net >= -2.
Training reward is never used as a result.
"""
import argparse
import json
import random
from math import comb
from pathlib import Path


def load(p):
    return {r["id"]: r for r in map(json.loads, open(p))}


def binom_tail(c, n):
    return sum(comb(n, k) for k in range(c, n + 1)) / 2 ** n if n else 1.0


def compare(a, b, metric, n_boot=5000, seed=0):
    ids = sorted(i for i in set(a) & set(b) if a[i].get(metric) is not None and b[i].get(metric) is not None)
    if not ids:
        return {"n": 0}
    x = [bool(a[i][metric]) for i in ids]
    y = [bool(b[i][metric]) for i in ids]
    bb = sum(p and not q for p, q in zip(x, y))
    cc = sum(q and not p for p, q in zip(x, y))
    one = binom_tail(cc, bb + cc)
    two = min(1.0, 2 * min(binom_tail(cc, bb + cc), binom_tail(bb, bb + cc)))
    rng, d = random.Random(seed), []
    for _ in range(n_boot):
        s = [rng.randrange(len(ids)) for _ in ids]
        d.append(sum(y[k] - x[k] for k in s) / len(ids))
    d.sort()
    return {"n": len(ids), "base": sum(x) / max(1, len(ids)), "cand": sum(y) / max(1, len(ids)), "b_base_only": bb,
            "c_cand_only": cc, "net": cc - bb, "p_one_sided": one, "p_two_sided": two,
            "ci95_diff": [d[int(0.025 * n_boot)], d[int(0.975 * n_boot)]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", nargs=3, action="append", metavar=("NAME", "BASE", "CAND"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exploratory", action="store_true",
                    help="secondary arm (e.g. RFT): report statistics but never ADOPT (multiplicity control)")
    a = ap.parse_args()
    res = {}
    for name, base, cand in a.pair:
        if Path(base).exists() and Path(cand).exists():
            A, B = load(base), load(cand)
            res[name] = {m: compare(A, B, m) for m in ("prog_correct", "correct")}
    g = lambda s, m, k: res.get(s, {}).get(m, {}).get(k)
    primary = g("finqa_dev", "prog_correct", "p_one_sided")
    def net_ok(s, m, thr, strict=False):  # fail closed: a missing or empty set fails its guard
        n = g(s, m, "n")
        if not n:
            return False
        v = g(s, m, "net")
        return v > thr if strict else v >= thr
    guards = {
        "finqa_dev_corrected_prog_net_gt_0": net_ok("finqa_dev_corrected", "prog_correct", 0, strict=True),
        "sec_prog_net_ge_-3": net_ok("sec", "prog_correct", -3),
        "sec_raw_net_ge_-3": net_ok("sec", "correct", -3),
        "financebench_prog_net_ge_-2": net_ok("financebench", "prog_correct", -2),
    }
    adopt = (not a.exploratory) and primary is not None and primary < 0.05 and all(v is True for v in guards.values())
    res["G3"] = {"primary_p_one_sided": primary, "guards": guards, "exploratory_arm": a.exploratory, "ADOPT": adopt}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        if k != "G3":
            p = v["prog_correct"]
            if not p.get("n"):
                print(f"{k:22s} (no overlapping predictions)")
                continue
            print(f"{k:22s} prog {100*p['base']:.1f} -> {100*p['cand']:.1f} (net {p['net']:+d}, p1={p['p_one_sided']:.3g}) "
                  f"raw {100*v['correct']['base']:.1f} -> {100*v['correct']['cand']:.1f} (net {v['correct']['net']:+d})")
    print("G3:", json.dumps(res["G3"]))


if __name__ == "__main__":
    main()
