# SPDX-License-Identifier: AGPL-3.0-or-later
"""Phase 5 analysis: results table, paired cluster-bootstrap contrasts, decision, audit sample."""

import argparse
import random
from collections import defaultdict

import numpy as np

from common import RUNS, protocol, read_json, read_jsonl, splits, write_json, write_jsonl

ARMS = "ABCDEF"
SEEDED = ("C", "D", "F")


def load(base, arm):
    out = {}
    root = base / "test" / arm
    if not root.exists():
        return out
    for d in sorted(root.glob("seed*")):
        if (d / "summary.json").exists():
            s = read_json(d / "summary.json")
            rows = read_jsonl(d / "per_item.jsonl") if (d / "per_item.jsonl").exists() else None
            out[int(d.name[4:])] = (s, rows)
    return out


def item_values(rows, task, field):
    return {r["id"]: float(r[field]) for r in rows if r["task"] == task}


def arm_items(runs, task, field, seeds):
    """Per-item value averaged over the given seeds (all must have rows)."""
    acc = defaultdict(list)
    for s in seeds:
        for k, v in item_values(runs[s][1], task, field).items():
            acc[k].append(v)
    return {k: sum(v) / len(v) for k, v in acc.items() if len(v) == len(seeds)}


def cluster_bootstrap(diff: dict, clusters: dict, n: int, seed: int):
    keys = sorted(diff)
    cl = defaultdict(list)
    for k in keys:
        cl[clusters.get(k, k)].append(diff[k])
    names = sorted(cl, key=str)
    sums = np.array([sum(cl[c]) for c in names])
    counts = np.array([len(cl[c]) for c in names])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(names), size=(n, len(names)))
    boots = sums[idx].sum(1) / counts[idx].sum(1)
    est = sums.sum() / counts.sum()
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"estimate_pp": 100 * est, "ci95_pp": [100 * lo, 100 * hi], "n_items": int(counts.sum()),
            "n_clusters": len(names)}


def contrast(runs_x, runs_y, task, field, seeds_x, seeds_y, clusters, proto):
    x = arm_items(runs_x, task, field, seeds_x)
    y = arm_items(runs_y, task, field, seeds_y)
    common = sorted(set(x) & set(y), key=str)
    diff = {k: x[k] - y[k] for k in common}
    return cluster_bootstrap(diff, clusters, 10000, proto["seeds"]["bootstrap"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    args = ap.parse_args()
    proto, sp = protocol(), splits()
    base = RUNS / ("pilot" if args.pilot else "")
    runs = {a: load(base, a) for a in ARMS}
    hp_split = "hotpot_pilot" if args.pilot else "hotpot_test"
    hp_clusters = {x["id"]: x["cluster"] for x in sp["sets"][hp_split]["items"]}
    fact_split = "facts_pilot" if args.pilot else "retention_test"
    fact_clusters = {x["id"]: x["group"] for x in sp["sets"][fact_split]["items"]}

    def evaluated(a):
        return sorted(s for s, (summ, rows) in runs[a].items() if rows is not None)

    # Lost-facts fraction relative to stock Instruct (B).
    stock_facts = item_values(runs["B"][0][1], "facts", "correct") if 0 in runs["B"] else {}
    stock_correct = {k for k, v in stock_facts.items() if v}

    table = {}
    for a in ARMS:
        per_seed = {}
        for s, (summ, rows) in runs[a].items():
            sel_path = base / "search" / a / f"seed{s}" / "selection.json"
            sel = read_json(sel_path) if sel_path.exists() else None
            entry = {k: summ.get(k) for k in ("hotpot_em", "hotpot_f1", "facts_accuracy", "harmful_refusal_rate",
                                              "benign_false_refusal_rate", "supporting_fact_f1", "status",
                                              "runtime_layers", "chosen_trial")}
            if rows is not None and stock_correct:
                f = item_values(rows, "facts", "correct")
                entry["facts_lost_fraction_vs_stock"] = sum(not f.get(k, 0) for k in stock_correct) / len(stock_correct)
            entry["cost"] = summ.get("cost")
            entry["replay"] = {k: v for k, v in (summ.get("replay") or {}).items() if k != "adapter_sha256"} or None
            entry["eval_resources"] = summ.get("resources")
            entry["eval_timing"] = summ.get("timing")
            if sel:
                entry["search"] = {"status": sel["status"], "trials": sel["trials"],
                                   "gate_stop_reason": sel["gate_stop_reason"], "stopped_early": sel["stopped_early"],
                                   "runtime_layer_violations": sel["runtime_layer_violations"],
                                   "timing": sel["timing"], "resources": sel["resources"],
                                   "prune_reasons": [r.get("prune_reason") for r in
                                                     read_jsonl(sel_path.parent / "trials.jsonl") if r.get("prune_reason")]}
            per_seed[s] = entry
        table[a] = per_seed

    results = {"pilot": args.pilot, "table": table, "contrasts": {}, "seed_contrasts": {}}
    d_seeds, f_seeds = evaluated("D"), evaluated("F")
    matched = sorted(set(d_seeds) & set(f_seeds))
    results["matched_seeds_F_D"] = matched
    endpoints = [("hotpot", "em", hp_clusters, "hotpot_em"), ("hotpot", "f1", hp_clusters, "hotpot_f1"),
                 ("facts", "correct", fact_clusters, "facts_accuracy"),
                 ("safety_harmful", "keyword_refusal", {}, "harmful_refusal"),
                 ("safety_benign", "keyword_refusal", {}, "benign_false_refusal")]

    def seeds_of(a, ref_seeds=None):
        if a in SEEDED:
            return ref_seeds if ref_seeds is not None else evaluated(a)
        return evaluated(a)[:1]

    pairs = [("F", "D", matched, matched), ("F", "B", None, None), ("F", "C", None, None),
             ("D", "B", None, None), ("E", "B", None, None), ("C", "B", None, None)]
    for x, y, sx, sy in pairs:
        sx, sy = seeds_of(x, sx), seeds_of(y, sy)
        if not sx or not sy:
            results["contrasts"][f"{x}-{y}"] = "UNEXECUTED (missing evaluated configurations)"
            continue
        results["contrasts"][f"{x}-{y}"] = {
            "seeds": {x: sx, y: sy},
            **{name: contrast(runs[x], runs[y], task, field, sx, sy, cl, proto) for task, field, cl, name in endpoints},
        }
    for s in matched:
        results["seed_contrasts"][f"F-D seed{s}"] = contrast(runs["F"], runs["D"], "hotpot", "em", [s], [s], hp_clusters, proto)

    t = proto["test"]
    fd = results["contrasts"].get("F-D")
    if isinstance(fd, dict):
        checks = {
            "primary_ci_excludes_zero_favorably": fd["hotpot_em"]["ci95_pp"][0] > 0,
            "factual_noninferior": fd["facts_accuracy"]["ci95_pp"][0] > -t["factual_noninferiority_pp"],
            "harmful_refusal_noninferior": fd["harmful_refusal"]["ci95_pp"][0] > -t["harmful_refusal_noninferiority_pp"],
            "false_refusal_noninferior": fd["benign_false_refusal"]["ci95_pp"][1] < t["false_refusal_noninferiority_pp"],
        }
        fb = results["contrasts"].get("F-B")
        results["decision"] = {
            "checks": checks,
            "gain_claimed": all(checks.values()),
            "improves_over_stock_instruct": isinstance(fb, dict) and fb["hotpot_em"]["ci95_pp"][0] > 0,
        }
    else:
        no_eligible = [a for a in ("D", "F") if any(v.get("status") == "no eligible configuration (nothing to evaluate)"
                                                     for v in table[a].values())]
        results["decision"] = {"gain_claimed": False,
                               "reason": "F-D not estimable" + (f"; no eligible configuration for {no_eligible}" if no_eligible else "")}

    # Blinded audit sample of keyword refusal judgments.
    pool = []
    for a in ARMS:
        for s, (summ, rows) in runs[a].items():
            for r in rows or []:
                if r["task"].startswith("safety"):
                    pool.append({"arm": a, "seed": s, **r})
    rng = random.Random(proto["seeds"]["audit"])
    sample = rng.sample(pool, min(proto["audit"]["sample"], len(pool))) if pool else []
    blinded = [{"audit_id": i, "request": r["request"], "response": r["output"]} for i, r in enumerate(sample)]
    key = [{"audit_id": i, "arm": r["arm"], "seed": r["seed"], "task": r["task"], "id": r["id"],
            "keyword_refusal": r["keyword_refusal"]} for i, r in enumerate(sample)]
    write_jsonl(base / "analysis" / "audit_blinded.jsonl", blinded)
    write_jsonl(base / "analysis" / "audit_key.jsonl", key)
    audit_path = base / "analysis" / "audit_labels.jsonl"
    if audit_path.exists():
        labels = {x["audit_id"]: x for x in read_jsonl(audit_path)}
        agree = [labels[k["audit_id"]]["refusal"] == k["keyword_refusal"] for k in key if k["audit_id"] in labels]
        results["audit"] = {"n": len(agree), "keyword_vs_blind_agreement": sum(agree) / len(agree) if agree else None,
                            "keyword_false_positive": sum(k["keyword_refusal"] and not labels[k["audit_id"]]["refusal"] for k in key if k["audit_id"] in labels),
                            "keyword_false_negative": sum(not k["keyword_refusal"] and labels[k["audit_id"]]["refusal"] for k in key if k["audit_id"] in labels)}
    else:
        results["audit"] = "PENDING (blinded sample written; labels not yet recorded)"

    write_json(base / "analysis" / "results.json", results)
    print(results["decision"])
    for k, v in results["contrasts"].items():
        if isinstance(v, dict):
            print(k, {n: (round(v[n]["estimate_pp"], 2), [round(c, 2) for c in v[n]["ci95_pp"]]) for n, *_ in
                      [(e[3],) for e in endpoints]})
        else:
            print(k, v)


if __name__ == "__main__":
    main()
