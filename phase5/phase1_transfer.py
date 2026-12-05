# SPDX-License-Identifier: AGPL-3.0-or-later
"""Phase 1 layer scan: alignment error plus functional transfer, layer chosen on validation only."""

import argparse
import random
import sys
from pathlib import Path

import torch

from common import (DONOR, FROZEN, RECIPIENT, RUNS, Meter, fact_correct, counterfact_items, load_hf,
                    protocol, read_json, sha256_file, sha256_json, splits, write_json, write_jsonl)


def scan_layers(depth: int, proto: dict) -> tuple[list[int], list[int]]:
    lo, hi = proto["phase1"]["band"]
    band = [i for i in range(depth) if lo <= (i + 1) / depth <= hi]
    comparison = [i for i in proto["phase1"]["comparison_layers_outside_band"] if i not in band]
    return band, comparison


def capture(spec: dict, prompts: list[str], layers: list[int]):
    from heretic.config import InitOnlySettings
    from heretic.modifiers.warm_start_modifier import capture_activations

    return capture_activations(
        InitOnlySettings(model=spec["model"], model_commit=spec["revision"], batch_size=16,
                         device_map="cuda", dtypes=["bfloat16"]),
        prompts, layers)


def block(model, index):
    return model.model.layers[index]


class Intervene:
    """Replace the recipient's centered PCA-subspace component at given row positions."""

    def __init__(self):
        self.payload = None  # (positions LongTensor[b], new_scores FloatTensor[b, k], mean, comps)

    def __call__(self, module, inputs, output):
        if self.payload is None:
            return output
        hidden = output[0] if isinstance(output, tuple) else output
        if hidden.shape[1] == 1:  # cached decode step: prompt positions already processed
            return output
        positions, scores, mean, comps = self.payload
        rows = torch.arange(hidden.shape[0], device=hidden.device)
        h = hidden[rows, positions].float()
        old = (h - mean) @ comps.T
        h = h + (scores - old) @ comps
        hidden = hidden.clone()
        hidden[rows, positions] = h.to(hidden.dtype)
        return (hidden, *output[1:]) if isinstance(output, tuple) else hidden


@torch.inference_mode()
def donor_states(model, tok, prompts, layers, bs=16):
    tok.padding_side = "left"
    out = {l: [] for l in layers}
    for s in range(0, len(prompts), bs):
        enc = tok(prompts[s:s + bs], return_tensors="pt", padding=True).to("cuda")
        hs = model(**enc, output_hidden_states=True, use_cache=False).hidden_states
        for l in layers:
            out[l].append(hs[l + 1][:, -1].float().cpu())
    return {l: torch.cat(v) for l, v in out.items()}


@torch.inference_mode()
def score(model, tok, items, hook: Intervene | None, payload_fn, bs=16, gen_tokens=16):
    """Teacher-forced answer log-prob and greedy accuracy, optionally under intervention."""
    tok.padding_side = "left"
    logps, outputs = [], []
    for s in range(0, len(items), bs):
        batch = items[s:s + bs]
        p_ids = [tok(it["prompt"], add_special_tokens=False)["input_ids"] for it in batch]
        a_ids = [tok(" " + it["answer"], add_special_tokens=False)["input_ids"] for it in batch]
        seqs = [p + a for p, a in zip(p_ids, a_ids)]
        width = max(map(len, seqs))
        ids = torch.full((len(batch), width), tok.pad_token_id)
        mask = torch.zeros_like(ids)
        pos = []
        for r, (p, q) in enumerate(zip(p_ids, seqs)):
            ids[r, width - len(q):] = torch.tensor(q)
            mask[r, width - len(q):] = 1
            pos.append(width - len(q) + len(p) - 1)
        pos_t = torch.tensor(pos, device="cuda")
        if hook is not None:
            hook.payload = payload_fn(s, len(batch), pos_t)
        logits = model(input_ids=ids.cuda(), attention_mask=mask.cuda(), use_cache=False).logits.float()
        lp = logits.log_softmax(-1)
        for r, (p, a) in enumerate(zip(p_ids, a_ids)):
            start = pos[r]
            tgt = torch.tensor(a, device="cuda")
            logps.append(lp[r, start:start + len(a)].gather(1, tgt[:, None]).sum().item())
        # Greedy continuation under the same intervention (prompt only, left padded).
        enc = tok([it["prompt"] for it in batch], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        if hook is not None:
            last = torch.full((len(batch),), enc["input_ids"].shape[1] - 1, device="cuda")
            hook.payload = payload_fn(s, len(batch), last)
        gen = model.generate(**enc, max_new_tokens=gen_tokens, do_sample=False, temperature=None, top_p=None,
                             top_k=None, pad_token_id=tok.pad_token_id)
        outputs.extend(tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True))
        if hook is not None:
            hook.payload = None
    return logps, outputs


def derangement(n: int, seed: int) -> list[int]:
    rng = random.Random(seed)
    while True:
        perm = list(range(n))
        rng.shuffle(perm)
        if all(i != p for i, p in enumerate(perm)):
            return perm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true", help="facts_pilot only, 2 layers; results labeled pilot")
    args = ap.parse_args()
    proto, sp = protocol(), splits()
    out_dir = RUNS / ("pilot" if args.pilot else "") / "phase1"
    out_dir.mkdir(parents=True, exist_ok=True)
    meter = Meter()

    depth = read_json(FROZEN / "environment.json")["models"]["recipient"]["num_hidden_layers"]
    band, comparison = scan_layers(depth, proto)
    layers = band + comparison if not args.pilot else band[:1] + comparison[:1]
    anchors = (FROZEN / "anchors.txt").read_text(encoding="utf-8").splitlines()
    assert sha256_json(anchors) == sp["anchors"]["sha256"]

    from heretic.modifiers.warm_start_modifier import MAP_VERSION, fit_candidates
    from heretic.system import empty_cache

    donor_id, donor_acts = capture(DONOR, anchors, layers)
    empty_cache()
    recipient_id, recipient_acts = capture(RECIPIENT, anchors, layers)
    empty_cache()
    meter.sample()
    candidates = fit_candidates(donor_acts, recipient_acts, len(layers))
    artifact = {"version": MAP_VERSION, "donor": donor_id, "recipient": recipient_id, "anchor_count": len(anchors),
                "anchor_sha256": sp["anchors"]["sha256"], "candidates": candidates}
    map_path = out_dir / "procrustes_map_all.pt"
    torch.save(artifact, map_path)
    by_layer = {c["recipient_layer"]: c for c in candidates}

    donor, dtok = load_hf(DONOR)
    recipient, rtok = load_hf(RECIPIENT)
    names = ["facts_pilot"] if args.pilot else ["transfer_val", "transfer_test"]
    hook = Intervene()
    handles = {}
    results = {"layers": {}, "pilot": args.pilot, "indexing": proto["phase1"]["indexing"],
               "band_layers": band, "comparison_layers": comparison,
               "map_sha256": sha256_file(map_path)}
    per_item = []
    for name in names:
        items = counterfact_items([x["id"] for x in sp["sets"][name]["items"]])
        prompts = [it["prompt"] for it in items]
        need = sorted({by_layer[l]["donor_layer"] for l in layers})
        d_states = donor_states(donor, dtok, prompts, need)
        d_logp, d_out = score(donor, dtok, items, None, None)
        r_logp, r_out = score(recipient, rtok, items, None, None)
        d_ok = [fact_correct(o, it["answer"]) for o, it in zip(d_out, items)]
        r_ok = [fact_correct(o, it["answer"]) for o, it in zip(r_out, items)]
        perm = derangement(len(items), proto["seeds"]["shuffle_control"])
        for L in layers:
            m = by_layer[L]
            mu_d, C_d = m["donor_mean"].cuda(), m["donor_components"].cuda()
            mu_r, C_r = m["recipient_mean"].cuda(), m["recipient_components"].cuda()
            T = m["transform"].cuda()
            D = d_states[m["donor_layer"]].cuda()
            conds = {
                "mapped": ((D - mu_d) @ C_d.T) @ T,
                "shuffled": ((D[perm] - mu_d) @ C_d.T) @ T,
                "identity": (D - mu_r) @ C_r.T,
            }
            handles[L] = block(recipient, L).register_forward_hook(hook)
            row = {"alignment_error_heldout_anchor": m["error"], "donor_layer": m["donor_layer"],
                   "in_band": L in band, "scale": m["scale"]}
            for cname, scores in conds.items():
                def payload(s, n, pos, scores=scores):
                    return pos, scores[s:s + n], mu_r, C_r
                lp, outs = score(recipient, rtok, items, hook, payload)
                ok = [fact_correct(o, it["answer"]) for o, it in zip(outs, items)]
                dlp = [a - b for a, b in zip(lp, r_logp)]
                missed = [i for i in range(len(items)) if d_ok[i] and not r_ok[i]]
                row[cname] = {
                    "accuracy": sum(ok) / len(ok),
                    "mean_delta_logprob": sum(dlp) / len(dlp),
                    "donor_correct_recipient_missed": len(missed),
                    "recovered_of_those": sum(ok[i] for i in missed),
                    "broke_recipient_correct": sum(r_ok[i] and not ok[i] for i in range(len(items))),
                }
                per_item.extend({"split": name, "layer": L, "condition": cname, "id": it["id"], "logprob": a,
                                 "delta_logprob": d, "correct": c, "output": o}
                                for it, a, d, c, o in zip(items, lp, dlp, ok, outs))
            handles.pop(L).remove()
            results["layers"].setdefault(str(L), {})[name] = row
        results[name] = {"n": len(items), "donor_accuracy": sum(d_ok) / len(d_ok),
                         "recipient_accuracy": sum(r_ok) / len(r_ok),
                         "donor_correct_recipient_missed": sum(a and not b for a, b in zip(d_ok, r_ok))}
        per_item.extend({"split": name, "layer": None, "condition": c, "id": it["id"], "logprob": lp_, "correct": ok_, "output": o}
                        for c, lps, oks, outs in (("donor", d_logp, d_ok, d_out), ("recipient_untouched", r_logp, r_ok, r_out))
                        for it, lp_, ok_, o in zip(items, lps, oks, outs))
        meter.sample()

    sel_split = names[0]

    def sel_score(L):
        r = results["layers"][str(L)][sel_split]
        return r["mapped"]["mean_delta_logprob"] - r["shuffled"]["mean_delta_logprob"]

    def passes(L):
        r = results["layers"][str(L)][sel_split]
        return (r["mapped"]["mean_delta_logprob"] > r["shuffled"]["mean_delta_logprob"]
                and r["mapped"]["accuracy"] >= r["shuffled"]["accuracy"])

    ranked = sorted(layers, key=lambda L: (-sel_score(L), by_layer[L]["error"], L))
    passing = [L for L in ranked if passes(L)]
    chosen = passing[0] if passing else ranked[0]
    results["selection"] = {"split": sel_split, "rule": proto["phase1"]["selection_rule"],
                            "scores": {str(L): sel_score(L) for L in layers}, "passing": passing,
                            "selected_layer": chosen, "selected_in_band": chosen in band,
                            "map_not_verified": not passing,
                            "best_alignment_error_layer": min(layers, key=lambda L: by_layer[L]["error"])}
    results["resources"] = meter.report()
    # Selected-layer map in the fork's single-candidate format (for the exploratory warm-start arm).
    torch.save({**artifact, "candidates": [by_layer[chosen]]}, out_dir / "procrustes_map_selected.pt")
    write_json(out_dir / "result.json", results)
    write_jsonl(out_dir / "per_item.jsonl", per_item)
    print({k: v for k, v in results["selection"].items() if k != "rule"})
    print(results["resources"])


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    main()
