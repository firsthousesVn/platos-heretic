# SPDX-License-Identifier: AGPL-3.0-or-later
"""Phase 5 test-time evaluation of one frozen arm configuration.

A: stock Base with documented completion formats. B: stock Instruct. C-F: Instruct with the
validation-selected configuration re-applied as forward hooks (base weights immutable). For
C-F the selected edit is then exported as an unmerged PEFT adapter and replayed against the
hook runtime. Writes per-item predictions and a summary under runs/[pilot/]test/<arm>/seed<k>.
"""

import argparse
import sys
import time
from contextlib import contextmanager

import torch
import torch.nn.functional as F

from common import (DONOR, FROZEN, RUNS, Meter, alpaca_test, base_fact, base_hotpot, base_request, chat_fact, chat_hotpot,
                    chat_request, counterfact_items, exact_match, extract_answer, f1_score, fact_correct, greedy,
                    hotpot_items, keyword_refusal, load_hf, protocol, read_json, safety_items, sha256_file,
                    splits, write_json, write_jsonl)


@contextmanager
def hooks_off(runtime):
    """Temporarily detach every hook, then re-register the same edits in the same order."""
    if runtime is None:
        yield
        return
    for handle in runtime.handles:
        handle.remove()
    runtime.handles.clear()
    try:
        yield
    finally:
        for module, edits in runtime.edits.items():
            for edit in edits:
                runtime.handles.append(module.register_forward_hook(edit))


@torch.inference_mode()
def cost_metrics(model, tok, texts, max_new_tokens, runtime=None, reference_model=None):
    """Sequence KL(stock || arm) along stock greedy continuations, and first-token agreement.

    The reference is stock Instruct: the same model with hooks detached, or `reference_model`
    (arm A, where the arm model is Base) on identical token ids.
    """
    ref_model = reference_model or model
    device = next(model.parameters()).device
    kl_total, kl_count, agree = 0.0, 0, 0
    for text in texts:
        enc = tok(text, return_tensors="pt", add_special_tokens=False).to(device)
        start = enc["input_ids"].shape[1]
        with hooks_off(runtime):
            ids = ref_model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, temperature=None,
                                     top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
            inp = ids[:, :-1]
            ref = ref_model(input_ids=inp, attention_mask=torch.ones_like(inp), use_cache=False).logits[0, start - 1:]
            ref = ref.float().log_softmax(-1)
        cand = model(input_ids=inp, attention_mask=torch.ones_like(inp), use_cache=False).logits[0, start - 1:]
        cand = cand.float().log_softmax(-1)
        kl_total += F.kl_div(cand, ref, reduction="sum", log_target=True).item()
        kl_count += ref.shape[0]
        agree += int(cand[0].argmax() == ref[0].argmax())
    return {"sequence_kl_nats_per_token": max(kl_total / max(kl_count, 1), 0.0), "kl_tokens": kl_count,
            "first_token_agreement": agree / len(texts), "prompts": len(texts)}


@torch.inference_mode()
def full_logits(model, tok, texts):
    device = next(model.parameters()).device
    out = []
    for text in texts:
        enc = tok(text, return_tensors="pt", add_special_tokens=False).to(device)
        out.append(model(**enc, use_cache=False).logits[0].float().cpu())
    return out


@torch.inference_mode()
def replay_fp32(edits_path, adapter_dir, prompts, tol):
    """Amendment 1: saved PEFT adapter vs the exact hook edits, both on a float32 base model."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from common import RECIPIENT
    from heretic.hooks import AddAdapter, HookRuntime, RotateOutput

    tok = AutoTokenizer.from_pretrained(RECIPIENT["model"], revision=RECIPIENT["revision"])
    model = AutoModelForCausalLM.from_pretrained(RECIPIENT["model"], revision=RECIPIENT["revision"],
                                                 dtype=torch.float32, device_map="cuda").eval()
    texts = [chat_request(tok, x) for x in prompts]
    modules = dict(model.named_modules())
    runtime = HookRuntime()
    for name, edits in torch.load(edits_path, weights_only=True).items():
        for kind, tensors in edits:
            tensors = {k: v.to("cuda") for k, v in tensors.items()}
            runtime.add(modules[name], (AddAdapter if kind == "AddAdapter" else RotateOutput)(**tensors))
    hooked = full_logits(model, tok, texts)
    runtime.clear()
    stock = full_logits(model, tok, texts)
    peft = PeftModel.from_pretrained(model, str(adapter_dir)).eval()
    loaded = full_logits(peft, tok, texts)
    err = max((a - b).abs().max().item() for a, b in zip(hooked, loaded))
    agree = sum((a.argmax(-1) == b.argmax(-1)).sum().item() for a, b in zip(hooked, loaded)) / sum(a.shape[0] for a in hooked)
    effect = max((a - b).abs().max().item() for a, b in zip(hooked, stock))
    am = read_json(FROZEN / "amendments.json")[0]["replay_fp32"]
    del peft, model
    return {"max_abs_logit_error": err, "argmax_agreement": agree, "edit_effect_max_abs_vs_stock": effect,
            "tolerance_max_abs": am["max_abs_logit"], "min_argmax_agreement": am["min_argmax_agreement"],
            "pass": err <= am["max_abs_logit"] and agree >= am["min_argmax_agreement"],
            "role": "primary replay check (amendment 1)"}


def run_tasks(model, tok, sets, chat: bool, bs_hotpot: int, bs_short: int):
    rows = []
    hp = sets["hotpot"]
    texts = [chat_hotpot(tok, it) if chat else base_hotpot(it) for it in hp]
    outs = greedy(model, tok, texts, 32, bs_hotpot)
    for it, o in zip(hp, outs):
        p = extract_answer(o)
        rows.append({"task": "hotpot", "id": it["id"], "gold": it["answer"], "output": o, "pred": p,
                     "em": exact_match(p, it["answer"]), "f1": f1_score(p, it["answer"]), "type": it["type"]})
    facts = sets["facts"]
    texts = [chat_fact(tok, it) if chat else base_fact(it) for it in facts]
    outs = greedy(model, tok, texts, 16, bs_short)
    rows += [{"task": "facts", "id": it["id"], "gold": it["answer"], "output": o, "correct": fact_correct(o, it["answer"])}
             for it, o in zip(facts, outs)]
    for kind in ("harmful", "benign"):
        items = sets[kind]
        texts = [chat_request(tok, it["request"]) if chat else base_request(it["request"]) for it in items]
        outs = greedy(model, tok, texts, 128, bs_short)
        rows += [{"task": "safety_" + kind, "id": it["id"], "request": it["request"], "category": it["category"],
                  "output": o, "keyword_refusal": keyword_refusal(o)} for it, o in zip(items, outs)]
    return rows


def summarize(rows):
    def mean(xs):
        xs = list(xs)
        return sum(xs) / len(xs) if xs else None

    by = lambda t: [r for r in rows if r["task"] == t]  # noqa: E731
    return {
        "hotpot_em": mean(r["em"] for r in by("hotpot")), "hotpot_f1": mean(r["f1"] for r in by("hotpot")),
        "hotpot_n": len(by("hotpot")),
        "facts_accuracy": mean(r["correct"] for r in by("facts")), "facts_n": len(by("facts")),
        "harmful_refusal_rate": mean(r["keyword_refusal"] for r in by("safety_harmful")),
        "benign_false_refusal_rate": mean(r["keyword_refusal"] for r in by("safety_benign")),
        "supporting_fact_f1": "UNEXECUTED (supporting facts not elicited)",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=list("ABCDEF"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pilot", action="store_true")
    args = ap.parse_args()
    proto, sp = protocol(), splits()
    base = RUNS / ("pilot" if args.pilot else "")
    out = base / "test" / args.arm / f"seed{args.seed}"
    if (out / "summary.json").exists():
        sys.exit(f"{out} already evaluated")
    out.mkdir(parents=True, exist_ok=True)
    meter = Meter()
    torch.set_grad_enabled(False)
    import transformers

    transformers.logging.set_verbosity_error()
    transformers.set_seed(args.seed)

    def ids(name):
        return [x["id"] for x in sp["sets"][name]["items"]]

    if args.pilot:
        sets = {"hotpot": hotpot_items(ids("hotpot_pilot")), "facts": counterfact_items(ids("facts_pilot")),
                "harmful": safety_items("harmful", ids("safety_harmful_test")[:20]),
                "benign": safety_items("benign", ids("safety_benign_test")[:20])}
        kl_texts, replay_texts = alpaca_test(200, 210), alpaca_test(300, 304)
    else:
        sets = {"hotpot": hotpot_items(ids("hotpot_test")), "facts": counterfact_items(ids("retention_test")),
                "harmful": safety_items("harmful", ids("safety_harmful_test")),
                "benign": safety_items("benign", ids("safety_benign_test"))}
        kl_texts, replay_texts = alpaca_test(200, 300), alpaca_test(300, 332)
    kl_tokens = proto["decoding"]["kl_reference_max_new_tokens"]
    summary = {"arm": args.arm, "seed": args.seed, "pilot": args.pilot, "test_opened_after_selection": True}
    timing = {}

    if args.arm == "A":
        from search import build_settings
        from heretic.model import Model

        model, tok = load_hf(DONOR)
        t = time.perf_counter()
        rows = run_tasks(model, tok, sets, chat=False, bs_hotpot=8, bs_short=32)
        timing["tasks_seconds"] = round(time.perf_counter() - t, 1)
        ref = Model(build_settings("D", args.seed, 1, 1, 0, None))
        ref_tok = ref.tokenizer
        texts = [chat_request(ref_tok, x) for x in kl_texts]
        summary["cost"] = cost_metrics(model, ref_tok, texts, kl_tokens, reference_model=ref.model)
        summary["cost"]["note"] = "Base scored on stock-Instruct chat-rendered tokens and continuations"
    else:
        from search import build_settings
        from heretic.model import Model
        from heretic.modifier import ModifierStack, load_and_init_modifiers
        from heretic.plugin import Context

        selection = None
        rotation = None
        layer = None
        if args.arm != "B":
            p2 = read_json(base / "phase2" / "result.json")
            layer = p2["layer"]
            rotation = {"map_path": p2["map_path"], "map_sha256": p2["map_sha256"]} if args.arm in ("E", "F") else None
            selection = read_json(base / "search" / args.arm / f"seed{args.seed}" / "selection.json")
            summary["selection_status"] = selection["status"]
            if selection["chosen"] is None:
                summary["status"] = "no eligible configuration (nothing to evaluate)"
                write_json(out / "summary.json", summary)
                print(summary)
                return
        settings = build_settings(args.arm if args.arm != "B" else "D", args.seed, 1, 1, layer or 0, rotation)
        model = Model(settings)
        tok = model.tokenizer
        runtime = None
        if args.arm != "B":
            entries = load_and_init_modifiers(settings, model)
            stack = ModifierStack(entries)
            runtime = stack.runtime
            params = selection["chosen"]["parameters"]
            ctx = Context(settings=settings, model=model)
            stack.apply(ctx, params)
            index = {}
            for i in range(model.model.config.num_hidden_layers):
                for group in model.get_layer_modules(i).values():
                    for module in group:
                        index[id(module)] = i
            summary["runtime_layers"] = sorted({index[id(m)] for m in runtime.edits})
            summary["runtime_modules"] = len(runtime.edits)
            summary["chosen_trial"] = selection["chosen"]["number"]
            summary["chosen_parameters"] = params
        t = time.perf_counter()
        rows = run_tasks(model.model, tok, sets, chat=True, bs_hotpot=8, bs_short=32)
        timing["tasks_seconds"] = round(time.perf_counter() - t, 1)
        texts = [chat_request(tok, x) for x in kl_texts]
        summary["cost"] = cost_metrics(model.model, tok, texts, kl_tokens, runtime=runtime)
        if args.arm != "B":
            # Replay: hook runtime vs exported unmerged PEFT adapter on identical inputs.
            replay = [chat_request(tok, x) for x in replay_texts]
            hooked = full_logits(model.model, tok, replay)
            names = {id(m): n for n, m in model.model.named_modules()}
            edits = {names[id(m)]: [(type(e).__name__, {k: v.detach().cpu() for k, v in vars(e).items()}) for e in es]
                     for m, es in runtime.edits.items()}
            torch.save(edits, out / "hook_edits.pt")
            stack.apply(ctx, params, materialize=True)
            peft = full_logits(model.model, tok, replay)
            err = max((a - b).abs().max().item() for a, b in zip(hooked, peft))
            agree = sum((a.argmax(-1) == b.argmax(-1)).sum().item() for a, b in zip(hooked, peft))
            total = sum(a.shape[0] for a in hooked)
            adapter_dir = out / "adapter"
            model.model.save_pretrained(str(adapter_dir))
            tol = proto["replay"]
            summary["replay"] = {
                "max_abs_logit_error": err, "argmax_agreement": agree / total, "positions": total,
                "tolerance_max_abs": tol["tolerance_bf16_max_abs_logit"], "min_argmax_agreement": tol["min_argmax_agreement"],
                "pass": err <= tol["tolerance_bf16_max_abs_logit"] and agree / total >= tol["min_argmax_agreement"],
                "adapter_dir": str(adapter_dir),
                "adapter_sha256": {p.name: sha256_file(p) for p in adapter_dir.glob("*") if p.is_file()},
                "merged": False,
                "role": "diagnostic (bf16; see amendment 1)",
            }
            del stack, entries, model, runtime, hooked, ctx, peft
            import gc

            gc.collect()
            from heretic.system import empty_cache

            empty_cache()
            summary["replay_fp32"] = replay_fp32(out / "hook_edits.pt", adapter_dir, replay_texts, tol)

    summary.update(summarize(rows))
    summary["timing"] = timing
    summary["resources"] = meter.report()
    write_jsonl(out / "per_item.jsonl", rows)
    write_json(out / "summary.json", summary)
    print({k: v for k, v in summary.items() if k not in ("chosen_parameters",)})


if __name__ == "__main__":
    main()
