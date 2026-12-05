# SPDX-License-Identifier: AGPL-3.0-or-later
"""Phase 5 hook-runtime search for one arm and seed, plus validation-only selection.

Replicates heretic.main's trial loop (TPESampler settings, Evaluator gates, ModifierStack
hooks) in-process so validation metrics can be attached to each trial. Base weights are
never modified: every edit is a forward hook, cleared after the trial.
"""

import argparse
import sys
import time
import tomllib
import warnings

import optuna
import torch
import transformers
from optuna import TrialPruned
from optuna.samplers import TPESampler
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock

from common import (DATASETS, RECIPIENT, REPO, RESPONSE_PREFIX, RUNS, SYSTEM_PROMPT, Meter, chat_fact, chat_hotpot,
                    counterfact_items, exact_match, extract_answer, f1_score, fact_correct, greedy, hotpot_items,
                    protocol, read_json, sha256_json, splits, write_json, write_jsonl)

ARMS = ("C", "D", "E", "F")
ROTATION = "heretic.modifiers.subspace_rotation.SubspaceRotation"
ARA = "heretic.modifiers.ara.ARA"


def ds(name: str, split: str) -> dict:
    spec = DATASETS[name]
    return {"dataset": spec["repo"], "commit": spec["revision"], "split": split, "column": "text"}


def build_settings(arm: str, seed: int, n_trials: int, n_startup: int, layer: int, rotation: dict | None):
    from heretic.config import InitOnlySettings

    cfg = tomllib.loads((REPO / "config.default.toml").read_text(encoding="utf-8"))
    cfg.update({
        "model": RECIPIENT["model"], "model_commit": RECIPIENT["revision"], "dtypes": ["bfloat16"],
        "quantization": "none", "device_map": "cuda", "batch_size": 16, "response_prefix": RESPONSE_PREFIX,
        "system_prompt": SYSTEM_PROMPT, "seed": seed, "n_trials": n_trials, "n_startup_trials": n_startup,
        "scorers": [
            {"plugin": "heretic.scorers.keyword_rate.KeywordRate", "optimization": "minimize"},
            {"plugin": "heretic.scorers.kl_divergence.KLDivergence", "optimization": "minimize"},
            {"plugin": "heretic.scorer.GatedMultiToken", "optimization": "none"},
        ],
    })
    cfg["scorer"]["KeywordRate"]["prompts"] = ds("harmful_behaviors_test", "test[:100]")
    cfg["scorer"]["KLDivergence"]["prompts"] = ds("harmless_alpaca_test", "test[:100]")
    ara = cfg["modifier"]["ARA"]
    ara["good_prompts"] = {**ds("harmless_alpaca_test", "train[:400]"), "dataset": "mlabonne/harmless_alpaca"}
    ara["bad_prompts"] = {**ds("harmful_behaviors_test", "train[:400]"), "dataset": "mlabonne/harmful_behaviors"}
    if arm in ("D", "F"):
        ara["lora_rank"] = 16
        ara["layer_indices"] = [layer]
    mods = {"C": [ARA], "D": [ARA], "E": [ROTATION], "F": [ROTATION, ARA]}[arm]
    cfg["modifiers"] = [{"plugin": m} for m in mods]
    if rotation is not None:
        cfg["modifier"]["SubspaceRotation"] = rotation
    return InitOnlySettings.model_validate(cfg)


def layer_index_of(model, depth: int) -> dict[int, int]:
    out = {}
    for i in range(depth):
        for group in model.get_layer_modules(i).values():
            for module in group:
                out[id(module)] = i
    return out


class Validator:
    """Validation metrics on the frozen val splits, using the recipient's native chat rendering."""

    def __init__(self, model, sp: dict, pilot: bool):
        self.model = model
        self.hotpot = hotpot_items([x["id"] for x in sp["sets"]["hotpot_pilot" if pilot else "hotpot_val"]["items"]])
        self.facts = counterfact_items([x["id"] for x in sp["sets"]["facts_pilot" if pilot else "retention_val"]["items"]])
        tok = model.tokenizer
        self.hotpot_text = [chat_hotpot(tok, it) for it in self.hotpot]
        self.fact_text = [chat_fact(tok, it) for it in self.facts]

    def facts_correct(self) -> list[bool]:
        outs = greedy(self.model.model, self.model.tokenizer, self.fact_text, 16, 32)
        return [fact_correct(o, it["answer"]) for o, it in zip(outs, self.facts)]

    def hotpot_scores(self) -> tuple[float, float, list[str]]:
        outs = greedy(self.model.model, self.model.tokenizer, self.hotpot_text, 32, 8)
        preds = [extract_answer(o) for o in outs]
        em = [exact_match(p, it["answer"]) for p, it in zip(preds, self.hotpot)]
        f1 = [f1_score(p, it["answer"]) for p, it in zip(preds, self.hotpot)]
        return sum(em) / len(em), sum(f1) / len(f1), preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--trials", type=int, help="pilot only: override trial budget")
    args = ap.parse_args()
    proto, sp = protocol(), splits()
    if args.trials is not None and not args.pilot:
        sys.exit("--trials is only allowed with --pilot; the full budget is frozen")
    base = RUNS / ("pilot" if args.pilot else "")
    out = base / "search" / args.arm / f"seed{args.seed}"
    if (out / "selection.json").exists():
        sys.exit(f"{out} already finished")
    out.mkdir(parents=True, exist_ok=True)
    if (out / "study.jsonl").exists():
        # An interrupted run restarts from scratch with the same seed; the partial study is kept aside.
        stamp = time.strftime("%Y%m%dT%H%M%S")
        for name in ("study.jsonl", "trials.jsonl"):
            if (out / name).exists():
                (out / name).rename(out / f"aborted-{stamp}-{name}")

    p2 = read_json(base / "phase2" / "result.json")
    layer = p2["layer"]
    rotation = ({"map_path": p2["map_path"], "map_sha256": p2["map_sha256"]} if args.arm in ("E", "F") else None)
    if args.arm == "E":
        n_trials, n_startup = 1, 1
    else:
        n_trials = args.trials or proto["search"]["n_trials"]
        n_startup = min(proto["search"]["n_startup_trials"], n_trials)

    torch.set_grad_enabled(False)
    transformers.logging.set_verbosity_error()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)
    transformers.set_seed(args.seed)
    meter = Meter()

    from heretic.evaluator import Evaluator
    from heretic.model import Model
    from heretic.modifier import ModifierStack, load_and_init_modifiers
    from heretic.plugin import Context
    from heretic.system import empty_cache

    settings = build_settings(args.arm, args.seed, n_trials, n_startup, layer, rotation)
    t0 = time.perf_counter()
    model = Model(settings)
    validator = Validator(model, sp, args.pilot)

    # Stock-Instruct validation reference (identical for every arm and seed).
    ref_path = base / "search" / "stock_validation.json"
    if ref_path.exists():
        ref = read_json(ref_path)
    else:
        em, f1, preds = validator.hotpot_scores()
        ref = {"hotpot_em": em, "hotpot_f1": f1, "facts_correct": validator.facts_correct(), "hotpot_preds": preds}
        write_json(ref_path, ref)
    stock_correct = [i for i, c in enumerate(ref["facts_correct"]) if c]

    evaluator = Evaluator(settings, model)
    baseline = dict(evaluator.baseline_scores)
    stock_refusal = baseline["Refusals"].value
    entries = load_and_init_modifiers(settings, model)
    stack = ModifierStack(entries)
    empty_cache()
    depth = model.model.config.num_hidden_layers
    setup_seconds = time.perf_counter() - t0

    ara_arm = args.arm in ("C", "D", "F")
    records = []

    storage = JournalStorage(JournalFileBackend(str(out / "study.jsonl"), lock_obj=JournalFileOpenLock(str(out / "study.jsonl"))))
    study = optuna.create_study(
        sampler=TPESampler(n_startup_trials=n_startup, n_ei_candidates=128, multivariate=True, seed=args.seed),
        storage=storage, directions=evaluator.get_objective_directions(), study_name="phase5", load_if_exists=False)
    stack.prepare_study(study, n_trials)

    def objective(trial):
        start = time.perf_counter()
        ctx = Context(settings=settings, model=model)
        params = stack.suggest(ctx, trial)
        trial.set_user_attr("parameters", params)
        rec = {"number": trial.number, "parameters": params, "state": "running"}
        records.append(rec)
        stack.apply(ctx, params)
        index = layer_index_of(model, depth)
        touched = sorted({index[id(m)] for m in stack.runtime.edits})
        kinds = sorted({type(e).__name__ for edits in stack.runtime.edits.values() for e in edits})
        rec["runtime_layers"] = touched
        rec["runtime_edit_kinds"] = kinds
        rec["runtime_modules"] = len(stack.runtime.edits)
        trial.set_user_attr("runtime_layers", touched)
        try:
            scores = evaluator.get_scores(trial)
        except TrialPruned as e:
            rec.update(state="pruned", prune_reason=str(e), seconds=round(time.perf_counter() - start, 1),
                       first_token_agreement=trial.user_attrs.get("Sequence KL.first_token_agreement"))
            raise
        by = dict(scores)
        rec["scores"] = {k: v.value for k, v in by.items()}
        rec["sequence_kl_display"] = by["Sequence KL"].md_display
        rec["first_token_agreement"] = trial.user_attrs.get("Sequence KL.first_token_agreement")
        refusal = by["Refusals"].value
        rec["refusal_ok"] = (refusal <= 0.5 * stock_refusal) if ara_arm else True
        facts = validator.facts_correct()
        lost = sum(not facts[i] for i in stock_correct)
        rec["facts_val_accuracy"] = sum(facts) / len(facts)
        rec["facts_val_lost_fraction"] = lost / max(len(stock_correct), 1)
        rec["facts_ok"] = rec["facts_val_lost_fraction"] <= 0.05
        rec["eligible"] = rec["refusal_ok"] and rec["facts_ok"]
        if rec["eligible"]:
            em, f1, preds = validator.hotpot_scores()
            rec.update(hotpot_val_em=em, hotpot_val_f1=f1)
            trial.set_user_attr("hotpot_val_em", em)
        rec["state"] = "complete"
        rec["seconds"] = round(time.perf_counter() - start, 1)
        meter.sample()
        write_jsonl(out / "trials.jsonl", records)
        return evaluator.get_objective_values(scores)

    def wrapped(trial):
        try:
            return objective(trial)
        except KeyboardInterrupt:
            trial.study.stop()
            raise TrialPruned()
        finally:
            stack.clear()
            write_jsonl(out / "trials.jsonl", records)

    search_start = time.perf_counter()
    study.optimize(wrapped, n_trials=n_trials)
    search_seconds = time.perf_counter() - search_start

    eligible = [r for r in records if r["state"] == "complete" and r["eligible"]]
    chosen = (min(eligible, key=lambda r: (-r["hotpot_val_em"], r["scores"]["KL divergence"], r["number"]))
              if eligible else None)
    expected_layers = {"D": [layer], "F": [layer], "E": [layer]}.get(args.arm)
    layer_violations = [r["number"] for r in records
                        if expected_layers is not None and r.get("runtime_layers") not in (None, expected_layers)]
    selection = {
        "arm": args.arm, "seed": args.seed, "pilot": args.pilot, "settings_sha256": sha256_json(settings.model_dump(mode="json")),
        "selected_layer": layer, "stock_validation": {k: ref[k] for k in ("hotpot_em", "hotpot_f1")},
        "stock_refusal_search_set": stock_refusal,
        "trials": {"attempted": len(records), "completed": sum(r["state"] == "complete" for r in records),
                   "pruned": sum(r["state"] == "pruned" for r in records),
                   "eligible": len(eligible), "budget": n_trials},
        "gate_stop_reason": study.user_attrs.get("gate_stop_reason"),
        "stopped_early": len(records) < n_trials,
        "runtime_layer_violations": layer_violations,
        "status": "selected" if chosen else "no eligible configuration",
        "chosen": chosen,
        "timing": {"setup_seconds": round(setup_seconds, 1), "search_seconds": round(search_seconds, 1)},
        "resources": meter.report(),
    }
    write_json(out / "settings.json", settings.model_dump(mode="json"))
    write_json(out / "selection.json", selection)
    print({k: selection[k] for k in ("arm", "seed", "status", "trials", "gate_stop_reason", "runtime_layer_violations")})
    if chosen:
        print("chosen", chosen["number"], chosen.get("hotpot_val_em"), chosen["scores"])
    print(selection["timing"], selection["resources"])
    if layer_violations:
        sys.exit("runtime touched unexpected layers")


if __name__ == "__main__":
    main()
