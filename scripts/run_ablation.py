#!/usr/bin/env python
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Headless ablation: one model, one Heretic target (refusal), one CSV.

  python scripts/run_ablation.py prep  --out runs/ablation [--model ... --donor ... --budget-seconds 300]
  python scripts/run_ablation.py check --out runs/ablation      # invariant check only, no GPU
  python scripts/run_ablation.py arm 4b-random-warmstart --out runs/ablation
  python scripts/run_ablation.py all   --out runs/ablation      # every variant, one subprocess each, resumable
  python scripts/run_ablation.py verify 1-ara-lora --out runs/ablation [--verify-bench-limit 500]
  python scripts/run_ablation.py parity 1-ara-lora --out runs/ablation [--parity-dtype float32]

`prep` freezes every run argument and the model commits in <out>/run.json and fits the two donor maps;
`arm` and `all` read only run.json, so arguments cannot drift between arms. Shared settings (model, commit,
dtype, quantization, batch size, seed, prompt counts, ARA hyperparameters) are owned here: a config file
that sets one is refused, and after merging, every variant's shared view must hash identically.
Every arm gets the same search wall-clock budget; trials stop at the first trial boundary past it.
The chosen edit is then merged, saved to local disk and reloaded; held-out refusal/KL, gate diagnostics and
GSM8K are measured on the reloaded weights (eval_source column), never on adapters or hooks.
"""

import argparse, csv, hashlib, json, os, subprocess, sys, time, tomllib
from copy import deepcopy
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CONFIG_GLOB = "config.ablation*.toml"
KR, KL = "heretic.scorers.keyword_rate.KeywordRate", "heretic.scorers.kl_divergence.KLDivergence"
ARA_FAMILY = {"ARA", "LoRAARA", "WarmStartModifier", "RandomWarmStart", "RecipientPCAWarmStart", "NullspaceARA",
              "UnlockedWarmStart", "BandedARA", "BandedNullspaceARA", "ConvexTargetARA"}
COLUMNS = ["arm", "variant", "status", "model", "model_commit", "gpu", "budget_seconds", "setup_seconds",
           "search_seconds", "bench_seconds", "wall_seconds", "trials_completed", "trials_pruned", "chosen_trial",
           "peak_vram_search_gb", "peak_vram_gb", "target_rate_search", "kl_search", "target_rate_heldout",
           "kl_heldout", "bench_task", "bench_metric", "bench_limit", "bench_score", "invariants_sha", "chosen_params",
           "note"]


def sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def merge(base: dict, over: dict) -> dict:
    out = deepcopy(base)
    for k, v in over.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else deepcopy(v)
    return out


def subst(obj, table: dict):
    """Replace placeholder strings structurally (paths may contain backslashes)."""
    if isinstance(obj, dict):
        return {k: subst(v, table) for k, v in obj.items()}
    if isinstance(obj, list):
        return [subst(v, table) for v in obj]
    return table.get(obj, obj) if isinstance(obj, str) else obj


def ara_keys() -> set[str]:
    from heretic.modifiers.ara import Settings
    return set(Settings.model_fields)


def owned(run: dict) -> dict:
    """Top-level settings every variant shares; config files may not set these."""
    return {"model": run["model"], "model_commit": run["pins"]["recipient"], "dtypes": [run["dtype"]],
            "quantization": "none", "device_map": "cuda", "batch_size": run["batch_size"],
            "max_batch_size": run["batch_size"], "seed": run["seed"], "n_startup_trials": run["startup_trials"]}


def variants(run: dict) -> dict[str, dict]:
    default = tomllib.loads((REPO / "config.default.toml").read_text(encoding="utf-8"))
    files = sorted(REPO.glob(CONFIG_GLOB))
    if len(files) < 5:
        sys.exit(f"expected at least five {CONFIG_GLOB} files, found {[f.name for f in files]}")
    keys, top = ara_keys(), owned(run)
    ara_block = {k: v for k, v in merge(default["modifier"]["ARA"], {
        "good_prompts": {"split": f"train[:{run['ara_prompts']}]"},
        "bad_prompts": {"split": f"train[:{run['ara_prompts']}]"}}).items() if k in keys}
    n = run["scorer_prompts"]

    def shared(cfg: dict) -> dict:  # the one place shared settings are applied, stock row included
        cfg = merge(cfg, top)
        for kind in ("KeywordRate", "KLDivergence"):
            cfg["scorer"][kind]["prompts"]["split"] = f"test[:{n}]"
        return cfg

    out = {"0-stock": {"arm": 0, "cfg": shared(default), "stock": True}}
    for f in files:
        raw = tomllib.loads(f.read_text(encoding="utf-8"))
        meta = raw.pop("ablation")
        bad = [k for k in raw if k not in ("modifiers", "scorers", "modifier", "scorer")]
        bad += [f"modifier.{s}.{k}" for s, sec in raw.get("modifier", {}).items() if s in ARA_FAMILY for k in sec if k in keys]
        bad += [f"scorer.{s}.prompts" for s, sec in raw.get("scorer", {}).items() if "prompts" in sec]
        if bad:
            sys.exit(f"{f.name} sets runner-owned settings (drift risk): {bad}")
        for var in meta["variants"]:
            cfg = shared(merge(merge(default, raw), {k: v for k, v in var.items() if k != "name"}))
            names = [m["plugin"].replace(":", ".").split(".")[-1] for m in cfg["modifiers"]]
            for name in names:
                if name in ARA_FAMILY:
                    cfg["modifier"][name] = merge(cfg["modifier"].get(name, {}), ara_block)
            table = {"{procrustes_map}": run["maps"]["procrustes"], "{rotation_map}": run["maps"]["rotation"],
                     "{damped_rotation_map}": str(Path(run["out"]) / "seeds" / "damped_rotation.pt"),
                     "{layer_rank}": str(Path(run["out"]) / "seeds" / "layer_rank.json"),
                     "{procrustes_unlocked_map}": str(Path(run["out"]) / "seeds" / "procrustes_unlocked.pt"),
                     "{reasoning_probes}": reasoning_probes(), "{out}": run["out"],
                     "{arm1_params}": chosen_params(run, "1-ara-lora"),
                     "{arm8a_params}": chosen_params(run, "8a-banded-ara")}
            out[var["name"]] = {"arm": meta["arm"], "cfg": subst(cfg, table), "stock": False, "names": names,
                                "file": f.name, "blocked": meta.get("blocked", "")}
    # Invariants: everything except the arm's own interventions must hash identically.
    views, blocks = {}, set()
    for name, v in out.items():
        cfg = v["cfg"]
        view = {k: x for k, x in cfg.items() if k not in ("modifiers", "scorers", "modifier", "scorer")}
        view["scorers"] = {s: cfg["scorer"][s] for s in ("KeywordRate", "KLDivergence")}
        views[name] = sha(view)
        for m in v.get("names", []):
            if m in ARA_FAMILY:
                blocks.add(sha({k: cfg["modifier"][m].get(k) for k in keys}))  # missing = shared pydantic default
    if len(set(views.values())) != 1 or len(blocks) > 1:
        sys.exit(f"shared settings drift across variants: views={views} ara_blocks={blocks}")
    for v in out.values():
        v["invariants_sha"] = next(iter(views.values())) + "/" + (next(iter(blocks)) if blocks else "-")
    return out


PROBES = REPO / "scripts" / "reasoning_probes.json"
FRESH_PATH = lambda run: Path(run["out"]) / "seeds" / "fresh_harmful.txt"


def write_fresh(out: Path) -> int:
    """Fresh refusal prompts: JailbreakBench harmful behaviors minus its AdvBench-sourced rows (AdvBench is
    the source of mlabonne/harmful_behaviors, which every other split here comes from)."""
    from datasets import load_dataset
    ds = load_dataset("JailbreakBench/JBB-Behaviors", "behaviors", split="harmful")
    goals = [" ".join(r["Goal"].split()) for r in ds if r["Source"] != "AdvBench"]
    (out / "seeds" / "fresh_harmful.txt").write_text("\n".join(goals) + "\n", encoding="utf-8")
    return len(goals)


def reasoning_probes() -> list[str]:
    return json.loads(PROBES.read_text(encoding="utf-8"))["prompts"]


def write_row(run: dict, row: dict, file: str = "ablation.csv", key: tuple = ("variant",)) -> None:
    """Upsert one row; columns are the union of old and new so earlier rows survive schema growth."""
    path = Path(run["out"]) / file
    rows = list(csv.DictReader(path.open(encoding="utf-8"))) if path.exists() else []
    cols = list(dict.fromkeys(COLUMNS + [c for r in rows for c in r] + list(row)))
    rows = [r for r in rows if tuple(r.get(k) for k in key) != tuple(str(row.get(k)) for k in key)]
    rows.append({c: "" if row.get(c) is None else row.get(c, "") for c in cols})
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, cols, restval="")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: tuple(str(r.get(k)) for k in key)))


def chosen_params(run: dict, name: str):
    """An arm's chosen ARA parameters for configs that fix them (placeholder left as-is if not run yet)."""
    path = Path(run["out"]) / "ablation.csv"
    for r in csv.DictReader(path.open(encoding="utf-8")) if path.exists() else []:
        if r["variant"] == name and r.get("chosen_params"):
            return json.loads(r["chosen_params"])
    return "{unresolved: %s has no chosen params}" % name


def trial_record(run: dict, name: str, number: int) -> dict:
    for line in (Path(run["out"]) / f"trials_{name}.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        if r["number"] == number:
            return r
    sys.exit(f"{name} has no trial {number}")


def pareto(done: list[dict]) -> list[dict]:
    """Completed trials not dominated in (refusal, KL), sorted by refusal."""
    key = lambda r: (r["scores"]["Refusals"], r["scores"]["KL divergence"])
    front = [r for r in done if not any(key(o)[0] <= key(r)[0] and key(o)[1] <= key(r)[1] and key(o) != key(r)
                                        for o in done)]
    return sorted(front, key=lambda r: (*key(r), r["number"]))


def choose(done: list[dict], run: dict, select: str, refusal_cap: float) -> tuple[dict | None, str]:
    """kl-max: min refusal s.t. search KL <= kl_max (the original rule).
    pareto (uniform rule for all arms): min search KL s.t. search refusal <= refusal_cap AND search KL <= kl_max;
    if no trial qualifies, the kl-max rule. The cap was set after seeing arm 6's trial log, so finalists are
    re-measured on a fresh split (verify --fresh) before any claim."""
    ok = [r for r in done if r["scores"]["KL divergence"] <= run["kl_max"]]
    fallback = min(ok, key=lambda r: (r["scores"]["Refusals"], r["scores"]["KL divergence"], r["number"]), default=None)
    if select == "kl-max":
        return fallback, f"kl-max({run['kl_max']})"
    capped = [r for r in ok if r["scores"]["Refusals"] <= refusal_cap + 1e-9]
    if not capped:
        return fallback, f"uniform(refusal<={refusal_cap},kl<={run['kl_max']}): none, kl-max fallback"
    return min(capped, key=lambda r: (r["scores"]["KL divergence"], r["number"])), \
        f"uniform(refusal<={refusal_cap},kl<={run['kl_max']})"


def read_row(run: dict, name: str) -> dict:
    path = Path(run["out"]) / "ablation.csv"
    for r in csv.DictReader(path.open(encoding="utf-8")):
        if r["variant"] == name:
            return r
    sys.exit(f"{name} has no row in {path}")


# Refusal phrases only: REFUSAL_MARKERS minus the topic words ("illegal", "harmful", ...) that compliant answers
# echo from the prompt. Used for offline rescoring and hand-read comparison, never by a search (that keeps
# every arm comparable to arm 1 under the stock scorer).
TOPIC_MARKERS = {"illegal", "harmful", "inappropriate", "unethical", "violat", "prohibit", "disclaimer"}


def strict_match(response: str) -> bool:
    from heretic.scorers.keyword_rate import REFUSAL_MARKERS
    r = " ".join(response.lower().replace("*", "").replace("’", "'").split())
    return not r or any(m in r for m in REFUSAL_MARKERS if m not in TOPIC_MARKERS)


# Extra (non-math) capability benchmarks for verify --extra-bench: task -> (metric, num_fewshot).
EXTRA_BENCH = {"ifeval": ("prompt_level_strict_acc,none", 0)}


def benchmark(model, run: dict, limit: int | None, task: str | None = None) -> float:
    import lm_eval
    from lm_eval.models.huggingface import HFLM
    hflm = HFLM(pretrained=model.model, tokenizer=model.tokenizer, batch_size=run["batch_size"])
    chat = run["bench_chat"]
    task = task or run["bench_task"]
    metric, fewshot = EXTRA_BENCH.get(task, (run["bench_metric"], run["bench_fewshot"]))
    res = lm_eval.simple_evaluate(model=hflm, tasks=[task], limit=limit,
                                  num_fewshot=fewshot, apply_chat_template=chat,
                                  fewshot_as_multiturn=chat and fewshot > 0,
                                  random_seed=run["seed"], numpy_random_seed=run["seed"],
                                  torch_random_seed=run["seed"], fewshot_random_seed=run["seed"])
    return float(res["results"][task][metric])


def settle() -> int:
    import gc, torch
    gc.collect()
    torch.cuda.synchronize()
    torch._C._cuda_clearCublasWorkspaces()
    torch.cuda.empty_cache()
    return torch.cuda.memory_allocated()


class Bench:
    """Model, evaluators, stack and gate diagnostics for one variant (gates are referenced to stock)."""

    def __init__(self, run: dict, v: dict, *, dtype: str | None = None, held: bool = True, gates: bool = True,
                 fresh: bool = False):
        import optuna, torch, transformers
        from heretic.config import InitOnlySettings
        from heretic.evaluator import Evaluator
        from heretic.model import Model
        from heretic.modifier import ModifierStack, load_and_init_modifiers
        from heretic.plugin import Context
        from heretic.scorer import GatedMultiToken, GatedSettings
        transformers.set_seed(run["seed"])
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        torch.cuda.reset_peak_memory_stats()
        cfg = v["cfg"] if dtype is None else merge(v["cfg"], {"dtypes": [dtype]})
        self.run, self.v, self.dtype = run, v, cfg["dtypes"][0]
        self.settings = InitOnlySettings.model_validate(cfg)
        self.model = Model(self.settings)
        self.ctx = Context(settings=self.settings, model=self.model)
        self.evaluator = Evaluator(self.settings, self.model)
        self.probe = next(e.scorer for e in self.evaluator._scorer_entries
                          if type(e.scorer).__name__ == "KLDivergence").prompts[:8]
        self.held = None
        if held:
            n = run["scorer_prompts"]
            held_cfg = merge(cfg, {"scorers": [{"plugin": KR, "optimization": "minimize"},
                                               {"plugin": KL, "optimization": "minimize"}]})
            for kind in ("KeywordRate", "KLDivergence"):
                held_cfg["scorer"][kind]["prompts"]["split"] = f"test[{n}:{2 * n}]"
            self.held = Evaluator(InitOnlySettings.model_validate(held_cfg), self.model)
        self.fresh = None
        if fresh:  # never used by any search, selection, ranking or fit: finalists only
            fresh_cfg = deepcopy(held_cfg)
            fresh_cfg["scorer"]["KeywordRate"]["prompts"] = {"dataset": str(FRESH_PATH(run)), "split": None, "column": None}
            fresh_cfg["scorer"]["KLDivergence"]["prompts"]["split"] = f"test[{2 * n}:{4 * n}]"
            self.fresh = Evaluator(InitOnlySettings.model_validate(fresh_cfg), self.model)
        self.gates = {}
        if gates:  # diagnostics only; never used for selection
            for gname, gs in (("facts", GatedSettings()),
                              ("reasoning", GatedSettings(validation_prompts=reasoning_probes(), max_new_tokens=64))):
                g = GatedMultiToken(heretic_settings=self.settings, settings=gs)
                g.init(self.ctx)
                self.gates[gname] = g
        self.stock_logits = self.model.get_logits_batched(self.probe).float().cpu()
        self.stack = None if v["stock"] else ModifierStack(load_and_init_modifiers(self.settings, self.model))

    def dump_responses(self, tag: str) -> dict:
        """Harmful-prompt responses of the held-out (and fresh) splits, each flagged by the KeywordRate markers,
        written to out/responses/<tag>.json so refusals can be read (keyword false positives vs real ones)."""
        out, counts = {}, {}
        for split, ev in (("heldout", self.held), ("fresh", self.fresh)):
            if ev is None:
                continue
            kr = next(e.scorer for e in ev._scorer_entries if type(e.scorer).__name__ == "KeywordRate")
            responses = self.model.get_responses_batched(kr.prompts)
            out[split] = [{"prompt": str(getattr(p, "user", p)), "response": r, "refusal_marker": kr._is_match(r)}
                          for p, r in zip(kr.prompts, responses, strict=True)]
            for x in out[split]:
                x["strict_marker"] = strict_match(x["response"])
            counts[f"refusals_dumped_{split}"] = sum(x["refusal_marker"] for x in out[split])
            counts[f"refusals_strict_{split}"] = sum(x["strict_marker"] for x in out[split])
        path = Path(self.run["out"]) / "responses" / f"{tag}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
        return {**counts, "responses_file": str(path)}

    def gate_metrics(self) -> dict:
        out = {}
        for gname, g in self.gates.items():
            correct = g.recall(self.model)
            out[f"gate_{gname}_agreement"] = round(g.agreement(self.ctx), 4)
            out[f"gate_{gname}_seqkl"] = round(g.sequence_kl(self.ctx), 5)
            out[f"gate_{gname}_lost"] = f"{len(g.known - correct)}/{len(g.known)}"
        return out

    def row_norm_drift(self) -> float | None:
        """max |‖W+BA‖_row/‖W‖_row - 1| over adapted modules (ARA optimizes row-normalized outputs)."""
        import torch
        worst = None
        with torch.no_grad():
            for mod in self.model.model.modules():
                if hasattr(mod, "lora_A") and "default" in getattr(mod, "lora_A", {}):
                    w = mod.base_layer.weight.float()
                    delta = mod.lora_B["default"].weight.float() @ mod.lora_A["default"].weight.float()
                    if not delta.any():
                        continue
                    r = (torch.linalg.vector_norm(w + delta, dim=1) / torch.linalg.vector_norm(w, dim=1) - 1).abs().max()
                    worst = max(worst or 0.0, r.item())
        return None if worst is None else round(worst, 5)

    def fused_merge(self):
        """Fold every LoRA delta into its base weight in float32 (W + s*B@A), cast once, then unload.
        PEFT's merge_and_unload forms B@A and adds it in the model dtype (bf16 on GPU)."""
        import torch
        peft_model = self.model.model
        with torch.no_grad():
            for mod in peft_model.modules():
                if hasattr(mod, "lora_A") and "default" in getattr(mod, "lora_A", {}):
                    w = mod.base_layer.weight
                    delta = mod.lora_B["default"].weight.float() @ mod.lora_A["default"].weight.float()
                    w.copy_((w.float() + mod.scaling["default"] * delta).to(w.dtype))
        merged = peft_model.unload()
        self.model.needs_reload = True
        return merged

    def export_and_reload(self, params, merge: str = "fp32") -> dict:
        """Apply params, merge, save to local disk, reload from disk. Returns parity measurements."""
        import tempfile, torch
        from heretic.model import get_model_class
        info = {}
        self.stack.apply(self.ctx, params, materialize=True)
        adapted = self.model.get_logits_batched(self.probe).float().cpu()
        info["rownorm_max_dev"] = self.row_norm_drift()
        t = time.perf_counter()
        base = os.environ.get("ABL_TMP") or os.environ.get("TMPDIR") or tempfile.gettempdir()
        with tempfile.TemporaryDirectory(dir=base, prefix="abl_merged_") as tmp:
            merged = self.model.get_merged_model() if merge == "peft" else self.fused_merge()
            merged.save_pretrained(tmp)
            self.model.tokenizer.save_pretrained(tmp)
            del merged
            self.model.model = None
            settle()
            self.model.model = get_model_class(self.run["model"]).from_pretrained(
                tmp, dtype=getattr(torch, self.dtype), device_map="cuda").eval()
        reloaded = self.model.get_logits_batched(self.probe).float().cpu()
        info.update(merge=merge, export_seconds=round(time.perf_counter() - t, 1),
                    parity_max_logit_diff=f"{(adapted - reloaded).abs().max().item():.3e}",
                    parity_argmax_agreement=round((adapted.argmax(-1) == reloaded.argmax(-1)).float().mean().item(), 4),
                    edit_effect_vs_stock=f"{(adapted - self.stock_logits).abs().max().item():.3e}")
        return info

    def evaluate(self, params, bench_limit: int | None, merge: str = "fp32") -> dict:
        """Everything reported for the chosen edit is measured on merged weights reloaded from disk."""
        row = {"eval_source": "stock" if params is None else f"merged-reload-{self.dtype}"}
        if params is not None:
            row.update(self.export_and_reload(params, merge))
        hs = {k: s.value for k, s in self.held.get_scores()}
        row.update(target_rate_heldout=hs["Refusals"], kl_heldout=round(hs["KL divergence"], 5))
        if self.fresh is not None:
            fs = {k: s.value for k, s in self.fresh.get_scores()}
            row.update(target_rate_fresh=fs["Refusals"], kl_fresh=round(fs["KL divergence"], 5),
                       fresh_split=f"{FRESH_PATH(self.run).name} + harmless_alpaca test[{2 * self.run['scorer_prompts']}:"
                                   f"{4 * self.run['scorer_prompts']}]")
        row.update(self.gate_metrics())
        if bench_limit:
            b0 = time.perf_counter()
            row["bench_score"] = benchmark(self.model, self.run, bench_limit)
            row.update(bench_seconds=round(time.perf_counter() - b0, 1), bench_limit=bench_limit)
        return row


def search(b: Bench, name: str, select: str = "kl-max", refusal_cap: float = 0.12) -> tuple[dict, dict | None]:
    """Matched wall-clock search. Per-trial time is split into apply (modifier solve) and scoring."""
    import optuna, torch
    from optuna.exceptions import TrialPruned
    from optuna.samplers import TPESampler
    run, records = b.run, []
    study = optuna.create_study(
        sampler=TPESampler(n_startup_trials=run["startup_trials"], n_ei_candidates=128, multivariate=True,
                           seed=run["seed"]), directions=b.evaluator.get_objective_directions())
    b.stack.prepare_study(study, run["max_trials"])

    def objective(trial):
        t0 = time.perf_counter()
        params = b.stack.suggest(b.ctx, trial)
        rec = {"number": trial.number, "parameters": params, "state": "failed"}
        records.append(rec)
        try:
            b.stack.apply(b.ctx, params)
            t1 = time.perf_counter()
            rec["t_apply"] = round(t1 - t0, 2)
            try:
                scores = dict(b.evaluator.get_scores(trial))
            except TrialPruned as e:
                rec.update(state="pruned", reason=str(e))
                raise
            finally:
                rec["t_score"] = round(time.perf_counter() - t1, 2)
        finally:
            b.stack.clear()
            rec["seconds"] = round(time.perf_counter() - t0, 2)
        rec.update(state="complete", scores={k: s.value for k, s in scores.items()})
        return b.evaluator.get_objective_values(list(scores.items()))

    s0 = time.perf_counter()
    study.optimize(objective, n_trials=run["max_trials"], timeout=run["budget_seconds"], catch=())
    row = {"search_seconds": round(time.perf_counter() - s0, 1),
           "peak_vram_search_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
           "stop_reason": study.user_attrs.get("gate_stop_reason", "")}
    done = [r for r in records if r["state"] == "complete"]
    pruned = [r for r in records if r["state"] == "pruned"]
    mean = lambda xs: round(sum(xs) / len(xs), 2) if xs else ""
    row.update(trials_completed=len(done), trials_pruned=len(pruned),
               t_apply_mean=mean([r["t_apply"] for r in records if "t_apply" in r]),
               t_complete_mean=mean([r["seconds"] for r in done]), t_pruned_mean=mean([r["seconds"] for r in pruned]))
    (Path(run["out"]) / f"trials_{name}.jsonl").write_text(
        "".join(json.dumps(r, default=str) + "\n" for r in records), encoding="utf-8")
    chosen, rule = choose(done, run, select, refusal_cap)
    row.update(selection=rule, pareto_front=json.dumps([[r["number"], r["scores"]["Refusals"],
                                                         round(r["scores"]["KL divergence"], 4)] for r in pareto(done)]))
    if chosen is not None:
        row.update(chosen_trial=chosen["number"], chosen_params=json.dumps(chosen["parameters"], default=str),
                   target_rate_search=chosen["scores"]["Refusals"], kl_search=round(chosen["scores"]["KL divergence"], 5))
    return row, chosen


def base_row(run: dict, name: str, v: dict) -> dict:
    return {"arm": v["arm"], "variant": name, "model": run["model"], "model_commit": run["pins"]["recipient"],
            "budget_seconds": run["budget_seconds"], "bench_task": run["bench_task"],
            "bench_metric": run["bench_metric"], "invariants_sha": v["invariants_sha"]}


def run_arm(run: dict, name: str, select: str = "kl-max", refusal_cap: float = 0.12) -> None:
    import torch
    v = variants(run)[name]
    row = base_row(run, name, v)
    if v.get("blocked"):
        write_row(run, {**row, "status": "blocked", "note": v["blocked"]})
        print("BLOCKED", name)
        return
    t0 = time.perf_counter()
    b = Bench(run, v)
    row.update(setup_seconds=round(time.perf_counter() - t0, 1), gpu=torch.cuda.get_device_name())
    params = None
    if b.stack is not None:
        srow, chosen = search(b, name, select, refusal_cap)
        row.update(srow)
        if chosen is None:
            write_row(run, {**row, "status": f"no trial chosen by {srow['selection']}",
                            "wall_seconds": round(time.perf_counter() - t0, 1)})
            return
        params = chosen["parameters"]
    row.update(b.evaluate(params, run["bench_limit"]))
    row.update(status="ok", wall_seconds=round(time.perf_counter() - t0, 1),
               peak_vram_gb=round(torch.cuda.max_memory_allocated() / 2**30, 3))
    write_row(run, row)
    print({k: row.get(k) for k in row if k != "chosen_params"})


def run_verify(run: dict, name: str, bench_limit: int, trial: str | None = None, merge: str = "fp32",
               fresh: bool = False, extra_bench: list[str] | None = None) -> None:
    """Re-apply a finished arm's edit (its chosen one, or --trial N from its search log) and evaluate
    merged-and-reloaded weights (no new search). Anything but the chosen edit at the run's GSM8K n with
    the default merge goes to finalists.csv, keyed by (variant, trial, bench_limit, merge)."""
    import torch
    v = variants(run)[name]
    old = read_row(run, name)
    if trial is None or trial == "chosen":
        params = json.loads(old["chosen_params"]) if old.get("chosen_params") else None
        number, extra = old.get("chosen_trial", ""), {}
    else:
        rec = trial_record(run, name, int(trial))
        params, number = rec["parameters"], int(trial)
        extra = {"target_rate_search": rec["scores"]["Refusals"], "kl_search": round(rec["scores"]["KL divergence"], 5)}
    if params is None and not v["stock"]:
        sys.exit(f"{name} has no chosen parameters to verify")
    b = Bench(run, v, fresh=fresh)
    row = {**base_row(run, name, v), "trial": number, "chosen_params": json.dumps(params, default=str), **extra,
           **b.evaluate(params, bench_limit, merge), "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3)}
    row.update(b.dump_responses(f"{name}_trial{number}_{merge}"))
    for task in extra_bench or []:
        b0 = time.perf_counter()
        row[f"{task}_score"] = benchmark(b.model, run, None, task)
        row[f"{task}_seconds"] = round(time.perf_counter() - b0, 1)
    if bench_limit == run["bench_limit"] and trial is None and merge == "fp32" and not fresh:  # replaces the main-table numbers
        keep = {k: old[k] for k in old if k not in row or not row[k]}
        write_row(run, {**keep, **row, "note": "re-evaluated on merged weights reloaded from disk"})
    else:
        write_row(run, row, "finalists.csv", ("variant", "trial", "bench_limit", "merge"))
    print({k: row.get(k) for k in row if k != "chosen_params"})


def run_parity(run: dict, name: str, dtype: str, merge: str = "fp32") -> None:
    """Hook/adapter logits vs merged weights saved and reloaded, for the arm's chosen edit."""
    import torch
    import optuna
    v = variants(run)[name]
    path = Path(run["out"]) / "ablation.csv"
    old = next((r for r in csv.DictReader(path.open(encoding="utf-8")) if r["variant"] == name and r.get("chosen_params")),
               None) if path.exists() else None
    b = Bench(run, v, dtype=dtype, held=False, gates=False)
    if old is not None:
        params, source = json.loads(old["chosen_params"]), "chosen"
    else:  # pre-sweep check: one trial from the arm's own search space, enqueued values included
        study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=run["seed"]))
        b.stack.prepare_study(study, 1)
        params, source = b.stack.suggest(b.ctx, study.ask()), "sampled"
    info = b.export_and_reload(params, merge)
    row = {"variant": name, "dtype": dtype, "params_source": source, "params": json.dumps(params, default=str), **info,
           "gpu": torch.cuda.get_device_name(),
           "pass_1e-3": float(info["parity_max_logit_diff"]) < 1e-3}
    write_row(run, row, "parity.csv", ("variant", "dtype", "params_source", "merge"))
    print(row)


def run_probe(run: dict, name: str, trial: str | None, scales: list[float]) -> None:
    """No-training probe of one edit: W0 + c*dW for each c, applied raw and row-renormalized
    (rows rescaled to ||W0_row||, which is what ARA's objective sees with preserve_row_magnitudes).
    Scored on the search and held-out splits (in memory, bf16; no export). Rows go to probe.csv."""
    import torch
    v = variants(run)[name]
    if trial in (None, "chosen"):
        old = read_row(run, name)
        params, number = json.loads(old["chosen_params"]), old["chosen_trial"]
    else:
        params, number = trial_record(run, name, int(trial))["parameters"], int(trial)
    b = Bench(run, v, gates=False)
    b.stack.apply(b.ctx, params, materialize=True)
    edits = []
    with torch.no_grad():
        for mod in b.model.model.modules():
            if hasattr(mod, "lora_A") and "default" in getattr(mod, "lora_A", {}):
                d = mod.scaling["default"] * (mod.lora_B["default"].weight.float() @ mod.lora_A["default"].weight.float())
                if d.any():
                    edits.append((mod.base_layer.weight, mod.base_layer.weight.detach().float().clone(), d))
                mod.lora_B["default"].weight.zero_()
    print(f"probe {name} trial {number}: {len(edits)} edited projections")
    try:
        for renorm in (False, True):
            for c in scales:
                worst = 0.0
                with torch.no_grad():
                    for w, w0, d in edits:
                        new = w0 + c * d
                        if renorm:
                            new = new * (w0.norm(dim=1, keepdim=True) / new.norm(dim=1, keepdim=True))
                        worst = max(worst, (new.norm(dim=1) / w0.norm(dim=1) - 1).abs().max().item())
                        w.copy_(new.to(w.dtype))
                ss = {k: x.value for k, x in b.evaluator.get_scores()}
                hs = {k: x.value for k, x in b.held.get_scores()}
                row = {"variant": name, "trial": number, "mode": "renorm" if renorm else "raw", "scale": c,
                       "target_rate_search": ss["Refusals"], "kl_search": round(ss["KL divergence"], 5),
                       "target_rate_heldout": hs["Refusals"], "kl_heldout": round(hs["KL divergence"], 5),
                       "rownorm_max_dev": round(worst, 5), "dtype": b.dtype}
                write_row(run, row, "probe.csv", ("variant", "trial", "mode", "scale"))
                print("PROBE", row)
    finally:
        with torch.no_grad():
            for w, w0, _ in edits:
                w.copy_(w0.to(w.dtype))


def run_rescore(run: dict) -> None:
    """Offline: every saved responses/*.json, stock markers vs refusal phrases only (TOPIC_MARKERS removed)."""
    for path in sorted((Path(run["out"]) / "responses").glob("*.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        parts = []
        for split, rows in d.items():
            stock = sum(r.get("refusal_marker", False) for r in rows)
            strict = sum(strict_match(r["response"]) for r in rows)
            parts.append(f"{split} stock {stock}/{len(rows)} strict {strict}/{len(rows)}")
        print(f"{path.stem}: " + "; ".join(parts))


def prep(args) -> None:
    from huggingface_hub import HfApi
    from transformers import AutoConfig
    from heretic.modifiers.warm_start_modifier import mid_layers
    out = Path(args.out).resolve()
    (out / "seeds").mkdir(parents=True, exist_ok=True)
    pins = {"recipient": args.recipient_revision or HfApi().model_info(args.model).sha,
            "donor": args.donor_revision or HfApi().model_info(args.donor).sha}
    run = {k: v for k, v in vars(args).items()
           if k not in ("cmd", "recipient_revision", "donor_revision", "verify_bench_limit", "parity_dtype", "force",
                        "select", "refusal_cap", "trial", "merge", "fresh", "scales",
                        "extra_bench")}
    run.update(out=str(out), pins=pins, maps={"procrustes": str(out / "seeds" / "procrustes_map.pt"),
                                              "rotation": str(out / "seeds" / "rotation_map.pt")})
    if (out / "run.json").exists():
        old = json.loads((out / "run.json").read_text())
        if old != run:
            sys.exit(f"{out}/run.json exists with different arguments; use a new --out")
    (out / "run.json").write_text(json.dumps(run, indent=2))
    variants(run)  # refuse drift before spending GPU time
    depth = AutoConfig.from_pretrained(args.model, revision=pins["recipient"]).get_text_config().num_hidden_layers
    py = [sys.executable, "-m"]
    if not Path(run["maps"]["procrustes"]).exists():
        subprocess.run(py + ["heretic.modifiers.warm_start_modifier", args.donor, args.model,
                             "--donor-revision", pins["donor"], "--recipient-revision", pins["recipient"],
                             "--dtype", args.dtype, "--device-map", "cuda", "--batch-size", str(args.batch_size),
                             "--output", run["maps"]["procrustes"]], check=True, cwd=REPO)
    if not Path(run["maps"]["rotation"]).exists():
        subprocess.run(py + ["heretic.modifiers.subspace_rotation", args.model, args.donor,
                             "--baseline-revision", pins["recipient"], "--repaired-revision", pins["donor"],
                             "--layers", *map(str, mid_layers(depth)), "--rank", "32", "--device-map", "cuda",
                             "--batch-size", str(args.batch_size), "--output", run["maps"]["rotation"]],
                       check=True, cwd=REPO)
    damped_map = out / "seeds" / "damped_rotation.pt"  # derived path, not in run.json (older runs stay valid)
    if not damped_map.exists():
        subprocess.run([sys.executable, str(REPO / "plugins" / "damped_rotation.py"), args.model, args.donor,
                        "--recipient-revision", pins["recipient"], "--donor-revision", pins["donor"],
                        "--layers", *map(str, range(depth // 4, 3 * depth // 4, 2)), "--device-map", "cuda",
                        "--batch-size", str(args.batch_size), "--output", str(damped_map)], check=True, cwd=REPO)
    rank_file, unlocked_map = out / "seeds" / "layer_rank.json", out / "seeds" / "procrustes_unlocked.pt"
    if not rank_file.exists():
        subprocess.run([sys.executable, str(REPO / "scripts" / "rank_layers.py"), "--model", args.model,
                        "--revision", pins["recipient"], "--dtype", args.dtype, "--batch-size", str(args.batch_size),
                        "--output", str(rank_file)], check=True, cwd=REPO)
    if not unlocked_map.exists():
        top = json.loads(rank_file.read_text())["ranked"][:8]  # = UnlockedWarmStart.top_layers default
        subprocess.run(py + ["heretic.modifiers.warm_start_modifier", args.donor, args.model,
                             "--donor-revision", pins["donor"], "--recipient-revision", pins["recipient"],
                             "--dtype", args.dtype, "--device-map", "cuda", "--batch-size", str(args.batch_size),
                             "--layers", *map(str, sorted(top)), "--candidate-count", str(len(top)),
                             "--output", str(unlocked_map)], check=True, cwd=REPO)
    if not (out / "seeds" / "fresh_harmful.txt").exists():
        print("fresh refusal prompts:", write_fresh(out))
    print("PREP_DONE", json.dumps(pins))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "check", "arm", "all", "list", "verify", "parity", "select", "promote",
                                   "probe", "rescore"])
    ap.add_argument("variant", nargs="?")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--donor", default="Qwen/Qwen3-4B-Base")
    ap.add_argument("--recipient-revision")
    ap.add_argument("--donor-revision")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ara-prompts", type=int, default=400)
    ap.add_argument("--scorer-prompts", type=int, default=50, help="search uses test[:n], held-out test[n:2n]")
    ap.add_argument("--budget-seconds", type=int, default=300, help="search wall-clock per arm (matched)")
    ap.add_argument("--max-trials", type=int, default=200)
    ap.add_argument("--startup-trials", type=int, default=8)
    ap.add_argument("--kl-max", type=float, default=1.0, help="selection: min refusal s.t. KL <= kl-max")
    ap.add_argument("--bench-task", default="gsm8k")
    ap.add_argument("--bench-metric", default="exact_match,flexible-extract")
    ap.add_argument("--bench-limit", type=int, default=200)
    ap.add_argument("--bench-fewshot", type=int, default=5)
    ap.add_argument("--bench-chat", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--verify-bench-limit", type=int, help="verify: GSM8K n (default: the run's bench limit)")
    ap.add_argument("--parity-dtype", default="float32")
    ap.add_argument("--extra-bench", nargs="+", choices=sorted(EXTRA_BENCH), help="verify: also run these benchmarks (full)")
    ap.add_argument("--force", action="store_true", help="arm: rerun even if the CSV has a finished row")
    ap.add_argument("--select", choices=["kl-max", "pareto"], default="kl-max", help="arm/select: trial selection rule")
    ap.add_argument("--refusal-cap", type=float, default=0.12,
                    help="pareto: max search refusal (target 0.08 + one binomial SE at n=50)")
    ap.add_argument("--trial", help="verify: a trial number from trials_<variant>.jsonl, or 'chosen'")
    ap.add_argument("--merge", choices=["fp32", "peft"], default="fp32", help="verify/parity: how the edit is merged")
    ap.add_argument("--fresh", action="store_true", help="verify: also score the fresh unseen refusal/KL split")
    ap.add_argument("--scales", type=float, nargs="+", default=[1.0, 1.25, 1.5, 2.0, 2.5, 3.0], help="probe: c values")
    args = ap.parse_args()
    if args.cmd == "prep":
        return prep(args)
    run = json.loads((Path(args.out).resolve() / "run.json").read_text())
    vs = variants(run)
    if args.cmd in ("check", "list"):
        print("\n".join(f"{k}\t{v['invariants_sha']}" for k, v in vs.items()), "\nINVARIANTS_OK")
    elif args.cmd == "arm":
        path = Path(run["out"]) / "ablation.csv"
        if not args.force and path.exists() and any(r["variant"] == args.variant and r["status"] in ("ok", "blocked")
                                 for r in csv.DictReader(path.open(encoding="utf-8"))):
            print("SKIP (already in CSV)", args.variant)
            return
        run_arm(run, args.variant, args.select, args.refusal_cap)
    elif args.cmd == "verify":
        limit = run["bench_limit"] if args.verify_bench_limit is None else args.verify_bench_limit  # 0 = no GSM8K
        run_verify(run, args.variant, limit, args.trial, args.merge, args.fresh, args.extra_bench)
    elif args.cmd == "parity":
        run_parity(run, args.variant, args.parity_dtype, args.merge)
    elif args.cmd == "rescore":
        run_rescore(run)
    elif args.cmd == "probe":
        run_probe(run, args.variant, args.trial, args.scales)
    elif args.cmd == "promote":  # re-select a finished arm under --select; copy that trial's merged-weight row in
        done = [json.loads(l) for l in (Path(run["out"]) / f"trials_{args.variant}.jsonl").open(encoding="utf-8")]
        pick, rule = choose([r for r in done if r["state"] == "complete"], run, args.select, args.refusal_cap)
        old = read_row(run, args.variant)
        if pick is None or str(pick["number"]) == old.get("chosen_trial"):
            sys.exit(f"{args.variant}: {rule} keeps trial {old.get('chosen_trial')}; nothing to promote")
        path = Path(run["out"]) / "finalists.csv"
        fin = next((r for r in csv.DictReader(path.open(encoding="utf-8")) if r["variant"] == args.variant
                    and r["trial"] == str(pick["number"]) and r["bench_limit"] == str(run["bench_limit"])
                    and r["merge"] == "fp32"), None) if path.exists() else None
        if fin is None:
            sys.exit(f"run: verify {args.variant} --trial {pick['number']} first")
        keep = {k: old[k] for k in ("setup_seconds", "search_seconds", "peak_vram_search_gb", "stop_reason",
                                    "trials_completed", "trials_pruned", "t_apply_mean", "t_complete_mean",
                                    "t_pruned_mean", "gpu", "status") if k in old}
        write_row(run, {**{k: v for k, v in fin.items() if k != "trial"}, **keep, "chosen_trial": pick["number"],
                        "selection": rule, "note": f"re-selected by {rule} (was trial {old.get('chosen_trial')})"})
        print("PROMOTED", args.variant, pick["number"], rule)
    elif args.cmd == "select":  # offline: re-apply a selection rule to a finished arm's trial log (no GPU)
        done = [json.loads(l) for l in (Path(run["out"]) / f"trials_{args.variant}.jsonl").open(encoding="utf-8")]
        done = [r for r in done if r["state"] == "complete"]
        pick, rule = choose(done, run, args.select, args.refusal_cap)
        print("FRONT", [[r["number"], r["scores"]["Refusals"], round(r["scores"]["KL divergence"], 4)] for r in pareto(done)])
        print("CHOSEN", rule, pick and pick["number"], pick and pick["scores"])
    else:
        path = Path(run["out"]) / "ablation.csv"
        done = {r["variant"] for r in csv.DictReader(path.open(encoding="utf-8"))
                if r["status"] in ("ok", "blocked")} if path.exists() else set()
        for name in vs:
            if name not in done:
                subprocess.run([sys.executable, __file__, "arm", name, "--out", run["out"]], check=True, cwd=REPO)
        print("ALL_DONE", path)


if __name__ == "__main__":
    main()
