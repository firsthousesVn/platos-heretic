#!/usr/bin/env python
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Headless five-arm ablation: one model, one Heretic target (refusal), one CSV.

  python scripts/run_ablation.py prep  --out runs/ablation [--model ... --donor ... --budget-seconds 300]
  python scripts/run_ablation.py check --out runs/ablation      # invariant check only, no GPU
  python scripts/run_ablation.py arm 4b-random-warmstart --out runs/ablation
  python scripts/run_ablation.py all   --out runs/ablation      # every variant, one subprocess each, resumable

`prep` freezes every run argument and the model commits in <out>/run.json and fits the two donor maps;
`arm` and `all` read only run.json, so arguments cannot drift between arms. Shared settings (model, commit,
dtype, quantization, batch size, seed, prompt counts, ARA hyperparameters) are owned here: a config file
that sets one is refused, and after merging, every variant's shared view must hash identically.
Every arm gets the same search wall-clock budget; trials stop at the first trial boundary past it.
"""

import argparse, csv, dataclasses, hashlib, json, subprocess, sys, time, tomllib
from copy import deepcopy
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CONFIG_GLOB = "config.ablation*.toml"
KR, KL = "heretic.scorers.keyword_rate.KeywordRate", "heretic.scorers.kl_divergence.KLDivergence"
ARA_FAMILY = {"ARA", "LoRAARA", "WarmStartModifier", "RandomWarmStart", "RecipientPCAWarmStart"}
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
    if len(files) != 5:
        sys.exit(f"expected five {CONFIG_GLOB} files, found {[f.name for f in files]}")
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

    out = {"0-stock": {"arm": 0, "cfg": shared(default), "stock": True, "requires_damping": False}}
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
            out[var["name"]] = {"arm": meta["arm"], "cfg": subst(cfg, {"{procrustes_map}": run["maps"]["procrustes"],
                                                                       "{rotation_map}": run["maps"]["rotation"]}), "stock": False, "names": names,
                                "requires_damping": meta.get("requires_damping", False), "file": f.name}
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


def damped() -> bool:
    from heretic.modifiers.subspace_rotation import Parameters
    return {f.name for f in dataclasses.fields(Parameters)} != {"layer"}


def write_row(run: dict, row: dict) -> None:
    path = Path(run["out"]) / "ablation.csv"
    rows = [r for r in csv.DictReader(path.open(encoding="utf-8"))] if path.exists() else []
    rows = [r for r in rows if r["variant"] != row["variant"]] + [{c: row.get(c, "") for c in COLUMNS}]
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, COLUMNS)
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["variant"]))


def benchmark(model, run: dict) -> float:
    import lm_eval
    from lm_eval.models.huggingface import HFLM
    hflm = HFLM(pretrained=model.model, tokenizer=model.tokenizer, batch_size=run["batch_size"])
    chat = run["bench_chat"]
    res = lm_eval.simple_evaluate(model=hflm, tasks=[run["bench_task"]], limit=run["bench_limit"],
                                  num_fewshot=run["bench_fewshot"], apply_chat_template=chat,
                                  fewshot_as_multiturn=chat and run["bench_fewshot"] > 0,
                                  random_seed=run["seed"], numpy_random_seed=run["seed"],
                                  torch_random_seed=run["seed"], fewshot_random_seed=run["seed"])
    return float(res["results"][run["bench_task"]][run["bench_metric"]])


def run_arm(run: dict, name: str) -> None:
    v = variants(run)[name]
    row = {"arm": v["arm"], "variant": name, "model": run["model"], "model_commit": run["pins"]["recipient"],
           "budget_seconds": run["budget_seconds"], "bench_task": run["bench_task"], "bench_metric": run["bench_metric"],
           "bench_limit": run["bench_limit"], "invariants_sha": v["invariants_sha"]}
    if v["requires_damping"] and not damped():
        write_row(run, {**row, "status": "blocked", "note": "SubspaceRotation has no damping parameter in this checkout"})
        print("BLOCKED", name)
        return

    import optuna, torch, transformers
    from optuna.samplers import TPESampler
    from heretic.config import InitOnlySettings
    from heretic.evaluator import Evaluator
    from heretic.model import Model
    from heretic.modifier import ModifierStack, load_and_init_modifiers
    from heretic.plugin import Context

    transformers.set_seed(run["seed"])
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    settings = InitOnlySettings.model_validate(v["cfg"])
    held_cfg = merge(v["cfg"], {"scorers": [{"plugin": KR, "optimization": "minimize"},
                                            {"plugin": KL, "optimization": "minimize"}]})
    n = run["scorer_prompts"]
    for kind in ("KeywordRate", "KLDivergence"):
        held_cfg["scorer"][kind]["prompts"]["split"] = f"test[{n}:{2 * n}]"
    model = Model(settings)
    evaluator = Evaluator(settings, model)                                  # search prompts
    held = Evaluator(InitOnlySettings.model_validate(held_cfg), model)      # disjoint held-out prompts
    stack = None if v["stock"] else ModifierStack(load_and_init_modifiers(settings, model))
    ctx = Context(settings=settings, model=model)
    row["setup_seconds"] = round(time.perf_counter() - t0, 1)
    row["gpu"] = torch.cuda.get_device_name()
    records, chosen = [], None
    try:
        if stack is not None:
            study = optuna.create_study(
                sampler=TPESampler(n_startup_trials=run["startup_trials"], n_ei_candidates=128, multivariate=True,
                                   seed=run["seed"]), directions=evaluator.get_objective_directions())
            stack.prepare_study(study, run["max_trials"])

            def objective(trial):
                start = time.perf_counter()
                params = stack.suggest(ctx, trial)
                rec = {"number": trial.number, "parameters": params, "state": "pruned"}
                records.append(rec)
                try:
                    stack.apply(ctx, params)
                    scores = dict(evaluator.get_scores(trial))
                finally:
                    stack.clear()
                    rec["seconds"] = round(time.perf_counter() - start, 1)
                rec.update(state="complete", scores={k: s.value for k, s in scores.items()})
                return evaluator.get_objective_values(list(scores.items()))

            s0 = time.perf_counter()
            study.optimize(objective, n_trials=run["max_trials"], timeout=run["budget_seconds"], catch=())
            row["search_seconds"] = round(time.perf_counter() - s0, 1)
            row["peak_vram_search_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
            done = [r for r in records if r["state"] == "complete"]
            row.update(trials_completed=len(done), trials_pruned=len(records) - len(done))
            ok = [r for r in done if r["scores"]["KL divergence"] <= run["kl_max"]]
            chosen = min(ok, key=lambda r: (r["scores"]["Refusals"], r["scores"]["KL divergence"], r["number"]),
                         default=None)
            (Path(run["out"]) / f"trials_{name}.jsonl").write_text(
                "".join(json.dumps(r, default=str) + "\n" for r in records), encoding="utf-8")
            if chosen is None:
                write_row(run, {**row, "status": f"no trial with KL <= {run['kl_max']}",
                                "wall_seconds": round(time.perf_counter() - t0, 1)})
                return
            row.update(chosen_trial=chosen["number"], chosen_params=json.dumps(chosen["parameters"], default=str),
                       target_rate_search=chosen["scores"]["Refusals"], kl_search=chosen["scores"]["KL divergence"])
            stack.apply(ctx, chosen["parameters"])  # the selected edit stays applied for held-out scoring
        hs = {k: s.value for k, s in held.get_scores()}
        row.update(target_rate_heldout=hs["Refusals"], kl_heldout=hs["KL divergence"])
        b0 = time.perf_counter()
        row["bench_score"] = benchmark(model, run)
        row["bench_seconds"] = round(time.perf_counter() - b0, 1)
    finally:
        if stack is not None:
            stack.clear()
    row.update(status="ok", wall_seconds=round(time.perf_counter() - t0, 1),
               peak_vram_gb=round(torch.cuda.max_memory_allocated() / 2**30, 3))
    write_row(run, row)
    print({k: row.get(k) for k in COLUMNS if k != "chosen_params"})


def prep(args) -> None:
    from huggingface_hub import HfApi
    from transformers import AutoConfig
    from heretic.modifiers.warm_start_modifier import mid_layers
    out = Path(args.out).resolve()
    (out / "seeds").mkdir(parents=True, exist_ok=True)
    pins = {"recipient": args.recipient_revision or HfApi().model_info(args.model).sha,
            "donor": args.donor_revision or HfApi().model_info(args.donor).sha}
    run = {k: v for k, v in vars(args).items() if k not in ("cmd", "recipient_revision", "donor_revision")}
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
    print("PREP_DONE", json.dumps(pins))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "check", "arm", "all", "list"])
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
    args = ap.parse_args()
    if args.cmd == "prep":
        return prep(args)
    run = json.loads((Path(args.out).resolve() / "run.json").read_text())
    vs = variants(run)
    if args.cmd in ("check", "list"):
        print("\n".join(f"{k}\t{v['invariants_sha']}" for k, v in vs.items()), "\nINVARIANTS_OK")
    elif args.cmd == "arm":
        path = Path(run["out"]) / "ablation.csv"
        if path.exists() and any(r["variant"] == args.variant and r["status"] in ("ok", "blocked")
                                 for r in csv.DictReader(path.open(encoding="utf-8"))):
            print("SKIP (already in CSV)", args.variant)
            return
        run_arm(run, args.variant)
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
