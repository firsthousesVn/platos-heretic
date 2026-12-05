# SPDX-License-Identifier: AGPL-3.0-or-later
"""One-trial parity gate: hook runtime vs merged weights saved to disk and reloaded.

Runs one sampled trial as forward hooks, records logits and scores, merges the same edit into
the weights, saves to a temp dir, reloads from disk, and asserts the logits agree. Also asserts
that no forward hooks or CUDA memory survive the trial. Exit code 1 if any check fails.

  python scripts/verify_parity.py --model Qwen/Qwen3-8B --dtype float32
  python scripts/verify_parity.py --model Qwen/Qwen3-8B --dtype bfloat16 --tmpdir /tmp
  python scripts/verify_parity.py --model Qwen/Qwen3-8B --quantization bnb_4bit   # drift report
"""

import argparse, gc, json, sys, tempfile, tomllib
from pathlib import Path

import optuna, torch

from heretic.config import InitOnlySettings
from heretic.evaluator import Evaluator
from heretic.model import Model, get_model_class, get_quantization_config
from heretic.modifier import ModifierStack, load_and_init_modifiers
from heretic.plugin import Context
from heretic.system import empty_cache

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-8B")
ap.add_argument("--revision", default=None)
ap.add_argument("--dtype", default="float32")
ap.add_argument("--quantization", default="none", choices=["none", "bnb_4bit"])
ap.add_argument("--prompts", type=int, default=32, help="scorer prompts per scorer")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--tol", type=float, default=1e-3)
ap.add_argument("--tmpdir", default=None)
ap.add_argument("--trials", type=int, default=1, help="hooked trials before the merge (leak check each)")
ap.add_argument("--mem-slack", type=int, default=0, help="bytes of CUDA growth tolerated per trial")
ap.add_argument("--out", default=None, help="write the JSON report here")
args = ap.parse_args()

cfg = tomllib.loads((Path(__file__).resolve().parents[1] / "config.default.toml").read_text(encoding="utf-8"))
cfg.update(model=args.model, model_commit=args.revision, dtypes=[args.dtype], quantization=args.quantization,
           device_map="cuda", batch_size=8, seed=args.seed, offload_outputs_to_cpu=True)
for name in ("KeywordRate", "KLDivergence"):
    cfg["scorer"][name]["prompts"]["split"] = f"test[:{args.prompts}]"
settings = InitOnlySettings.model_validate(cfg)
torch.manual_seed(args.seed)

model = Model(settings)
evaluator = Evaluator(settings, model)
stack = ModifierStack(load_and_init_modifiers(settings, model))
ctx = Context(settings=settings, model=model)
probe = next(e.scorer for e in evaluator._scorer_entries if type(e.scorer).__name__ == "KLDivergence").prompts[:8]


def n_hooks():
    return sum(len(m._forward_hooks) for m in model.model.modules())


def scores():
    return {name: s.value for name, s in evaluator.get_scores()}


def settle():
    gc.collect(); torch.cuda.synchronize()
    torch._C._cuda_clearCublasWorkspaces()  # per-thread cuBLAS workspaces (autograd thread) are not leaks
    empty_cache()
    return torch.cuda.memory_allocated()


report, ok = {"args": vars(args)}, True
stock = model.get_logits_batched(probe).float().cpu()
mem0, hooks0 = settle(), n_hooks()

# 1) Trial(s) through the hook runtime; the last one is merged and checked for parity.
study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=args.seed))
report["leaked_cuda_bytes"], edits = [], {}
for k in range(args.trials):
    edits = {}
    params = stack.suggest(ctx, study.ask())
    try:
        stack.apply(ctx, params)
        report["hooked_modules"] = len(stack.runtime.edits)
        hooked = model.get_logits_batched(probe).float().cpu()
        report["hooked_scores"] = scores()
        # Park the edits on the CPU so the leak check below sees no deliberately kept tensors.
        edits = {m: [(type(e), {k: v.cpu() for k, v in vars(e).items()}) for e in es]
                 for m, es in stack.runtime.edits.items()}
    finally:
        stack.clear()
    report["leaked_hooks"] = n_hooks() - hooks0
    report["leaked_cuda_bytes"].append(settle() - mem0)
    ok &= report["leaked_hooks"] == 0 and report["leaked_cuda_bytes"][-1] <= args.mem_slack

# 2) Merge the same edit into the weights, save, free, reload from disk.
for module, es in edits.items():
    for kind, tensors in es:
        stack.runtime.add(module, kind(**{k: v.to(module.weight.device) for k, v in tensors.items()}))
del edits
sel = [m.adapter_layers for m in stack.stages.values()]  # same rule as ModifierStack.apply
layers = None if None in sel else sorted({i for s in sel if s for i in s})
stack.runtime.materialize(model, max(m.adapter_rank for m in stack.stages.values()), layers)
with tempfile.TemporaryDirectory(dir=args.tmpdir) as tmp:
    merged = model.get_merged_model()
    merged.save_pretrained(tmp)
    model.tokenizer.save_pretrained(tmp)
    del merged
    model.model = None
    mem1 = settle()
    model.model = get_model_class(args.model).from_pretrained(
        tmp, dtype=getattr(torch, args.dtype), device_map="cuda",
        quantization_config=get_quantization_config(settings.quantization, args.dtype)).eval()
    reloaded = model.get_logits_batched(probe).float().cpu()
    report["reloaded_scores"] = scores()
    model.model = None
report["leaked_cuda_bytes_after_reload"] = settle() - mem1
ok &= report["leaked_cuda_bytes_after_reload"] == 0

# 3) Parity.
diff = (hooked - reloaded).abs().max().item()
effect = (hooked - stock).abs().max().item()
report.update(max_abs_logit_diff=diff, edit_effect_vs_stock=effect,
              argmax_agreement=(hooked.argmax(-1) == reloaded.argmax(-1)).float().mean().item(),
              parity_pass=diff < args.tol, edit_nonvacuous=effect > 10 * args.tol)
ok &= report["parity_pass"] and report["edit_nonvacuous"]
report["pass"] = bool(ok)
print(json.dumps(report, indent=2, default=str))
if args.out:
    Path(args.out).write_text(json.dumps(report, indent=2, default=str))
sys.exit(0 if ok else 1)
