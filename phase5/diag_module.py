"""Diagnostic: module-level hook vs materialized PEFT for the rotation edit."""
import torch
from common import RUNS, read_json
from search import build_settings
from heretic.model import Model
from heretic.modifier import ModifierStack, load_and_init_modifiers
from heretic.plugin import Context

torch.set_grad_enabled(False)
base = RUNS / "pilot"
p2 = read_json(base / "phase2" / "result.json")
L = p2["layer"]
settings = build_settings("E", 0, 1, 1, L, {"map_path": p2["map_path"], "map_sha256": p2["map_sha256"]})
model = Model(settings)
stack = ModifierStack(load_and_init_modifiers(settings, model))
ctx = Context(settings=settings, model=model)
params = read_json(base / "search/E/seed0/selection.json")["chosen"]["parameters"]
mods = {k: v[0] for k, v in model.get_layer_modules(L).items()}
xs = {k: torch.randn(3, m.in_features, device="cuda", dtype=torch.bfloat16) for k, m in mods.items()}
stock = {k: mods[k](xs[k]).float() for k in mods}
stack.apply(ctx, params)
hook = {k: mods[k](xs[k]).float() for k in mods}
fac = {k: stack.runtime.factors(m) for k, m in mods.items()}
for k, m in mods.items():
    a, b = fac[k]
    W = m.weight.float()
    exact = xs[k].float() @ (W + b @ a).T
    print(k, "hook-exact", (hook[k] - exact).abs().max().item(), "edit", (hook[k] - stock[k]).abs().max().item(), "a", tuple(a.shape), "b", tuple(b.shape))
stack.apply(ctx, params, materialize=True)
n = 0
for name, mod in model.model.named_modules():
    if hasattr(mod, "lora_A") and hasattr(mod, "base_layer"):
        n += 1
        print("lora module", name, "r", mod.r, "scaling", mod.scaling, "active", mod.active_adapters, "disabled", getattr(mod, "disable_adapters", None))
        for k, m in mods.items():
            if mod.base_layer is m:
                out = mod(xs[k]).float()
                a = mod.lora_A["default"].weight; b = mod.lora_B["default"].weight
                print("  ", k, "peft-hook", (out - hook[k]).abs().max().item(), "A-fac", (a[: fac[k][0].shape[0]] - fac[k][0]).abs().max().item(),
                      "B-fac", (b[:, : fac[k][1].shape[1]] - fac[k][1]).abs().max().item(), "A.rest", a[fac[k][0].shape[0]:].abs().max().item() if a.shape[0] > fac[k][0].shape[0] else None)
print("lora modules", n)
