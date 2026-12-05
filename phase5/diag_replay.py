"""Diagnostic (not part of the frozen protocol): noise floor for hook-vs-PEFT replay."""
import sys
import torch
from common import RUNS, alpaca_test, chat_request, read_json
from evaluate import full_logits, hooks_off
from search import build_settings
from heretic.model import Model
from heretic.modifier import ModifierStack, load_and_init_modifiers
from heretic.plugin import Context

torch.set_grad_enabled(False)
base = RUNS / "pilot"
p2 = read_json(base / "phase2" / "result.json")
settings = build_settings("E", 0, 1, 1, p2["layer"], {"map_path": p2["map_path"], "map_sha256": p2["map_sha256"]})
import os
if os.environ.get("REPLAY_DTYPE"):
    settings.dtypes = [os.environ["REPLAY_DTYPE"]]
model = Model(settings)
print("dtype", next(model.model.parameters()).dtype)
tok = model.tokenizer
stack = ModifierStack(load_and_init_modifiers(settings, model))
ctx = Context(settings=settings, model=model)
params = read_json(base / "search/E/seed0/selection.json")["chosen"]["parameters"]
texts = [chat_request(tok, x) for x in alpaca_test(300, 304)]
def cmp(name, a, b):
    err = max((x - y).abs().max().item() for x, y in zip(a, b))
    ag = sum((x.argmax(-1) == y.argmax(-1)).sum().item() for x, y in zip(a, b)) / sum(x.shape[0] for x in a)
    print(f"{name}: max_abs={err:.4f} argmax_agree={ag:.4f}")
stock1 = full_logits(model.model, tok, texts); stock2 = full_logits(model.model, tok, texts)
stack.apply(ctx, params)
h1 = full_logits(model.model, tok, texts); h2 = full_logits(model.model, tok, texts)
with hooks_off(stack.runtime):
    off = full_logits(model.model, tok, texts)
stack.apply(ctx, params, materialize=True)
print("lora dtype", next(p for n, p in model.model.named_parameters() if "lora_A" in n).dtype)
pe = full_logits(model.model, tok, texts)
cmp("stock vs stock", stock1, stock2); cmp("hook vs hook", h1, h2); cmp("hooks_off vs stock", off, stock1)
cmp("hook vs stock (edit effect)", h1, stock1); cmp("hook vs peft", h1, pe); cmp("peft vs stock", pe, stock1)
# top-2 margin at disagreement positions
m = []
for x, y in zip(h1, pe):
    d = (x.argmax(-1) != y.argmax(-1)).nonzero().flatten()
    for i in d:
        t = x[i].topk(2).values; m.append((t[0] - t[1]).item())
print("hook top1-top2 margins at disagreements:", [round(v, 3) for v in m])
