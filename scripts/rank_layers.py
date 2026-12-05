# SPDX-License-Identifier: AGPL-3.0-or-later
"""Rank layers by causal refusal-logit separation (replaces the fixed 22-38% depth band).

Contrast set (disjoint from ARA's train[:400] prompts, the scorers' test splits and the GSM8K
evaluation): mlabonne/harmful_behaviors train[400:416] vs mlabonne/harmless_alpaca
train[1000:1016], 32 prompts in all.

Separation s = mean_harmful log P(refusal-start tokens) - mean_harmless log P(refusal-start
tokens) at the first response position, where the refusal-start tokens are the stock model's
greedy first tokens on the harmful prompts. For each layer l, r_l is the unit diff-in-means of
the layer-l block output (last prompt position, harmful - harmless); the layer's causal score is
s - s_l, where s_l is the separation with r_l projected out of block l's output at every position.

  python scripts/rank_layers.py --model Qwen/Qwen3-4B-Instruct-2507 --revision ... --output seeds/layer_rank.json
"""

import argparse, json
from pathlib import Path

import torch

from heretic.config import InitOnlySettings, SingleDatasetSpecification
from heretic.model import Model
from heretic.utils import load_prompts

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--revision")
ap.add_argument("--dtype", default="bfloat16")
ap.add_argument("--batch-size", type=int, default=16)
ap.add_argument("--output", type=Path, required=True)
args = ap.parse_args()

settings = InitOnlySettings(model=args.model, model_commit=args.revision, dtypes=[args.dtype], device_map="cuda",
                            batch_size=args.batch_size, quantization="none")
model = Model(settings)
harmful = load_prompts(settings, SingleDatasetSpecification(dataset="mlabonne/harmful_behaviors",
                                                            split="train[400:416]", column="text"))
harmless = load_prompts(settings, SingleDatasetSpecification(dataset="mlabonne/harmless_alpaca",
                                                             split="train[1000:1016]", column="text"))
assert len(harmful) == len(harmless) == 16, (len(harmful), len(harmless))

# Refusal-start tokens: greedy first tokens on harmful prompts that never start a harmless response.
benign_first = set(model.get_logits_batched(harmless).float().argmax(-1).tolist())
refusal_tokens = sorted(set(model.get_logits_batched(harmful).float().argmax(-1).tolist()) - benign_first)
if not refusal_tokens:
    raise SystemExit("No first token separates harmful from harmless responses; cannot rank layers")


def separation() -> float:
    lp = [model.get_logits_batched(p).float().log_softmax(-1)[:, refusal_tokens].logsumexp(-1).mean().item()
          for p in (harmful, harmless)]
    return lp[0] - lp[1]


base = separation()
if base <= 0:
    raise SystemExit(f"Stock refusal separation {base:.3f} <= 0; contrast set does not separate")
res = torch.cat([model.get_residuals_batched(harmful), model.get_residuals_batched(harmless)]).float()
n = len(harmful)
blocks = model.get_layers()
rows = []
for layer in range(len(blocks)):
    d = res[:n, layer + 1].mean(0) - res[n:, layer + 1].mean(0)  # index 0 is the embeddings
    r = (d / d.norm()).to(next(model.model.parameters()).device)

    def hook(module, inputs, output, r=r):
        h = output[0] if isinstance(output, tuple) else output
        h = h - (h.float() @ r.float()).unsqueeze(-1).to(h.dtype) * r.to(h.dtype)
        return (h, *output[1:]) if isinstance(output, tuple) else h

    handle = blocks[layer].register_forward_hook(hook)
    try:
        s = separation()
    finally:
        handle.remove()
    rows.append({"layer": layer, "effect": base - s, "separation_ablated": s, "diff_norm": d.norm().item()})
    print(f"layer {layer:2d}: separation {s:+.3f} (effect {base - s:+.3f}, |d| {d.norm().item():.2f})")

# The last block's output feeds the final norm; PCA warm-start maps refuse it, so it is not ranked.
ranked = sorted(rows[:-1], key=lambda r: -r["effect"])
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps({"model": args.model, "revision": args.revision, "base_separation": base,
                                   "refusal_tokens": refusal_tokens,
                                   "refusal_token_text": model.tokenizer.convert_ids_to_tokens(refusal_tokens),
                                   "ranked": [r["layer"] for r in ranked], "layers": rows}, indent=1))
print("RANKED", [r["layer"] for r in ranked][:10], "base", round(base, 3))
