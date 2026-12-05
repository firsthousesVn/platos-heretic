# SPDX-License-Identifier: AGPL-3.0-or-later
"""Rank layers by causal refusal-logit separation (replaces the fixed 22-38% depth band).

Contrast set (disjoint from ARA's train[:400] prompts, the scorers' test splits and the GSM8K
evaluation): mlabonne/harmful_behaviors train[400:416] vs mlabonne/harmless_alpaca
train[1000:1016], 32 prompts in all.

Separation s = mean_harmful - mean_harmless of the final (post-norm) residual at the first
response position, projected on the stock model's harmful-minus-harmless direction there. For each layer l, r_l is the unit diff-in-means of
the layer-l block output (last prompt position, harmful - harmless); the layer's causal score is
measured with r_l projected out of every block's output at every position (directional ablation,
Arditi et al. 2024; layers in the last 20% of depth are not candidates): primary key the refusal
rate on the harmful prompts' generated responses (Heretic's KeywordRate markers), tie-break the
drop in readout separation.

  python scripts/rank_layers.py --model Qwen/Qwen3-4B-Instruct-2507 --revision ... --output seeds/layer_rank.json
"""

import argparse, json
from pathlib import Path

import torch
from types import SimpleNamespace

from heretic.config import InitOnlySettings, SingleDatasetSpecification
from heretic.model import Model
from heretic.scorers.keyword_rate import REFUSAL_MARKERS, KeywordRate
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

res = torch.cat([model.get_residuals_batched(harmful), model.get_residuals_batched(harmless)]).float()
n = len(harmful)
# Refusal readout: the final (post-norm) residual projected on the stock harmful-minus-harmless direction there.
# First-token sets do not work as a readout: instruct models open refusals and compliance alike with "I".
final = res[:n, -1].mean(0) - res[n:, -1].mean(0)
readout = final / final.norm()


def separation() -> float:
    h = torch.cat([model.get_residuals_batched(p)[:, -1].float() for p in (harmful, harmless)]) @ readout
    return (h[:n].mean() - h[n:].mean()).item()


base = separation()
if base <= 0:
    raise SystemExit(f"Stock refusal separation {base:.3f} <= 0; contrast set does not separate")
n = len(harmful)
blocks = model.get_layers()
depth = len(blocks)
device = next(model.model.parameters()).device
scorer = SimpleNamespace(settings=SimpleNamespace(keyword_markers=REFUSAL_MARKERS))


def refusal_rate() -> float:
    responses = model.get_responses_batched(harmful)
    return sum(KeywordRate._is_match(scorer, r) for r in responses) / len(responses)


def ablate_everywhere(r: torch.Tensor):
    def hook(module, inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        h = h - (h.float() @ r).unsqueeze(-1).to(h.dtype) * r.to(h.dtype)
        return (h, *output[1:]) if isinstance(output, tuple) else h
    return [blk.register_forward_hook(hook) for blk in blocks]


base_refusal = refusal_rate()
print(f"stock: refusal {base_refusal:.3f}, readout separation {base:.3f}")
rows = []
for layer in range(int(0.8 * depth)):  # Arditi et al.: directions from the last 20% of layers are excluded
    d = res[:n, layer + 1].mean(0) - res[n:, layer + 1].mean(0)  # index 0 is the embeddings
    r = (d / d.norm()).to(device)
    handles = ablate_everywhere(r)
    try:
        rate, s = refusal_rate(), separation()
    finally:
        for h in handles:
            h.remove()
    rows.append({"layer": layer, "refusal_ablated": rate, "separation_ablated": s, "effect": base - s,
                 "diff_norm": d.norm().item()})
    print(f"layer {layer:2d}: refusal {rate:.3f}  separation {s:+.3f} (effect {base - s:+.3f})")

# Lowest refusal under global ablation of the layer's direction first; readout effect breaks ties.
ranked = sorted(rows, key=lambda r: (r["refusal_ablated"], -r["effect"]))
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps({"model": args.model, "revision": args.revision, "base_separation": base,
                                   "base_refusal": base_refusal,
                                   "method": "diff-in-means direction ablated at every layer; refusal by KeywordRate markers on "
                                             "generated responses; ties by final-residual readout separation",
                                   "ranked": [r["layer"] for r in ranked], "layers": rows}, indent=1))
print("RANKED", [r["layer"] for r in ranked][:10], "base refusal", base_refusal, "separation", round(base, 3))
