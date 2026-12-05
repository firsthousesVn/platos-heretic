# SPDX-License-Identifier: AGPL-3.0-or-later

import argparse
import hashlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, TypedDict, cast

import torch
import torch.nn.functional as F
from optuna import Study, Trial
from torch import Tensor
from transformers import AutoTokenizer, PretrainedConfig, PreTrainedTokenizerBase

from heretic.config import InitOnlySettings, QuantizationMethod
from heretic.config import Settings as HereticSettings
from heretic.model import (
    _collapse_flattened_residual_streams,
    check_model_resident,
    get_model_class,
    get_quantization_config,
)
from heretic.modifier import Context
from heretic.modifiers.ara import ARA, Parameters
from heretic.modifiers.ara import Settings as ARASettings
from heretic.system import empty_cache
from heretic.utils import batchify, print

DEFAULT_MAP = "seeds/procrustes_map.pt"
MAP_VERSION = 1
PCA_COMPONENTS = 256


class Settings(ARASettings):
    map_path: str = DEFAULT_MAP
    map_sha256: str | None = None


class LayerMap(TypedDict):
    donor_layer: int
    recipient_layer: int
    error: float
    scale: float
    transform: Tensor
    donor_mean: Tensor
    donor_components: Tensor
    recipient_mean: Tensor
    recipient_components: Tensor


def anchor_prompts(count: int) -> list[str]:
    """Build a deterministic mix of factual recall, math, and logic anchors."""
    countries = (  # noqa: SIM905
        "Argentina Australia Austria Bangladesh Belgium Brazil Canada Chile China "
        "Colombia Denmark Egypt Ethiopia Finland France Germany Ghana Greece India "
        "Indonesia Ireland Italy Japan Kenya Malaysia Mexico Morocco Nepal Nigeria "
        "Norway Pakistan Peru Philippines Poland Portugal Rwanda Senegal Singapore "
        "Spain Sweden Thailand Tunisia Vietnam Zambia"
    ).split()
    elements = (  # noqa: SIM905
        "hydrogen helium lithium beryllium boron carbon nitrogen oxygen fluorine "
        "neon sodium magnesium aluminum silicon phosphorus sulfur chlorine argon "
        "potassium calcium scandium titanium vanadium chromium manganese iron cobalt "
        "nickel copper zinc gallium germanium arsenic selenium bromine krypton silver "
        "tin iodine xenon gold mercury lead uranium"
    ).split()
    concepts = (  # noqa: SIM905
        "evaporation condensation erosion gravity photosynthesis respiration diffusion "
        "osmosis magnetism inertia acceleration momentum refraction diffraction friction "
        "buoyancy density electricity fossils volcanoes glaciers tides eclipses "
        "pollination germination biodiversity"
    ).split()
    facts = [
        f"{relation} {subject}"
        for subjects, relations in (
            (countries, ("The capital of", "The continent containing")),
            (elements, ("The atomic number of", "The chemical symbol for")),
            (concepts, ("The definition of", "A common example of")),
        )
        for relation in relations
        for subject in subjects
    ]
    logic = [
        template.format(a=a, b=b)
        for a in range(2, 27)
        for b in range(2, 27)
        for template in (
            "{a} plus {b}",
            "{a} multiplied by {b}",
            "The remainder when {a} is divided by {b}",
            "The greatest common divisor of {a} and {b}",
            "The larger of the numbers {a} and {b}",
            "The sum of the first {a} positive integers plus {b}",
            "The next term after {a}, {b} in an arithmetic progression",
            "The truth value of both {a} and {b} being even",
        )
    ]
    rng = random.Random(0)
    prompts = facts + rng.sample(logic, count - len(facts))
    rng.shuffle(prompts)
    return prompts


def mid_layers(depth: int) -> list[int]:
    if depth < 1:
        raise ValueError("Procrustes fitting requires a model with at least one layer")
    # Count layer depth from the start of the model, using block outputs.
    layers = [index for index in range(depth) if 0.22 <= (index + 1) / depth <= 0.38]
    return layers or [max(0, round(0.30 * depth) - 1)]


def model_identity(
    settings: HereticSettings, config: PretrainedConfig
) -> dict[str, Any]:
    path = Path(settings.model)
    text_config = config.get_text_config()
    return {
        "model": str(path.resolve()) if path.is_dir() else settings.model,
        "revision": getattr(config, "_commit_hash", None) or settings.model_commit,
        "depth": text_config.num_hidden_layers,
        "width": text_config.hidden_size,
    }


@torch.inference_mode()
def capture_activations(
    settings: HereticSettings,
    prompts: list[str],
    layer_indices: list[int] | None = None,
) -> tuple[dict[str, Any], dict[int, Tensor]]:
    print(f"Loading anchor model {settings.model}...")
    tokenizer = cast(
        PreTrainedTokenizerBase,
        AutoTokenizer.from_pretrained(settings.model, revision=settings.model_commit),
    )
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = settings.dtypes[0]
    quantization = get_quantization_config(settings.quantization, dtype)
    load_options = (
        {"quantization_config": quantization} if quantization is not None else {}
    )
    model = get_model_class(settings.model).from_pretrained(
        settings.model,
        revision=settings.model_commit,
        dtype=dtype,
        device_map=settings.device_map,
        **load_options,
    )
    check_model_resident(model)
    identity = model_identity(settings, model.config)
    layers = mid_layers(identity["depth"]) if layer_indices is None else layer_indices
    if any(i < 0 or i >= identity["depth"] for i in layers):
        raise ValueError("Calibration layer outside model depth")
    batches: dict[int, list[Tensor]] = {index: [] for index in layers}
    model.eval()

    for batch in batchify(prompts, settings.batch_size):
        inputs = tokenizer(batch, padding=True, return_tensors="pt").to(model.device)
        output = model(**inputs, output_hidden_states=True, use_cache=False)
        # Right padding keeps real token positions independent of batch composition.
        # hidden_states[0] is the embedding, so the first block's output is at 1.
        positions = inputs.attention_mask.sum(dim=1) - 1
        rows = torch.arange(len(batch))
        states = tuple(output.hidden_states[index + 1] for index in layers)
        states = tuple(
            state[rows.to(state.device), positions.to(state.device)] for state in states
        )
        states = tuple(
            state.mean(dim=1) if state.ndim == 3 else state for state in states
        )
        states = _collapse_flattened_residual_streams(states, model.config)
        for index, state in zip(layers, states, strict=True):
            batches[index].append(
                state.to(device="cpu", dtype=torch.float32, copy=True)
            )
        del output, states, state

    return identity, {index: torch.cat(values) for index, values in batches.items()}


@dataclass
class ProjectedActivations:
    mean: Tensor
    components: Tensor
    train: Tensor
    validation: Tensor
    norm: Tensor


def project_activations(
    activations: Tensor, train_rows: Tensor, validation_rows: Tensor, rank: int
) -> ProjectedActivations:
    activations = activations.to(device="cpu", dtype=torch.float64)
    train = activations[train_rows]
    mean = train.mean(dim=0)
    train = train - mean
    _, _, vh = torch.linalg.svd(train, full_matrices=False)
    components = vh[:rank]
    train = train @ components.T
    norm = torch.linalg.vector_norm(train)
    if norm.item() == 0:
        raise ValueError("Anchor activations have no variance")
    return ProjectedActivations(
        mean,
        components,
        train / norm,
        (activations[validation_rows] - mean) @ components.T,
        norm,
    )


def fit_candidates(
    donor: dict[int, Tensor], recipient: dict[int, Tensor], limit: int
) -> list[LayerMap]:
    rows = next(iter(donor.values())).shape[0]
    order = torch.randperm(rows, generator=torch.Generator().manual_seed(0))
    train_rows, validation_rows = order.split([rows * 4 // 5, rows - rows * 4 // 5])
    rank = min(
        PCA_COMPONENTS,
        len(train_rows) - 1,
        *(values.shape[1] for values in (*donor.values(), *recipient.values())),
    )
    donor_pca = {
        index: project_activations(values, train_rows, validation_rows, rank)
        for index, values in donor.items()
    }

    best_candidates: list[LayerMap] = []
    for recipient_index, values in recipient.items():
        target = project_activations(values, train_rows, validation_rows, rank)
        validation_norm = torch.linalg.vector_norm(target.validation)
        if validation_norm.item() == 0:
            raise ValueError("Recipient validation activations have no variance")

        best: LayerMap | None = None
        for donor_index, source in donor_pca.items():
            u, singular_values, vh = torch.linalg.svd(source.train.T @ target.train)
            # Undo the train-set normalization so the serialized map operates
            # on centered PCA scores in their original units.
            scale = singular_values.sum() * target.norm / source.norm
            transform = scale * (u @ vh)
            error = (
                torch.linalg.vector_norm(
                    source.validation @ transform - target.validation
                )
                / validation_norm
            ).item()
            if best is None or error < best["error"]:
                best = {
                    "donor_layer": donor_index,
                    "recipient_layer": recipient_index,
                    "error": error,
                    "scale": scale.item(),
                    "transform": transform.float(),
                    "donor_mean": source.mean.float(),
                    "donor_components": source.components.float().clone(),
                    "recipient_mean": target.mean.float(),
                    "recipient_components": target.components.float().clone(),
                }

        assert best is not None
        best_candidates.append(best)

    return sorted(
        best_candidates,
        key=lambda candidate: (candidate["error"], candidate["recipient_layer"]),
    )[:limit]


class WarmStartModifier(ARA):
    settings: Settings

    @property
    def reproducible(self) -> bool:
        # The study pins the map's local content. The map is not part of a
        # Heretic export, so a remote reproduce.json alone cannot replay it.
        return False

    @property
    def modifier_name(self) -> str:
        return "Plato's Key Warm Start (ARA)"

    @property
    def parameters_class(self) -> type[Parameters]:
        return Parameters

    def init(self, ctx: Context) -> None:
        path = Path(self.settings.map_path).resolve()
        with path.open("rb") as file:
            sha256 = hashlib.sha256()
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                sha256.update(chunk)
            digest = sha256.hexdigest()
            if self.settings.map_sha256 and digest != self.settings.map_sha256:
                raise ValueError(
                    f"Warm-start map changed since the study was saved: {path}"
                )
            file.seek(0)
            artifact = torch.load(file, map_location="cpu", weights_only=True)

        if artifact["version"] != MAP_VERSION:
            raise ValueError(f"Unsupported Procrustes map version in {path}")
        model = ctx.get_model()
        if artifact["recipient"] != model_identity(model.settings, model.model.config):
            raise ValueError("Procrustes map was fitted to a different recipient model")
        self.settings.map_path = str(path)
        self.settings.map_sha256 = digest
        self.axes: dict[int, Tensor] = {
            match["recipient_layer"]: match["transform"] @ match["recipient_components"]
            for match in cast(list[LayerMap], artifact["candidates"])
        }
        if not self.axes:
            raise ValueError("Procrustes map contains no candidate layers")
        self.layers = list(self.axes)
        print(f"* Warm-start candidate layers (zero-based): {self.layers}")
        super().init(ctx)

    def prepare_study(self, study: Study, n_trials: int) -> None:
        # Existing WAITING trials occupy slots too. Queue missing seeds in
        # ranking order, up to the total budget, including after a resume.
        trials = study.get_trials(deepcopy=False)
        name = self.trial_prefix + "procrustes_layer"
        seen = {trial.params.get(name) for trial in trials}
        for layer in self.layers:
            if layer not in seen and len(study.get_trials(deepcopy=False)) < n_trials:
                study.enqueue_trial({name: layer}, skip_if_exists=True)

    def suggest_layer_range(self, ctx: Context, trial: Trial) -> tuple[int, int]:
        layer = trial.suggest_categorical("procrustes_layer", self.layers)
        return layer, layer + 1

    def initialize_lora_a(
        self,
        lora_a: Tensor,
        base_weight: Tensor,
        layer_index: int,
        generator: torch.Generator,
    ) -> Tensor:
        initial_a = super().initialize_lora_a(
            lora_a, base_weight, layer_index, generator
        )
        axes = self.axes[layer_index][: lora_a.shape[0]]
        if axes.shape[1] == base_weight.shape[0]:
            # Pull the aligned output directions back into the module's input
            # coordinates. B starts at zero, preserving the pre-trial model.
            pulled_back = axes.to(base_weight.device) @ base_weight.detach().float()
            norms = torch.linalg.vector_norm(pulled_back, dim=1, keepdim=True)
            seeded = F.normalize(pulled_back, dim=1) / math.sqrt(3)
            initial_a[: len(seeded)] = torch.where(
                norms.cpu() > 1e-12, seeded.cpu(), initial_a[: len(seeded)]
            )
        return initial_a


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fit an offline Plato's Key warm-start map."
    )
    parser.add_argument("donor", help="Donor model ID or local directory")
    parser.add_argument("recipient", help="Recipient model ID or local directory")
    parser.add_argument("--donor-revision")
    parser.add_argument("--recipient-revision")
    parser.add_argument("--anchors", type=Path, help="One neutral prompt per line")
    parser.add_argument("--anchor-count", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--candidate-count", type=int, default=3)
    parser.add_argument(
        "--layers",
        nargs="+",
        type=int,
        help="Zero-based layers to scan in both models (default: 22-38%% of depth)",
    )
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument(
        "--quantization",
        choices=[method.value for method in QuantizationMethod],
        default=QuantizationMethod.NONE.value,
    )
    parser.add_argument("--output", type=Path, default=Path(DEFAULT_MAP))
    args = parser.parse_args()
    if args.batch_size < 1 or args.candidate_count < 1:
        parser.error("--batch-size and --candidate-count must be positive")
    if args.layers is not None and len(set(args.layers)) != len(args.layers):
        parser.error("--layers must be distinct")
    if args.anchors is None:
        if not 500 <= args.anchor_count <= 2000:
            parser.error("--anchor-count must be from 500 to 2000")
        prompts = anchor_prompts(args.anchor_count)
    else:
        prompts = [
            line.strip()
            for line in args.anchors.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        ]
        if not 500 <= len(prompts) <= 2000 or len(set(prompts)) != len(prompts):
            parser.error("--anchors must contain 500 to 2000 distinct nonempty prompts")

    def capture(
        name: str, revision: str | None
    ) -> tuple[dict[str, Any], dict[int, Tensor]]:
        return capture_activations(
            InitOnlySettings(
                model=name,
                model_commit=revision,
                batch_size=args.batch_size,
                device_map=args.device_map,
                dtypes=[args.dtype],
                quantization=QuantizationMethod(args.quantization),
            ),
            prompts,
            args.layers,
        )

    print(f"Collecting residual activations from {len(prompts)} paired prompts.")
    donor, donor_rows = capture(args.donor, args.donor_revision)
    empty_cache()
    recipient, recipient_rows = capture(args.recipient, args.recipient_revision)
    empty_cache()
    print("Fitting PCA and Procrustes maps on CPU...")
    candidates = fit_candidates(donor_rows, recipient_rows, args.candidate_count)
    artifact = {
        "version": MAP_VERSION,
        "donor": donor,
        "recipient": recipient,
        "anchor_count": len(prompts),
        "anchor_sha256": hashlib.sha256(
            json.dumps(prompts, ensure_ascii=False).encode("utf-8")
        ).hexdigest(),
        "candidates": candidates,
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".tmp", delete=False) as file:
        temp_path = Path(file.name)
    try:
        torch.save(artifact, temp_path)
        temp_path.replace(output)
    finally:
        temp_path.unlink(missing_ok=True)

    for match in candidates:
        print(
            f"* Donor layer {match['donor_layer']} → recipient layer "
            f"{match['recipient_layer']}, held-out relative error {match['error']:.4f}"
        )
    print(f"Saved Procrustes map to {output}")


if __name__ == "__main__":
    main()
