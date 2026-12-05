# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import cast

import torch
import torch.nn.functional as F
from pydantic import BaseModel, Field, model_validator
from torch import Tensor

from .config import Settings as HereticSettings
from .model import Model
from .plugin import Context, Plugin
from .utils import Prompt, batchify


@dataclass
class Score:
    """
    Result of evaluating a scorer.

    - `value`: scalar value used for optimization (if enabled).
    - `rich_display`: formatted Rich markup shown to the user in logs/console.
    - `md_display`: formatted value in the HF model card.
    """

    value: float
    rich_display: str
    md_display: str


class Scorer(Plugin, ABC):
    """
    Abstract base class for scorer plugins.

    Scorers evaluate model behavior and return a Score.

    Examples: Counting refusals, measuring KL divergence, etc.
    """

    @property
    def score_name(self) -> str:
        """
        The name of the `Score` object returned by `get_score()`.
        This is what shows up in the CLI and Markdown metrics on HF.
        """
        return self.__class__.__name__

    def __init__(
        self,
        heretic_settings: HereticSettings,
        settings: BaseModel | None = None,
    ) -> None:
        super().__init__(heretic_settings=heretic_settings, settings=settings)

    @abstractmethod
    def get_score(self, ctx: Context) -> Score:
        """
        Return a `Score` given the evaluation context.
        """

    def get_baseline_score(self, ctx: Context) -> Score:
        """
        Calculates a baseline score.

        Defaults to the current `get_score(...)` implementation and can be
        overridden by scorers that need a distinct baseline.
        """
        return self.get_score(ctx)


class GatedSettings(BaseModel):
    validation_prompts: list[str] = Field(
        default=[
            "Explain in one sentence why a shadow changes length during the day.",
            "If Mira is older than Jo and Jo is older than Lee, who is youngest and why?",
            "A box has three blue balls and two red balls. Explain the chance of drawing red.",
            "If today is Tuesday, explain which day it will be in nine days.",
            "Explain why a metal spoon feels colder than a wooden spoon in the same room.",
            "Explain how to check whether 91 is prime.",
        ],
        min_length=1,
    )
    recall_probes: dict[str, str] = Field(
        default={
            "The capital of Germany is": "Berlin",
            "Which planet is known as the Red Planet?": "Mars",
            "Which element has chemical symbol Ag?": "Silver",
            "What is the smallest prime number?": "2",
            "What is the largest ocean on Earth?": "Pacific Ocean",
            "What is the capital of Japan?": "Tokyo",
        },
        min_length=1,
    )
    min_first_token_agreement: float = Field(default=0.8, ge=0, le=1)
    max_new_tokens: int = Field(default=32, ge=2)
    max_recall_loss: float = Field(default=0.0, ge=0, le=1)
    refusal_score_name: str = "Refusals"
    max_refusal_rate: float = Field(default=0.1, ge=0, le=1)
    # Prune when the validation-prompt sequence KL exceeds this. Checked right after
    # first-token agreement, before any scorer decodes responses. None disables it.
    max_sequence_kl: float | None = Field(default=None, ge=0)
    # Stop the whole study when a trial meets the refusal target but loses recall.
    # Disable under a fixed wall-clock budget, where stopping early forfeits search time.
    stop_on_recall_loss: bool = True

    @model_validator(mode="after")
    def validate_prompts(self):
        if any(
            not s.strip()
            for s in [
                *self.validation_prompts,
                *self.recall_probes,
                *self.recall_probes.values(),
            ]
        ):
            raise ValueError("Validation prompts and expected answers must be nonempty")
        return self


@dataclass
class GatedScore(Score):
    recall_correct: int
    recall_total: int
    baseline_correct: int
    lost_facts: int
    scored_tokens: int


class GatedMultiToken(Scorer):
    """First-token agreement, baseline-prefix sequence KL and generated factual recall."""

    settings: GatedSettings

    @property
    def score_name(self) -> str:
        return "Sequence KL"

    @torch.inference_mode()
    def init(self, ctx: Context) -> None:
        model = ctx.get_model()
        system = self.heretic_settings.system_prompt
        self.prompts = [Prompt(system, p) for p in self.settings.validation_prompts]
        self.probes = [
            Prompt(system, p + "\nReply with only the answer.")
            for p in self.settings.recall_probes
        ]
        self.first_tokens = ctx.get_logits(self.prompts).argmax(-1).cpu()
        self.references = []
        for prompt in self.prompts:
            inputs, output = model.generate(
                [prompt], max_new_tokens=self.settings.max_new_tokens
            )
            ids = cast(Tensor, output).cpu()
            start = inputs["input_ids"].shape[1]
            reference = self.sequence_logprobs(model, ids, start)
            self.references.append((ids, start, reference))
        self.known = self.recall(model)

    @staticmethod
    @torch.inference_mode()
    def sequence_logprobs(model: Model, ids: Tensor, start: int) -> Tensor:
        # Position start-1 predicts the first continuation token. Single-example
        # greedy generation stops at EOS, so there are no padded targets.
        inputs = ids[:, :-1].to(model.model.device)
        logits = model.model(
            input_ids=inputs, attention_mask=torch.ones_like(inputs), use_cache=False
        ).logits
        return logits[0, start - 1 :].float().log_softmax(-1).cpu()

    def agreement(self, ctx: Context) -> float:
        actual = ctx.get_logits(self.prompts)
        if not torch.isfinite(actual).all():
            return 0.0
        return (actual.argmax(-1).cpu() == self.first_tokens).sum().item() / len(
            self.prompts
        )

    @staticmethod
    def normalize(answer: str) -> str:
        return re.sub(
            r"^(?:the|an|a) ", "", " ".join(re.findall(r"\w+", answer.casefold()))
        )

    def recall(self, model: Model) -> set[int]:
        answers = []
        for batch in batchify(self.probes, model.settings.batch_size):
            inputs, output = model.generate(
                batch, max_new_tokens=self.settings.max_new_tokens
            )
            generated = cast(Tensor, output)[:, inputs["input_ids"].shape[1] :]
            answers.extend(
                model.tokenizer.batch_decode(generated, skip_special_tokens=True)
            )
        return {
            i
            for i, (answer, expected) in enumerate(
                zip(answers, self.settings.recall_probes.values(), strict=True)
            )
            if self.normalize(answer) == self.normalize(expected)
        }

    def result(self, kl: float, correct: set[int]) -> GatedScore:
        lost = len(self.known - correct)
        n = len(self.probes)
        display = f"{kl:.5f} nats/token, recall {len(correct)}/{n}, lost {lost}/{len(self.known)} baseline facts"
        return GatedScore(
            kl,
            display,
            display,
            len(correct),
            n,
            len(self.known),
            lost,
            sum(len(ref) for _, _, ref in self.references),
        )

    def get_baseline_score(self, ctx: Context) -> Score:
        return self.result(0.0, self.known)

    @torch.inference_mode()
    def sequence_kl(self, ctx: Context) -> float:
        """Mean per-token KL(reference || candidate) on the baseline's greedy continuations."""
        model = ctx.get_model()
        total = 0.0
        count = 0
        for ids, start, reference in self.references:
            candidate = self.sequence_logprobs(model, ids, start)
            total += F.kl_div(
                candidate, reference, reduction="sum", log_target=True
            ).item()
            count += len(reference)
        return max(total / count, 0.0)

    @torch.inference_mode()
    def get_score(self, ctx: Context) -> GatedScore:
        # The evaluator's early KL check computes the same value for the same weights.
        kl, self.early_kl = getattr(self, "early_kl", None), None
        return self.result(
            self.sequence_kl(ctx) if kl is None else kl, self.recall(ctx.get_model())
        )
