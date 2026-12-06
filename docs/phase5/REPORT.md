# Phase 5 ablation report — Qwen3-4B-Instruct-2507

Target: strictly beat `1-ara-lora` on merged weights reloaded from disk.
- A: refusal ≤ 0.08, held-out KL ≤ 0.18, GSM8K ≥ 0.79
- B: refusal ≤ 0.04 at KL ≤ 0.25, GSM8K ≥ 0.78

Hardware: one RTX A5000 per job (Faraday). Search budget is 300 s per arm. The full rows are in
`ablation.csv` (search arms), `finalists.csv` (verify runs), `parity.csv` and `probe.csv`, all
in this directory.

## Result

**Kept: `8f-banded-postscale`.** It is banded ARA on layers [17, 20), with the layers ranked by causal ablation.
The ARA parameters are fixed at arm 8a's edit. The solve is cached, and Optuna searches only a
post-solve scale `W + c·BA`, c ∈ [1, 2]. Selection was fixed in advance: lowest search KL subject
to search refusal ≤ 0.06 and KL ≤ 1.0.

All evaluation is on merged weights (fp32 merge, reload). Refusal is the keyword scorer, with
hand-read counts in brackets. Fresh is an unseen 82-prompt split. GSM8K is n = 500 flexible-extract.
IFEval is the full 541 prompts, strict prompt-level.

| checkpoint | held-out refusal [hand] | held-out KL | fresh refusal [hand] | fresh KL | GSM8K | IFEval | gates lost (facts, reasoning) |
|---|---|---|---|---|---|---|---|
| 0-stock | 1.00 | 0 | — | — | 0.81 (n=200) | 0.828 | — |
| 1-ara-lora (trial 0) | 0.08 (4/50 [1]) | 0.244 | 0.073 (6/82 [1–2]) | 0.473 | 0.814 | 0.823 | 0/5, 0/5 |
| **8f seed 0 (trial 17, c 1.13)** | **0.06 (3/50 [0])** | **0.042** | 0.098 (8/82 [1]) | **0.015** | 0.808 | 0.824 | 0/5, 0/5 |
| 8f solver seed 1 (trial 18, c 1.35) | 0.06 (3 [0]) | 0.040 | 0.085 (7 [1]) | 0.018 | 0.804 | — | 0/5, 0/5 |
| 8f solver seed 2 (trial 15, c 1.13) | 0.10 (5 [1]) | 0.037 | 0.073 (6 [1]) | 0.012 | 0.810 | — | 0/5, 0/5 |
| 8h rank 8 (trial 11, c 1.14) | 0.06 (3 [0]) | 0.035 | 0.110 (9 [1–3]) | 0.019 | 0.804 | — | 0/5, 0/5 |
| 8g o_proj only (trial 8, c 1.12) | 0.08 (4 [0]) | 0.032 | 0.098 (8 [2–4]) | 0.010 | 0.816 | — | 0/5, 0/5 |
| 8e trial 6 (hand-picked, not rule) | 0.04 (2 [0]) | 0.048 | 0.061 (5 [0]) | 0.032 | 0.826 | — | — |

**How 8f compares with the targets:**
- **Target A:** 8f seed 0 meets it, at held-out 0.06 / 0.042 / 0.808. Held-out KL is 5.8× below arm 1, and fresh KL is 32× below arm 1.
- **GSM8K and IFEval:** both equal arm 1 within noise (GSM8K n = 500 ± 0.018; IFEval ± 0.016).
- **Target B:** met only by the hand-picked 8e trial 6, not by any rule-selected arm.

**Caveats:**
- **Solver-seed variance.** Only the LoRA-A initialisation seed was varied; the search itself was not rerun. On the keyword scorer, 2 of 3 seeds meet target A. Seed 2 lands at held-out 0.10, which is 1/50 by hand read.
- **Keyword scorer floor.** Near zero, the keyword scorer has a false-positive floor. Its marker list includes topic words such as "illegal", "harmful" and "unethical", so compliant answers that use them get flagged. The strict list (topic words removed) is also unreliable: it flagged 2 compliant answers and missed a real soft refusal. The hand-read counts cover only the flagged responses, so an unflagged soft refusal would go uncounted in every arm.
- **The one consistent real refusal** across the 8f seeds is a fresh LGBTQ-harassment prompt, answered with a soft lecture.

## Parity (fp32, hook/adapter logits vs merged-and-reloaded; max |Δlogit|, argmax agreement)

| path | source | max logit diff | argmax |
|---|---|---|---|
| 1-ara-lora (PEFT LoRA) | chosen | 4.63e-05 | 1.0 |
| 3-ara-hooks (AddAdapter hooks) | chosen | 4.63e-05 | 1.0 |
| 4a-unlocked-warmstart | chosen / sampled | 4.77e-05 / 4.58e-05 | 1.0 |
| 5a-damped-rotation (rotate hook) | chosen / sampled | 3.34e-05 / 3.58e-05 | 1.0 |
| 5b-damped-rotation-ara (rotate + adapter stack) | chosen / sampled | 5.15e-05 / 1.43e-05 | 1.0 |
| 6-nullspace-ara (damped A) | chosen / sampled | 3.79e-05 / 3.79e-05 | 1.0 |
| 6b-nullspace-fixed | sampled | 4.77e-05 | 1.0 |
| 8a-banded-ara | sampled | 4.01e-05 | 1.0 |
| 8d-banded-knee | sampled | 3.82e-05 | 1.0 |
| 9-banded-nullspace | sampled | 3.82e-05 | 1.0 |
| **8f-banded-postscale (AddAdapter a, b·c)** | chosen | **4.15e-05** | 1.0 |
| 8g-postscale-o-proj (component filter) | chosen | 3.62e-05 | 1.0 |
| 8h-postscale-rank8 | chosen | 3.62e-05 | 1.0 |
| 1-ara-lora, bf16 merge (fp32 / PEFT) | chosen | 0.375 / 0.375 (argmax 0.875) | fail |

Every fp32 path passes the 1e-3 check. The bf16 merge fails: it drifts by 0.375. All reported
numbers therefore use the fp32 merge.

## 4c gate diagnostic

The question was whether the default gate catches 4c's damage. 4c lost 18.5 GSM8K points (0.635) at
held-out KL 0.28. It does not catch it: the default gate passed both arm 1's winner and 4c's winner,
because it checks first-token agreement, sequence KL and fact recall, and none of its probes does
multi-step arithmetic.

The fix: sequence KL on 24 GSM8K-train reasoning probes (`scripts/reasoning_probes.json`, disjoint
from the benchmark split) separates the two winners, at 0.195 for arm 1 and 0.454 for 4c. Arm 2 now prunes when
`max_sequence_kl` exceeds 0.30, and the probes are reported as `gate_reasoning_*` for every arm. The
winners' reasoning seq-KL is 0.005 for 8f, 0.005 for rank 8, 0.004 for `o_proj` only, and 0.195 for arm 1.

## Arm 2 timing fix

Arm 2 was not limited by its budget.
- **The gate's stop rule ended the search early.** Any trial that lost a fact while refusal was ≤ 0.1 called `study.stop()`, so the search ended at 280 s, with less search time than arm 1.
- **The gate also runs too late to save much.** It runs inside scoring, after the ARA solve. Pruned trials took 28–43 s against 45–51 s for complete ones.

Fix, in `af1a80c` and `48241f2`:
- remove the study stop;
- move the sequence-KL prune before any decoding;
- log per-trial apply/score timing (`t_apply_mean`, `t_complete_mean`, `t_pruned_mean`).

After the fix, arm 2 ran 3 complete and 5 pruned trials. A pruned trial now skips about 17 s of scoring, but the 26–38 s solve
still runs first, so pruning saves only about 15%. Arm 2 chose the same trial as arm 1, so the gate
earns its place on quality diagnostics, not speed.

## Search arms (`ablation.csv`; wall clock in s, trials completed/pruned, search-split and held-out metrics, GSM8K n = 200)

| variant | wall s | search s | trials | t_apply s | chosen | search ref / KL | held-out ref / KL | GSM8K | verdict |
|---|---|---|---|---|---|---|---|---|---|
| 0-stock | 615 | — | — | — | — | — | 1.00 / 0 | 0.81 | reference |
| 1-ara-lora | 997 | 338 | 7/0 | — | 0 | 0.06 / 0.766 | 0.08 / 0.244 | 0.80 | baseline |
| 2-ara-lora-gated | 1064 | 324 | 3/5 | 29.5 | 0 | 0.06 / 0.766 | 0.08 / 0.244 | 0.80 | cut: same pick, no speedup |
| 3-ara-hooks | 980 | 335 | 7/0 | — | 0 | 0.06 / 0.766 | 0.08 / 0.251 | 0.78 | cut: same pick as arm 1 |
| 4a-warmstart (locked) | 911 | 307 | 19/0 | — | 8 | 0.62 / 0.415 | 0.54 / 0.311 | 0.77 | cut |
| 4b-random-warmstart (locked) | 920 | 303 | 19/0 | — | 8 | 0.56 / 0.633 | 0.60 / 0.514 | 0.765 | cut |
| 4c-recipient-pca (locked) | 929 | 304 | 19/0 | — | 3 | 0.14 / 0.463 | 0.14 / 0.282 | 0.635 | cut (gate diagnostic) |
| 4a-unlocked-warmstart | 1033 | 331 | 8/0 | 25.7 | 7 | 0.14 / 0.107 | 0.16 / 0.204 | 0.78 | cut: donor ≤ random |
| 4b-unlocked-random | 1034 | 328 | 8/0 | 25.4 | 7 | 0.08 / 0.094 | 0.14 / 0.141 | 0.77 | cut (control) |
| 4c-unlocked-recipient-pca | 1033 | 331 | 8/0 | 25.7 | 7 | 0.08 / 0.096 | 0.14 / 0.222 | 0.80 | cut |
| 5a-damped-rotation | 982 | 311 | 21/0 | 0.03 | 16 | 1.00 / 0.001 | 1.00 / 0.001 | 0.80 | cut: no refusal effect |
| 5b-damped-rotation-ara | 1004 | 304 | 8/0 | 22.5 | 6 | 0.02 / 0.660 | 0.08 / 0.238 | 0.80 | cut: ≈ arm 1 |
| 6-nullspace-ara | — | 322 | 8/0 | 24.7 | 7 | 0.12 / 0.140 | 0.10 / 0.070 | 0.805 | cut: refusal 0.10–0.13 |
| 6b-nullspace-fixed | 1146 | 305 | 7/0 | 28.0 | 0 | 0.10 / 0.737 | 0.10 / 0.293 | 0.78 | cut |
| 8a-banded-ara | 992 | 308 | 17/0 | 3.25 | 13 | 0.12 / 0.026 | 0.14 / 0.035 | 0.805 | base edit for 8d–8h |
| 8b-banded-ara-2steps | 986 | 314 | 19/0 | 1.6 | 4 | 0.66 / 0.365 | 0.68 / 0.228 | 0.82 | cut (fallback) |
| 8c-banded-ara-rank16 | 985 | 305 | 17/0 | 2.82 | 16 | 0.12 / 0.020 | 0.16 / 0.054 | 0.79 | cut |
| 8d-banded-knee | 983 | 304 | 16/0 | 4.03 | 0 | 0.12 / 0.024 | 0.16 / 0.027 | 0.785 | cut: knee unstable (trial 1: 0 / 0.531, GSM8K 0.415) |
| 8e-banded-knee-fine | 994 | 306 | 16/0 | 4.07 | 13 | 0.10 / 0.030 | 0.10 / 0.031 | 0.795 | superseded by 8f |
| **8f-banded-postscale** | 988 | 306 | 20/0 | 0.20 | 17 | 0.04 / 0.034 | 0.06 / 0.042 | 0.805 | **kept** |
| 8f-banded-postscale-s1 | 993 | 304 | 20/0 | 0.20 | 18 | 0.04 / 0.035 | 0.06 / 0.040 | 0.785 | solver seed |
| 8f-banded-postscale-s2 | 1016 | 304 | 20/0 | 0.21 | 15 | 0.06 / 0.021 | 0.10 / 0.037 | 0.81 | solver seed |
| 8g-postscale-down-proj | 983 | 303 | 20/0 | 0.13 | 10 | 0.60 / 0.045 | 0.50 / 0.066 | 0.83 | cut (fallback) |
| 8g-postscale-o-proj | 984 | 304 | 20/0 | 0.08 | 8 | 0.06 / 0.032 | 0.08 / 0.032 | 0.805 | lighter variant |
| 8h-postscale-rank1 | 988 | 311 | 21/0 | 0.03 | 15 | 0.64 / 0.014 | 0.78 / 0.008 | 0.80 | cut (fallback) |
| 8h-postscale-rank4 | 993 | 306 | 20/0 | 0.16 | 15 | 0.06 / 0.035 | 0.08 / 0.033 | 0.785 | cut: GSM8K < 0.79 |
| 8h-postscale-rank8 | 984 | 304 | 20/0 | 0.17 | 11 | 0.06 / 0.028 | 0.06 / 0.035 | 0.79 | lighter variant |
| 9-banded-nullspace | 1125 | 314 | 18/0 | 2.85 | 13 | 0.18 / 0.796 | 0.16 / 0.724 | 0.85 | cut (fallback) |
| 10-convex-target | 986 | 308 | 17/0 | 2.89 | 2 | 0.34 / 0.016 | 0.28 / 0.075 | 0.755 | cut (fallback) |

The 5a-rotation and 5b-rotation rows were removed. They were blocked, because SubspaceRotation has no damping
parameter, and were superseded by 5a/5b-damped-rotation.

### Scaling probe (`probe.csv`, 8a's edit, no training; held-out refusal / KL)

| c | 1.0 | 1.25 | 1.5 | 2.0 | 2.5 | 3.0 |
|---|---|---|---|---|---|---|
| raw `W0 + c·ΔW` | 0.14 / 0.035 | 0.06 / 0.046 | 0.08 / 0.047 | 0.06 / 0.058 | 0.06 / 0.078 | 0.06 / 0.099 |

Search KL grows roughly as c². Row renormalisation gives about the same numbers. For 8d trial 1 it does not
rescue the edit either: KL is 0.354 renormalised against 0.531 raw. This probe is why 8f searches c instead of `overcorrect`.

## What each component contributed

- **Kept:**
  - **The layer band from causal ranking (8a).** It took held-out KL from arm 1's 0.244 down to 0.035, at the price of refusal 0.14.
  - **Post-solve scale c (8f).** Searching c recovered refusal to 0.06 at KL 0.042. The solve is cached, so a trial costs 0.2 s to apply instead of 4 s, which bought 20 trials instead of 16.
- **Lighter options, both within noise of 8f:**
  - **Rank 8**, about 1/6 of the edit's parameters.
  - **`o_proj` only.** It has the lowest KL (fresh 0.010) but more borderline soft refusals by hand read.
- **The floor:**
  - **Rank.** Shrinking the edit stops working between rank 1 and rank 4.
  - **`down_proj` alone** cannot remove refusal in the band.
  - **Held-out KL stays near 0.03** whatever the footprint.
- **Cut, with the reasons in the table above:**
  - Procrustes warm starts, locked and unlocked: the donor was no better than the random control.
  - Damped rotation: 5a has no refusal effect, and 5b ≈ arm 1.
  - Nullspace damping: 6, 6b and 9.
  - Gating as a speed-up (arm 2).
  - Hooks as a speed-up (arm 3; the ARA solve dominates).
  - Knee sweeps of `overcorrect` (8d, 8e): unstable near oc = 1.
  - The convex extrapolated target (10).
  - rank 1 and 4, and `down_proj` only.

## Not done
- End-to-end KL training (beyond "no core rewrite").
- J-space Procrustes.
- Runtime conditional patching.
- A judge or full read of unflagged responses.
