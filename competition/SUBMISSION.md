# Submission

## Track

- Track: ft-hf
- Model: Qwen/Qwen3.5-2B
- Best-use tracks: modal, openrouter
- Team lead: @LeonardoVilela
- Branch of the public fork that holds the final code: release/ft-hf

## What changed and why

Two stages reuse the first scored GSM8K dataset. The third uses fresh rollouts from the second checkpoint. All three use the Halo offline trainer with DAPO loss. The final stage refreshes supervision from an updated policy. The prior checkpoint is also the KL reference at each restart.

## Result

Fresh clean three-seed reproduction on H100 (seeds 17, 37 and 71; vLLM 0.32.0 image d52223b8; anonymous base download; 1,319 frozen GSM8K test items). Base 0.760930 (3,011/3,957) versus RL2 0.827900 (3,276/3,957), a gain of 6.70 percentage points or 88.3 items. Per seed: 17, 996 to 1,090; 37, 1,010 to 1,099; 71, 1,005 to 1,087. Historical seed-0 outputs score 1,033 versus 1,093 under the corrected verifier and 1,011 versus 1,093 under the original; both are preserved in the audit. Training seed 42, batch 8 with accumulation 16, prompt cap 512 and completion cap 1040. All three stages reuse the first scored GSM8K dataset; the third uses fresh self-rollouts. Independent reward recount passed both ledgers. Historical worker times total 1,202.4 seconds across 50, 50 and 14 steps. Saved model reload completed 45 prompts.

## How to reproduce

On one H100, put only arm_correct.jsonl and arm_rl2.jsonl in ../assets for training. Run from the repository root. Scoring separately requires gsm8k_test.jsonl.

```bash
python freire/reproduce.py train ../assets --output ../fresh
```

Use `python freire/reproduce.py audit ../assets` to reconstruct the ledger bytes and regrade archived answers without training. The rebuild action writes scored groups from recorded rollouts. For live scoring use the manifest command with MODEL set to the base or exported model and a fresh OUT for each seed.

The scoring command is

```sh
python freire/reproduce.py eval ../assets --model "${MODEL:-Qwen/Qwen3.5-2B}" --seed "${SEED:-0}" --output "${OUT:-../score}"
```

## Platforms used

Modal ran three full-parameter offline GRPO stages on H100, 114 optimizer steps and 1202.4 seconds of combined worker time. Also hosted rollouts, evaluation and checkpoint reload. OpenRouter hosted only broader project-level heterogeneous teacher screening and collective oracle coverage. It produced 4,480 screening records across 11 then 7 API models on a 560-task panel, including 557/560 collective oracle coverage versus 538/560 for the single best model, an oracle upper bound rather than realized routing, with $11.37 metered across two campaign counters. No OpenRouter-generated data trained or evaluated the Qwen RL2 checkpoint; all Qwen training rollouts and evaluations were self-hosted. Both submitted checkpoints, Qwen RL2 and Inkling B, were trained on self-hosted Modal GPUs.

## What it builds on

Halo base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`.

- https://huggingface.co/Qwen/Qwen3.5-2B
- https://github.com/whitecircle/halo
- https://huggingface.co/datasets/openai/gsm8k

## Limits

OpenRouter screening is broader project-level research evidence, not evidence for this checkpoint. Three evaluation seeds from one training run. Candidate selection consulted the public GSM8K test panel: this is selection optimism, not data leakage, because the 2,048 training prompts and 1,319 test prompts do not overlap. Instruction following fell from 61.2% to 59.1% on IFEval. The corrected verifier changes 66 of 980 and 54 of 591 training group vectors; its effect on retraining is unknown. No causal attribution to peer teaching. Historical workers were timed separately. No end-to-end clean training runtime was measured; the three clean evaluation repeats are the primary result. The corrected reward history is a rescore only.

## Acknowledgment

- Rules read and accepted by: @LeonardoVilela, 2026-12-07
