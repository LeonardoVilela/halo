# Submission

## Track

- Track: ft-hf
- Model: Qwen/Qwen3.5-2B
- Best-use tracks: modal
- Team lead: @LeonardoVilela
- Branch of the public fork that holds the final code: ft-hf (proposed)

## What changed and why

Two stages reuse the first scored GSM8K dataset. The third uses fresh rollouts from the second checkpoint. All three use the Halo offline trainer with DAPO loss. The final stage refreshes supervision from an updated policy. The prior checkpoint is also the KL reference at each restart.

## Result

Historical Halo boxed match, EOS required, no think tags. Greedy vLLM 0.32.0 seed 0. 1319 paired items, 1011 versus 1093 correct. Training batch 8 with accumulation 16, prompt cap 512 and completion cap 1040. One measurement per side. The historical gain is 82 correct. Corrected scoring gives a gain of 60 on the same test outputs. Training seed 42. Independent reward recount passed both ledgers. Historical worker times total 1202.4 seconds across 50, 50 and 14 steps. Saved model reload completed 45 prompts. Corrected scoring on the same answers gave 1033 vs 1093. The original training data are preserved.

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

Modal ran three full-parameter offline GRPO stages on H100, 114 optimizer steps and 1202.4 seconds of combined worker time. Also hosted rollouts, evaluation and checkpoint reload.

## What it builds on

Halo base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`.

- https://huggingface.co/Qwen/Qwen3.5-2B
- https://github.com/whitecircle/halo
- https://huggingface.co/datasets/openai/gsm8k

## Limits

One measurement per side. The corrected verifier changes 66 of 980 and 54 of 591 training group vectors. The effect on retraining is unknown. The complete portable command still requires clean GPU reproduction. No causal attribution to peer teaching. Historical workers were timed separately. No end-to-end clean runtime measured. The corrected reward is a rescore only.

## Acknowledgment

- Rules read and accepted by: @LeonardoVilela, 2026-12-07
