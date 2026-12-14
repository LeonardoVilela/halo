# Submission

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Best-use tracks: modal
- Team lead: @LeonardoVilela
- Branch of the public fork that holds the final code: release/ft-inkling

## What changed and why

Inkling Chat B used verified self-selection with canonical arithmetic labels with Halo LoRA. The registered primary endpoint covers math and composition on 16 distinct tasks sampled at three seeds. Better parseability accounts for the difference. B trained for 10 steps on 20 examples with 435 visible supervised tokens. The owner rebuilt the adapter on H200 and matched the SHA-256.

## Result

Development primary 45/48 to 46/48. 16 prompts x seeds 17, 37 and 71. Temperature 0.7, top-p 0.95, max 384 generated tokens. Training seed 37, H200. On all development responses 117/120 to 118/120. Reserved primary 47/48 to 48/48, all domains 116/120 to 115/120. Owner reproduced the adapter bitwise and validated both scoring sides.

## How to reproduce

From the checkout root, stage the frozen inputs in ../assets. The owner's H200 rebuild took 2.878 minutes. The local packaging check uses `python freire/reproduce.py audit ../assets`.

```bash
python freire/reproduce.py train ../assets --output ../fresh
```

For scoring set INKLING_ADAPTER to original or release. One invocation covers all three seeds.

```bash
python freire/reproduce.py eval ../assets --adapter "${INKLING_ADAPTER:?select original or release}" --output "$(mktemp -d)/answers.jsonl"
```

## Platforms used

Modal H200 hosted selection, LoRA training, paired scoring and the separate bitwise rebuild of B. Rebuild wall time was 172.67 seconds. The two validation sides took 1306.36 seconds in total.

## What it builds on

Halo base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`.

- https://huggingface.co/thinkingmachines/Inkling-2-Mini
- https://github.com/whitecircle/halo

## Limits

One training seed and repeated prompts. Conditional primary accuracy was perfect for parseable outputs on both sides. No inference of reasoning improvement. The held-out all-domain result declined. Public Hub revisions are recorded in the manifest before the final push.

## Acknowledgment

- Rules read and accepted by: @LeonardoVilela, 2026-12-07
- Rules read and accepted by: @vit-ramos, 2026-12-12

## Paired evaluation

H200 clean checkout e7496be7 reproduced both scores with a fresh base cache and hash-verified staged inputs in 1562.41 seconds. Training was separate. Public Hub revisions are recorded in the manifest before the final push. Use the pinned evaluation files and adapter. For exact reconstruction of the selected lessons run `python freire/owner/phase3/build.py > train.jsonl`.

```sh
python freire/reproduce.py eval-pair ../assets --adapter release --output "$(mktemp -d)/paired"
```
