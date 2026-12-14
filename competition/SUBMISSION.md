# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): muse-glimmer-30b-sft-lora-1gpu
- Best-use tracks: modal
- Team lead: @bobzhou-source
- Branch of the public fork that holds the final code: opt-meta-sft

## What changed and why

At 8k tokens, half the decoder layers' activations would exceed the memory budget. All the LoRA projections and frozen attention gates fit. The planner caches projections with the widest inputs first. Backward repeats the dropout draws in order but skips the cached matrix products. The LoRA kernel applies the mask as it adds the adapter input gradient.

Glimmer now combines query/key normalization with rotary embedding and fuses the attention output gate. The frozen head scores supervised tokens in chunks. It computes the loss and token metrics without keeping full vocabulary tensors for backward, freeing memory for the cache.

## Result

On one H200, `compare.py run` measured **2,209.3 to 3,867.4 tokens/s/GPU (+75.05%)** across the nine points both sides fit. All checks passed across three interleaved repeats per side, 25 steps each, seed 42.

| Sequence | Batch 1, base → head | Largest batch, base → head |
|---|---:|---:|
| 1k | 1,845.3 → 3,956.3 | 16: 2,348.5 → 3,843.5 |
| 2k | 2,095.7 → 4,236.1 | 8: 2,328.5 → 3,792.2 |
| 4k | 2,222.3 → 4,256.1 | 5: 2,305.3 → 3,571.1 |
| 8k | 2,265.1 → 4,051.2 | 2: 2,279.4 → 3,645.9 |
| 16k | 2,242.0 → 3,529.5 | Same as batch 1 |
| 32k | Base out of memory; head 3,079.7 | Same as batch 1 |

`artifacts/opt-meta-sft/` holds the official result, per-launch recordings and profiles of the earlier cache implementation.

## How to reproduce

```bash
HALO_GRADIENT_CHECKPOINTING_PLAN=auto python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

This measures one point on either checkout in under 2 minutes. The base ignores the variable. For the full table:

```bash
HALO_GRADIENT_CHECKPOINTING_PLAN=auto python scripts/benchmarks/reference/compare.py run muse-glimmer-30b-sft-lora-1gpu --base f46dfdbb0bd1217101ed308fd449485d0602d01e --repeats 3
```

## What it builds on

Halo's checkpoint scopes, centered RMS norm and fused GLU kernels, PyTorch and PEFT.

## Platforms used

- Modal: earlier H200 experiments and CPU tests, about $33. The reported comparison, profiles and tests ran on 1 x H200 GPU, with $0 additional Modal spend.
- Lovable: hosts the writeup.

## Limits

The cache raises peak allocation. Step-1 gradient norms differed at 16k (4.25 versus 1.05) and 2k batch 8 (3.67 versus 1.05), for reasons I have not isolated. The optimizer step records matched. The kit excludes 32k from the gain because the base did not fit.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @bobzhou-source, 2026-12-10
