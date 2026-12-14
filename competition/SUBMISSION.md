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

At 8k tokens, keeping half the decoder layers' activations would exceed the memory budget. The output and rank activation of every LoRA projection fit. The checkpoint planner saves projections with the widest inputs first. Backward replays dropout in order for the adapter gradients but skips the cached matrix products.

The frozen head scores supervised positions in chunks. Each chunk applies Glimmer's logit multiplier and cap, computes the loss and token metrics, and leaves only the hidden gradient for backward. This frees memory for the projection cache. The run also uses fused LoRA, sandwich and query/key norms, SwiGLU, checkpoint planning on fixed-length rows and the Hopper multi-tensor AdamWBF16 step.

## Result

On one H200, `compare.py run` measured **2,208.7 to 3,558.8 tokens/s/GPU (+61.13%)** across the nine points both sides fit. All checks passed across three interleaved repeats per side, 25 steps each, seed 42.

| Sequence | Batch 1, base → head | Largest batch, base → head |
|---|---:|---:|
| 1k | 1,824.9 → 3,690.4 | 16: 2,349.4 → 3,512.0 |
| 2k | 2,088.4 → 3,945.3 | 8: 2,329.9 → 3,454.6 |
| 4k | 2,240.8 → 3,950.9 | 5: 2,309.0 → 3,284.2 |
| 8k | 2,270.4 → 3,684.8 | 2: 2,277.4 → 3,335.7 |
| 16k | 2,241.5 → 3,250.6 | Same as batch 1 |
| 32k | Base out of memory; head 2,873.7 | Same as batch 1 |

`artifacts/opt-meta-sft/` holds the official result, per-launch recordings and separate profiles.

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

Colby ran the reported comparison, profiles and tests on one H200 NVL. Earlier experiments used about $33 on Modal. This run spent $0 on Modal.

## Limits

The cache raises peak allocation. At 16k the step-1 gradient norm fell from 4.3 to 1.1 for reasons I have not isolated. The optimizer update records matched. The kit excludes 32k from the gain because the base did not fit.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @bobzhou-source, 2026-12-10
