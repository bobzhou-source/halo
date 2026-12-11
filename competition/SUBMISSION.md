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

Three changes speed up LoRA SFT of Muse Glimmer 30B on one GPU. They keep the data, the loss and the trained parameters the same.

`halo/models/families/muse_glimmer.py` runs the four `1 + w` sandwich norms of every decoder layer on Halo's grouped RMS norm Triton kernel, and the SwiGLU on the fused GLU combine. Both go in through `patch_layer_forward`, so gradient checkpointing still covers the layers. The kernels are on by default; `HALO_MUSE_GLIMMER_KERNELS=0` brings back upstream's forwards, which also take any call the kernels can't.

`gradient_checkpointing_plan: auto` measures and relaxes checkpointing on packed rows, and on unpacked rows that are all `max_length` tokens long, since every micro-batch of such a run has the same shape. `HALO_GRADIENT_CHECKPOINTING_PLAN` sets the field's default, because the row's config can't change.

AdamWBF16 takes its multi-tensor launch on Hopper as well as on Blackwell.

## Result

One H200, Muse Glimmer 30B at its pinned revision, seed 42, 25 steps, 3 interleaved repeats per side, from the official `compare.py run`. The geometric mean over the 9 points both sides fit goes from 2314.5 to 3127.6 tokens/s/GPU, a gain of 1.351. All 9 points are outside noise, and every repeat passes finite_loss, batch_digests, order, data, step1_loss, loss_band and loss_mean.

| Point | Base tokens/s/GPU | Head tokens/s/GPU |
|---|---|---|
| seq 1k, batch 1 | 1505.6 | 2978.7 |
| seq 1k, largest batch that fits (16) | 2591.9 | 3085.3 |
| seq 2k, batch 1 | 2127.5 | 4000.9 |
| seq 2k, largest batch that fits (8) | 2566.1 | 3053.5 |
| seq 4k, batch 1 | 2397.9 | 3472.7 |
| seq 4k, largest batch that fits (5) | 2548.6 | 2987.7 |
| seq 8k, batch 1 | 2441.8 | 2924.2 |
| seq 8k, largest batch that fits (2) | 2517.0 | 2970.9 |
| seq 16k, batch 1 | 2382.4 | 2830.0 |
| seq 16k, largest batch that fits (1) | 2382.4 | 2830.0 |
| seq 32k, batch 1 and largest batch | does not fit on either side | |

`artifacts/opt-meta-sft/result.json` holds every repeat.

## How to reproduce

```bash
HALO_GRADIENT_CHECKPOINTING_PLAN=auto python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

It needs one GPU and takes about 2 minutes on an H200. The base checkout ignores the variable.

## What it builds on

Nothing outside Halo. The norm kernel, the fused GLU combine and the checkpointing plan are Halo's own.

## Platforms used

Modal ran every GPU measurement on one H200 and the CPU test runs, about $33 in total. About $23 of that went to the official `compare.py run`.

## Limits

The gain is largest at small steps, 1.45x to 1.98x at batch 1 up to 4k tokens. Once a step holds 8k tokens or more it drops to about 1.2x: memory is full, every layer is still recomputed in the backward, and the time goes to the projection GEMMs. The plan keeps more activations, so batch-1 peaks rise (at 4k, 71.2 to 104.5 GiB). Peaks at the largest batch don't change. seq 32k fits on neither side.

The head's step-1 gradient norm is lower than the base's at steps of 8k tokens or more (at 16k, 4.2 against 1.1). The check doesn't judge this number. With the kernels off the base's value comes back; from step 2 on the two sides match, and every loss check passes. The kernels accumulate in fp32 where upstream rounds to bf16, which is the likely cause, but I haven't proven it against an fp32 reference. I measured on H200 only.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @bobzhou-source, 2026-12-10
