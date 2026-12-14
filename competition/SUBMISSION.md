# Submission

## Track

- Track: opt-gpt-oss
- Model: unsloth/gpt-oss-20b-BF16
- Category (optimization tracks): weight-sync
- Reference row (optimization tracks): gpt-oss-20b-weight-sync-ep2
- Best-use tracks: modal, lovable
- Team lead: @bobzhou-source
- Branch of the public fork that holds the final code: opt-gpt-oss-weight-sync

## What changed and why

Each EP peer sends only its own shard to the forwarding rank. A Triton kernel interleaves BF16 gate and up weights without floating-point arithmetic. The trainer starts the pause while preparing weights, stages the next chunk during the current load and uses CUDA events to protect buffers still in use.

The vLLM client sends oversized banks from their own storage and packs expert biases before smaller banks. A 4.5 GiB chunk fits three expert layers. Closing each buffer after it crosses 1 GiB lets vLLM load one layer while receiving another. EP2 and EP1 both preserved the served values exactly.

## Result

Measured on three H200 GPUs, commit 4ad528f8d9 vs f46dfdbb0bd1: 52 files changed, 6529 insertions(+), 239 deletions(-). Median 0.931189 to 2.074644 syncs/s (1073.896 to 482.010 ms). Base repeats in ms: 1074.171, 1073.896, 1068.672. Head: 480.979, 482.010, 484.093. The official gain was +122.80% on three H200s over steps 3 to 20. Workload, reward, log-probability gap and generation length passed on all three interleaved repeats. See `artifacts/weight-sync-ep2/w5/`.

## How to reproduce

Start a fresh row vLLM server on GPU 0 with `CUDA_DEVICE_MAX_CONNECTIONS=8` for every launch on both sides. Set `CUDA_DEVICE_MAX_CONNECTIONS=1` on the trainer. Use an empty output directory:

```bash
CUDA_VISIBLE_DEVICES=1,2 torchrun --nproc_per_node=2 scripts/training/grpo/online.py scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml --output_dir=/tmp/halo-ws-ep2-run --attn_implementation=flex_attention
```

Score each launch with `rl_metrics.py ... --sync` and compare both sides with `compare.py rl gpt-oss-20b-weight-sync-ep2`.

## Platforms used

- Modal: earlier H200 development, sweeps, GPU tests, CPU checks and the earlier three-repeat comparison ($58.65).
- Lovable: hosts the interactive writeup.
- The reported comparison, profiles and exactness tests ran on three H200 GPUs.

## What it builds on

nothing

## Limits

- Pipelining is on for vLLM only. SGLang's stager reuses one arena, so its next chunk would overwrite one still being sent.
- A failed pipelined chunk now raises at the next chunk or at the close, not in its own call. The engine is marked unusable either way.
- Step 1's push gains less than the steady pushes.
- Lower `HALO_WEIGHT_SYNC_CHUNK_MB` to trade overlap for lower peak memory. The GPT-OSS pinned-routing CPU convention fails on both the base and this branch.
- Measured on gpt-oss-20b at EP2 on H200 only.

## Acknowledgment

- Rules read and accepted by: @bobzhou-source, 2026-12-11
