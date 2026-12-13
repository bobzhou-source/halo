# Submission

## Track

- Track: opt-gpt-oss
- Model: unsloth/gpt-oss-20b-BF16
- Category (optimization tracks): weight-sync
- Reference row (optimization tracks): gpt-oss-20b-weight-sync-ep2
- Best-use tracks: modal
- Team lead: @bobzhou-source
- Branch of the public fork that holds the final code: opt-gpt-oss-weight-sync

## What changed and why

Each EP peer sends only its own shard to the forwarding rank. A Triton kernel interleaves BF16 gate and up weights without floating-point arithmetic. The trainer starts the pause while preparing weights, stages the next chunk during the current load and uses CUDA events to protect buffers still in use.

The vLLM client sends oversized banks from their own storage and packs expert biases before smaller banks. Three 512 MiB buffers per receiver and 3 GiB chunks let vLLM load one buffer while receiving another. EP2 and EP1 both preserved the served values exactly.

## Result

Colby n15, job 98267, measured commit 0f7cc8e49e vs f46dfdbb0bd1: 45 files changed, 3530 insertions(+), 234 deletions(-). Median 0.936432 to 1.954334 syncs/s (1067.883 to 511.683 ms). Base repeats in ms: 1065.173, 1068.047, 1067.883. Head: 510.536, 512.032, 511.683. The official gain was +108.70% on three H200s over steps 3 to 20. Workload, reward, log-probability gap and generation length passed on all three interleaved repeats. See `artifacts/weight-sync-ep2/w4/`.

## How to reproduce

Start a fresh row vLLM server on GPU 0 with `CUDA_DEVICE_MAX_CONNECTIONS=8` for every launch on both sides. Set `CUDA_DEVICE_MAX_CONNECTIONS=1` on the trainer. Use an empty output directory:

```bash
CUDA_VISIBLE_DEVICES=1,2 torchrun --nproc_per_node=2 scripts/training/grpo/online.py scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml --output_dir=/tmp/halo-ws-ep2-run --attn_implementation=flex_attention
```

Score each launch with `rl_metrics.py ... --sync` and compare both sides with `compare.py rl gpt-oss-20b-weight-sync-ep2`.

## What it builds on

nothing

## Limits

- Pipelining is on for vLLM only. SGLang's stager reuses one arena, so its next chunk would overwrite one still being sent.
- A failed middle chunk now raises at the next chunk or at the close, not in its own call. The engine is marked unusable either way.
- Step 1's push gains less than the steady pushes.
- Lower `HALO_WEIGHT_SYNC_CHUNK_MB` to trade overlap for lower peak memory. The GPT-OSS pinned-routing CPU convention fails on both the base and this branch.
- Measured on gpt-oss-20b at EP2 on H200 only.

## Acknowledgment

- Rules read and accepted by: @bobzhou-source, 2026-12-11
