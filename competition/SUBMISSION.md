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

Four trainer-side changes to the weight push into vLLM. The served weights stay bit-identical: the gpt_oss exact-push test passes at EP2 and EP1.

1. Peer-only EP gather. `gather_cat_to_rank` (`halo/runtime/collectives.py`) collects every EP rank's expert shards on the forwarding rank. It used to SUM-reduce a zero-padded copy of the whole gathered tensor, so every rank sent the full layer, and the forwarding rank sent bytes it already held. Now each peer broadcasts only its own span, in 64 MiB windows, straight into the forwarding rank's result. That rank copies its own span locally.
2. No copy for a single-tensor buffer. `pack_tensors` (`halo/weight_sync/transport/packed_broadcast.py`) copied a buffer holding one tensor into a fresh allocation before sending it. On gpt-oss, each layer's 1 GB gate_up block is such a buffer. It is now sent from its own bytes.
3. Pipelined chunks on vLLM. The client (`halo/weight_sync/clients/base.py`, `vllm.py`) waited for each chunk to land before it staged the next. Now a middle chunk returns once it is declared and queued, and it lands before the next declare or the close. So the trainer stages chunk n+1 while the engine loads chunk n.
   - Only one declare is ever in flight.
   - The first and final chunks stay synchronous, so a first-chunk failure still leaves the sync replayable.
   - SGLang and multi-server groups keep the synchronous path.
4. Larger vLLM chunks over smaller buffers. Each vLLM chunk is one `/update_weights` call that ends in a device synchronize. The engine overlaps receiving one packed buffer with loading the one before, but only inside a call. With 1 GiB chunks of two 1 GiB buffers, most gpt-oss chunks held a single buffer, so nothing overlapped.
   - vLLM clients now cut 4 GiB chunks (`CHUNK_BYTES` on the client class, `halo/weight_sync/clients/vllm.py`) over three 512 MiB packed buffers. SGLang keeps 1 GiB, and `HALO_WEIGHT_SYNC_CHUNK_MB` still sets every engine's budget when given.
   - Single-shot engine calls reuse one kept-alive HTTP session instead of opening a connection each.
   - The push benchmark (gpt-oss-20b EP2, H200) went from 0.55 s to 0.42 s per push on top of changes 1 to 3.

## Result

Row `gpt-oss-20b-weight-sync-ep2` on 3x H200, 3 interleaved launches per side, judged by `compare.py rl`. The rate went from 1.27 to 2.10 syncs/s, a gain of 1.6502 (+65.02%). All checks passed on every repeat: workload, reward, logprob_gap and generation_length. The per-launch seconds per sync, step 1's push and the load times are in the manifest's `notes`, and the launch results are in `artifacts/weight-sync-ep2/`.

## How to reproduce

Start a fresh vLLM server on GPU 0 for each launch, as the row's notes in `scripts/benchmarks/reference/rows.yaml` give it. Then run, with a new or empty output directory:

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
- The 4 GiB vLLM chunk holds about 3 GiB more during a sync on the trainer's forwarding GPU and on the engine. Setting `HALO_WEIGHT_SYNC_CHUNK_MB` lowers both.
- Measured on gpt-oss-20b at EP2 on H200 only.

## Acknowledgment

- Rules read and accepted by: @bobzhou-source, 2026-12-11
