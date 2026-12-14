#!/bin/bash
# Rebuild the released rank-48 adapter from the three training runs, inside the Halo 1.3.1 image, from the root of
# the Halo fork. Each step's output is the next step's input; CK is the checkpoints root.
#   1. Stage 1, round 1 (one H200):   halo launch grpo/offline examples/grpo/offline/muse_glimmer/offline-grpo-muse-glimmer-30b-forecasting-search-stage1.yaml -n 1
#      stopped at step 126; the export is its Polyak-EMA adapter.
#   2. Stage 1, round 2 (two H200s):  merge round 1 into the base, sample 4 new search episodes on 448 training
#      questions (forecasting/answer_rows.py), train ...-search-stage1-round2.yaml for 80 steps, export the EMA.
#   3. Stage 2 (two H200s):           merge the composed stage-1 adapter, build calibration pairs
#      (python -m forecasting.calibration_rows --sampled <stage-1 episodes> --train <train questions> --exclude <eval splits> ...),
#      train ...-calibration-stage2.yaml for 100 steps, keep the raw step-100 adapter.
set -euo pipefail
CK=${CK:-checkpoints}
R1=$CK/offline-grpo-muse-glimmer-30b-forecasting-search-stage1/checkpoint-126
R2=$CK/offline-grpo-muse-glimmer-30b-forecasting-search-stage1-round2/checkpoint-80
S2=$CK/offline-grpo-muse-glimmer-30b-forecasting-calibration-stage2/checkpoint-100
for c in $R1 $R2; do
  [ -s $c/ema-adapter/adapter_model.safetensors ] || python -c "from pathlib import Path; from forecasting.ema_adapter import export_ema_adapter; print(export_ema_adapter(Path('$c')))"
done
python competition/artifacts/final/run/compose_lora.py $R1/ema-adapter $R2/ema-adapter $CK/stage1-composed          # rank 32
python competition/artifacts/final/run/compose_lora.py $CK/stage1-composed $S2 $CK/final-adapter 1.0              # rank 48
