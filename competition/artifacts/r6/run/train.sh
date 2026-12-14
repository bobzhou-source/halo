# Usage: train ARM — one epoch of offline GRPO for arm main or permuted on this slot's GPU, resuming from the newest
# complete checkpoint when the output dir has one.
train() {
  local arm=$1 out=$R/r6/checkpoints/$1 extra=()
  while [ ! -s $O/audit.json ]; do sleep 30; done
  python3 -c "import json,sys; d=json.load(open('$O/audit.json')); sys.exit(0 if d['failures']==[] else 1)"
  mkdir -p $out
  # A slot killed at its time limit mid-save leaves a checkpoint without trainer_state.json; set it aside.
  for c in $out/checkpoint-[0-9]*; do [[ $c != *.partial-* ]] && [ -d "$c" ] && [ ! -s "$c/trainer_state.json" ] && mv "$c" "$c.partial-$(date +%s)"; done
  local target=$(cat $R/r6/stop-train-$arm 2>/dev/null || true)
  [ -n "$target" ] && [ -s $out/checkpoint-$target/trainer_state.json ] && { step $arm already at $target; return 0; }
  ls -d $out/checkpoint-* >/dev/null 2>&1 && extra=(--resume_from_checkpoint=true)
  module load apptainer/1.4.3
  nvidia-smi --query-gpu=name,memory.free --format=csv
  sed -e "s|^dataset: .*|dataset: /r4/r6/out/$arm.jsonl|" -e "s|^output_dir: .*|output_dir: /r4/r6/checkpoints/$arm|" \
    $R/r6/code/examples/grpo/offline/muse_glimmer/offline-grpo-muse-glimmer-30b-forecasting-r6-$arm.yaml > $R/r6/$arm.yaml
  grep -E "^(dataset|output_dir):" $R/r6/$arm.yaml
  step train $arm "${extra[@]}"
  apptainer exec --nv --cleanenv --bind "$R:/r4,$R/tmp:/tmpd,$R/r6/code:/workspace" --pwd /workspace \
    --env "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:?scheduler did not bind a GPU}" \
    --env PYTHONPATH=/workspace,HF_HOME=/r4/hf,HF_DATASETS_CACHE=/r4/hf/datasets,TMPDIR=/r4/tmp,HALO_DATA_ROOT=/r4,HF_HUB_OFFLINE=1 \
    --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    $R/halo-hopper-1.3.1.sif python scripts/training/grpo/offline.py /r4/r6/$arm.yaml "${extra[@]}" &
  local pid=$! stop
  # r6/stop-train-ARM holds a step: once that checkpoint is complete the run stops there, its LR schedule untouched.
  while kill -0 $pid 2>/dev/null; do
    stop=$(cat $R/r6/stop-train-$arm 2>/dev/null || true)
    if [ -n "$stop" ] && [ -s $out/checkpoint-$stop/trainer_state.json ]; then
      sleep 120
      kill -TERM $pid; for _ in $(seq 60); do kill -0 $pid 2>/dev/null || break; sleep 2; done
      kill -KILL $pid 2>/dev/null || true; wait $pid || true
      ls -la $out/checkpoint-$stop
      step stopped $arm at $stop
      return 0
    fi
    sleep 30
  done
  wait $pid
  test -s $out/adapter_model.safetensors
  step trained $arm
}
