# R6 eval helpers, sourced after env.sh. Every eval writes its own directory and is skipped once complete, so a
# slot killed at its time limit loses only the eval it was running.
C=$R/r6/checkpoints
# fresh ARM STEP: checkpoint STEP of ARM is completely written (its trainer state is over three minutes old).
fresh() { [ -n "$(find $C/$1/checkpoint-$2/trainer_state.json -mmin +3 2>/dev/null)" ]; }
# Export the Polyak-EMA adapter of checkpoint STEP of ARM to its ema-adapter directory.
ema() {
  [ -s $C/$1/checkpoint-$2/ema-adapter/adapter_model.safetensors ] && return 0
  module load apptainer/1.4.3
  apptainer exec --cleanenv --bind "$R:/r4,$R/r6/code:/workspace" --pwd /workspace \
    --env PYTHONPATH=/workspace,CUDA_VISIBLE_DEVICES=,TMPDIR=/r4/tmp $R/halo-hopper-1.3.1.sif python -c \
    "from pathlib import Path; from forecasting.ema_adapter import export_ema_adapter; print(export_ema_adapter(Path(\"/r4/r6/checkpoints/$1/checkpoint-$2\")))"
}
# adapter ARM STEP KIND: the trained (raw) or EMA adapter directory of a checkpoint.
adapter() { if [ $3 = ema ]; then echo $C/$1/checkpoint-$2/ema-adapter; else echo $C/$1/checkpoint-$2; fi; }
# run_eval SPLIT NAME [ADAPTER]: dev300 (seed 0) or fresh600 (seeds 0 1 2); no adapter is the base model.
run_eval() {
  local split=$1 name=$2 out=$E/$1-$2 data cand=()
  [ -s $out/predictions.jsonl ] || [ -s $out/$name/predictions.jsonl ] && return 0
  rm -rf $out
  if [ $split = dev ]; then data=(--split dev_2026 --seeds 0 --data $R/dev_2026.jsonl)
  else data=(--split fresh --seeds 0 1 2 --data $R/fresh.jsonl); fi
  [ -n "${3:-}" ] && cand=(--candidates $name=$3)
  step eval $split $name ${3:-}
  python -m forecasting.eval "${EVAL[@]}" --max-seconds 18000 "${data[@]}" "${cand[@]}" --out $out
}
# run_gc NAME [ADAPTER]: the General Check (MMLU, GSM8K, instruction following).
run_gc() {
  local out=$E/gc-$1
  [ -s $out/metrics.json ] && return 0
  rm -rf $out; mkdir -p $out
  step general-check $1 ${2:-}
  python -m forecasting.general_check ${2:+--adapter $2} --cache $R/r6/gc-cache --port $PORT --out $out
}
