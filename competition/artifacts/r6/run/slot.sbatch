#!/bin/bash
# Runs r6/stages-$SLOT/*.sh in name order, each once, until r6/stop-$SLOT exists or the job's time runs out.
#SBATCH --partition=gpu
#SBATCH -w n15
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=14
#SBATCH --mem=120G
#SBATCH --time=06:00:00
R=/home/qzhou29/halo-cc-news/r4-training
SLOT=${SLOT:?}
export PORT=$((8600 + $(printf %d "'$SLOT") % 50))
mkdir -p $R/r6/stages-$SLOT
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
while true; do
  for s in $R/r6/stages-$SLOT/*.sh; do
    [ -f "$s" ] && [ ! -f "$s.done" ] && { echo "$(date +%T) start $s"; bash "$s" > "$s.log" 2>&1; echo $? > "$s.done"; echo "$(date +%T) end $s rc=$(cat $s.done)"; }
  done
  [ -f $R/r6/stop-$SLOT ] && exit 0
  sleep 10
done
