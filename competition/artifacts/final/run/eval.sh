#!/bin/bash
# The evals behind the reported numbers (vLLM backend, one H200, TP 1). ARCHIVE is the search archive built by
# archive/build_archive.py + sort_archive.sh of bobzhou0/halo-forecasting-dataset; DATA holds its eval/ files.
# ADAPTER is a local copy of bobzhou0/muse-glimmer-30b-forecasting-lora; drop --candidates to score the base model.
set -euo pipefail
: "${ARCHIVE:?}" "${DATA:?}" "${ADAPTER:?}" "${OUT:=/tmp/ftmeta-final}"
common=(--backend vllm --search --temperature 0.7 --top-p 1.0 --max-tokens 4096 --news-db "$ARCHIVE"
        --max-num-batched-tokens 16384 --candidates trained="$ADAPTER")
python -m forecasting.eval "${common[@]}" --split fresh --seeds 0 1 2 --data "$DATA/fresh.jsonl" --out "$OUT/fresh"
python -m forecasting.eval "${common[@]}" --split dev_2026 --seeds 0 --data "$DATA/dev_2026.jsonl" --out "$OUT/dev"
python -m forecasting.eval "${common[@]}" --split forecastbench_2026 --seeds 0 --data "$DATA/forecastbench_2026_blind.jsonl" --out "$OUT/fb-blind"
python -m forecasting.eval "${common[@]}" --split forecastbench_2026 --seeds 0 --data "$DATA/forecastbench_2026_with_freeze_values.jsonl" --out "$OUT/fb-freeze"
python -m forecasting.general_check --adapter "$ADAPTER" --out "$OUT/general" --max-tokens 3072 --temperature 0.7 --top-p 1.0
# Paired cluster bootstrap against a base run: python -m forecasting.eval --compare BASE/metrics.json TRAINED/metrics.json
