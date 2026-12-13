set -euo pipefail
umask 077
R=/home/qzhou29/halo-cc-news/r4-training
export PATH="$R/vllm-venv/bin:$PATH"
export HF_HOME="$R/hf" HF_HUB_CACHE="$R/hf/hub" HF_DATASETS_CACHE="$R/hf/datasets" TMPDIR="$R/tmp" HF_HUB_OFFLINE=1
export PYTHONPATH="$R/r6/code" VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ENFORCE_STRICT_TOOL_CALLING=0
export CUDA_HOME=$R/vllm-venv/lib/python3.12/site-packages/nvidia/cu13 PATH=$R/vllm-venv/lib/python3.12/site-packages/nvidia/cu13/bin:$PATH
O=$R/r6/out; E=$R/r6/eval; DB=$R/cc_news_r4.sqlite
cd $R/r6/code
step() { echo "=== $(date +%FT%T) $*"; }
EVAL=(--backend vllm --search --temperature 0.7 --top-p 1.0 --max-tokens 4096 --tensor-parallel-size 1
  --max-num-batched-tokens 16384 --news-db $DB --port $PORT)
