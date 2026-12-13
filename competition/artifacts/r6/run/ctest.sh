R=/home/qzhou29/halo-cc-news/r4-training
module load apptainer/1.4.3
apptainer exec --cleanenv --bind "$R:/r4,$R/tmp:/tmpd,$R/r6/code-test:/workspace" --pwd /workspace \
  --env PYTHONPATH=/workspace,HF_HOME=/r4/hf,HF_HUB_OFFLINE=1,TMPDIR=/r4/tmp,CUDA_VISIBLE_DEVICES= \
  $R/halo-hopper-1.3.1.sif "$@"
