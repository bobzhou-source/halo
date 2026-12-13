. /home/qzhou29/halo-cc-news/r4-training/r6/env.sh
. $R/r6/evals.sh
. $R/r6/train.sh
ema main 126; run_eval dev main-126-ema $(adapter main 126 ema)
