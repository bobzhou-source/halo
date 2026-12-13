. /home/qzhou29/halo-cc-news/r4-training/r6/env.sh
. $R/r6/evals.sh
. $R/r6/train.sh
run_eval dev main-63 $(adapter main 63 raw)
