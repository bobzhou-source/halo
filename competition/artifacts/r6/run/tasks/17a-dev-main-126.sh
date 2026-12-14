. /work/forecasting/r6/env.sh
. $R/r6/evals.sh
. $R/r6/train.sh
run_eval dev main-126 $(adapter main 126 raw)
