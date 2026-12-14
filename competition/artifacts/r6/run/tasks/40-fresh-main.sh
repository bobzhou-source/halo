. /work/forecasting/r6/env.sh
. $R/r6/evals.sh
read name s kind < $E/best.txt
run_eval fresh $name $(adapter main $s $kind)
