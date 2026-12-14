. /work/forecasting/r6/env.sh
. $R/r6/evals.sh
read name s kind < $E/best.txt
control=permuted-$s
if [ $kind = ema ]; then ema permuted $s; control+=-ema; fi
run_eval fresh $control $(adapter permuted $s $kind)
