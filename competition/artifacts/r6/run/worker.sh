# Shared R6 task queue: every slot runs this; it takes the first task in r6/tasks (name order) that is not done,
# not failed, whose NN-name.ready (if any) exits 0, and that no live slot holds. A claim carries a heartbeat, so a
# slot killed at its time limit frees its task for the next slot. Exits when every task is done or failed.
R=/home/qzhou29/halo-cc-news/r4-training
T=$R/r6/tasks; Q=$R/r6/eval/claims
mkdir -p $Q
claim() {
  local d=$Q/$1 got=1
  exec 9>$Q/.lock; flock 9
  if mkdir $d 2>/dev/null || [ -z "$(find $d/beat -mmin -5 2>/dev/null)" ]; then
    echo ${SLURM_JOB_ID:-?} > $d/job; touch $d/beat; got=0
  fi
  flock -u 9; exec 9>&-
  return $got
}
while true; do
  left=0; ran=0
  for f in $T/*.sh; do
    t=$(basename $f .sh); d=$Q/$t
    [ -f $d/done ] && continue
    [ -f $d/failed ] && continue
    left=1
    [ -f $T/$t.ready ] && ! bash $T/$t.ready >/dev/null 2>&1 && continue
    claim $t || continue
    (while sleep 60; do touch $d/beat; done) & hb=$!
    echo "$(date +%T) job ${SLURM_JOB_ID:-?} start $t"
    bash $f > $d/log.$(date +%s) 2>&1; rc=$?
    kill $hb
    if [ $rc = 0 ]; then date > $d/done; else echo $rc > $d/failed; fi
    echo "$(date +%T) end $t rc=$rc"
    ran=1; break
  done
  [ $left = 0 ] && exit 0
  [ $ran = 0 ] && sleep 30
done
