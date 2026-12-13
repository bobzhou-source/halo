# Usage: roll CHUNK... — sample g=4 full episodes for 125-question chunks of $O/items.jsonl.
roll() {
  while [ ! -s $O/items.jsonl ]; do sleep 15; done
  for c in "$@"; do
    [ -s $O/sampled-$c.jsonl ] && continue
    step roll chunk $c
    sed -n "$((c * 125 + 1)),$((c * 125 + 125))p" $O/items.jsonl > $O/items-$c.jsonl
    python -m forecasting.answer_sampling --items $O/items-$c.jsonl --news-db $DB --out $O/sampled-$c.tmp \
      --completions 4 --max-tokens 4096 --temperature 0.7 --top-p 1.0 --max-num-seqs 96 --workers 96 \
      --max-generation-seconds 9000 --request-timeout 1800 --tensor-parallel-size 1 --max-num-batched-tokens 16384 \
      --port $PORT
    mv $O/sampled-$c.tmp $O/sampled-$c.jsonl
  done
}
