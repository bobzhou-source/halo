# Submission

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal, firecrawl, openrouter
- Team lead: @bobzhou-source
- Branch of the public fork that holds the final code: ft-meta-forecasting

## What changed and why

The model answers dated yes/no questions with a probability, and the goal was a better-calibrated forecaster
trained only on questions whose forecast dates come before every eval question's.

- `forecasting/`: the chronological splits, Firecrawl evidence kept only when published before the forecast date,
  eight base-model rollouts per question, the reward stack, the eval and the general check.
- Reward: the clamped log score of the true outcome. An outcome-blind judge, anthropic/claude-haiku-5.5 on
  OpenRouter, breaks exact ties, folded in by float64 shaping that keeps every strict log-score order
  (`forecasting/rewards.py`).
- `halo/callbacks/polyak_ema.py`: a Polyak EMA of the trainable weights at decay 0.995, swapped in before the
  final save, so the exported adapter is that average.
- Control: the same recipe trained on outcomes permuted across questions. A real gain has to beat it.

## Result

The trained adapter is worse calibrated than the base model. On the 500-question test split, 3 seeds, scored by
`eval_command`, Brier rises from 0.202571 to 0.206851 at p 0.104 and ECE from 0.092932 to 0.114618 at p 0.025.
Against the permuted-outcome control the test Brier difference is -0.005009 at p 0.086, not significant. MMLU,
GSM8K and instruction checks show no loss. Every number, the diff-in-diff and the train/eval overlap audit,
which finds no exact, near-duplicate or same-event pair, are in `submission.yaml`.

The trained model forecasts more extreme probabilities. The likely cause is the default `quantile_norm`
advantage: it ranks completions within a group, so the most extreme forecast on the realized side wins whatever
its margin, and the log score stops being a proper target. `z_norm` keeps the reward magnitudes and was not
tested.

## How to reproduce

```bash
# Score the base model, then the trained adapter (one H200, halo:hopper image)
python -m forecasting.eval --model meta-models/Muse-Glimmer-30B \
  --data bobzhou0/muse-glimmer-forecasting-eval --split test --seeds 0 1 2 --out /tmp/ftmeta-eval
python -m forecasting.eval --model meta-models/Muse-Glimmer-30B \
  --adapter bobzhou0/muse-glimmer-30b-forecasting-lora \
  --data bobzhou0/muse-glimmer-forecasting-eval --split test --seeds 0 1 2 --out /tmp/ftmeta-eval-trained
python -m forecasting.eval --compare /tmp/ftmeta-eval/metrics.json /tmp/ftmeta-eval-trained/metrics.json
# Retrain (one H200)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True halo launch grpo/offline \
  examples/grpo/offline/muse_glimmer/offline-grpo-muse-glimmer-30b-forecasting-lora.yaml -n 1
```

## What it builds on

- LightningRodLabs/future-as-label-paper-training-dataset: the training, dev and test questions and outcomes.
- The Manifold Markets public API: the fresh split.

## Limits

Calibration got worse, as above. The MiniMax-M4 asymmetric advantage clip was not applied, and White Circle
policy checks were not run because the API key was rejected. Training questions resolve after the test
forecast dates, so only the fresh split is free of later outcome knowledge.

## Acknowledgment

- Rules read and accepted by: @bobzhou-source, 2026-12-11
