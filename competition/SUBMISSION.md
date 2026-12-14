# Submission

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B (revision `1297fd7dfeac4598948a5d15886968435c81c2b7`)
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal, firecrawl, openrouter, lovable
- Team lead: @bobzhou-source
- Branch of the public fork that holds the final code: ft-meta-forecasting-r6

## What we did and why

A forecaster has to find what was known before a question's date and then say how likely the outcome is. We
trained Muse-Glimmer-30B, with Halo offline GRPO on LoRA, to do both: search a local pre-cutoff web archive with
`web_search` and `fetch_page`, then answer `<answer>P(YES)</answer>`. The model is checkpoint
`bobzhou0/muse-glimmer-30b-forecasting-lora`, a rank-48 LoRA. Everything is scored on questions that resolved
after every training question.

## Method

- **Search archive.** SQLite FTS5 over 1,264,579 documents crawled 2024-06-01 to 2026-10-15: 262,504 CC-NEWS
  articles plus 1,002,075 Common Crawl pages (Wikipedia, arXiv, `.gov`, `.edu` and entity-matched web pages from
  Atlantic-CC). The tools return only pages crawled before the forecast date. An audit of all 4,000 stage-1 training
  episodes found no later document.
- **Stage 1, search-augmented RL** (rank 32,
  `examples/grpo/offline/muse_glimmer/offline-grpo-muse-glimmer-30b-forecasting-search-stage1*.yaml`). Whole
  on-policy search episodes, four per question, are one offline-GRPO group. The loss covers assistant turns only
  (`halo/trainers` multi-turn mask). The reward is a strictly proper Brier + clipped-log score minus costs for
  forced answers and excess calls (`forecasting/rewards.py`). Round 1 used 1,000 balanced questions and kept the
  Polyak EMA at step 126. Round 2 resampled 448 questions from that model and ran 80 steps.
- **Stage 2, learned calibration** (rank 16, `...-forecasting-calibration-stage2.yaml`,
  `forecasting/calibration_rows.py`). Each pair contrasts the original final turn with the same reasoning plus a
  calibration line and a shrunk answer, logit g(p) = 0.5 · logit(p). 100 steps.
- The three LoRAs are composed exactly into one rank-48 LoRA on the stock base
  (`competition/artifacts/final/run/compose_lora.py`, `build_adapter.sh`).

## Results

Brier (lower is better), log score (higher is better), ECE over 10 bins. "Hybrid base" is the base model with the
same tools and archive. p-values come from a paired cluster bootstrap over questions (`forecasting/eval.py
--compare`, 2,000 resamples). The outputs are in `competition/artifacts/final/`.

| Eval | Trained | Hybrid base | Trained − base |
|---|---|---|---|
| Fresh, Oct–Dec 2026, 200 questions × 3 seeds (n=600): Brier | **0.2073** | 0.2219 | −0.0146 (p 0.077) |
| Fresh: log score | **−0.6126** | −0.7569 | +0.1443 (p < 0.001) |
| Fresh: ECE | **0.1508** | 0.1844 | −0.0336 (p 0.025) |
| Fresh: malformed | 0 / 600 | 12 / 600 | |
| Hard dev, n=300: Brier | **0.2444** | 0.2673 | −0.0229 (p 0.039) |
| Hard dev: log score / ECE | −0.6979 / 0.1653 | −0.8661 / 0.2114 | |
| ForecastBench 2026-09-27, blind, n=200: Brier | 0.1824 | 0.1825 | −0.0001 (p 0.99) |
| ForecastBench blind: ECE / Murphy reliability | **0.0434 / 0.0042** | 0.0813 / 0.0082 | |

On the fresh split the stage-1 model alone scores 0.2210. Earlier, with a 4-turn cap and a 1.4 GB news-only
archive, the base model scored 0.2358. External models on the same fresh questions, each with its native prompt
and pre-cutoff retrieval and 0% malformed: `nikhilchandak/OpenForecaster-8B` 0.2947 Brier (log −0.8277, ECE
0.2546) and `LightningRodLabs/foresight-32B` 0.3403 (log −0.9858, ECE 0.3252). A commercial Flash baseline,
`gemini-3.8-flash`, scored 0.2086 in an earlier run on the same split.

ForecastBench ran on the 2026-09-27 round, filtered for zero overlap with training. The blind set is 100 market and
100 dataset questions with no crowd price; stage 1 scores 0.1797 there.

We also scored the 100 market questions with the crowd price at the freeze date in the prompt. Base scores 0.1314
and stage 1 scores 0.1287, against 0.1291 for the raw crowd price. The calibrated model scores 0.1575
(+0.0261 vs base, p 0.007). The calibration map is fixed and ignores context, so it pulls forecasts that already
follow the crowd toward 0.5. With the blind dataset half averaged in, overall Brier is 0.1377 for base and 0.1400
for stage 1. ForecastBench's published Public median is 0.139, but that figure aggregates many rounds, so it does
not compare directly.

General check on 750 paired items: 94.93% vs 94.80% for base. MMLU is 92.0% vs 91.7%, GSM8K 95.3% vs 95.3%, and
instruction checks 100% vs 100%.

## How to reproduce

```bash
# In the halo:hopper 1.3.1 image, from the root of this branch
bash competition/artifacts/final/run/eval.sh        # ARCHIVE, DATA, ADAPTER set as its header says
python -m forecasting.eval --compare <base>/metrics.json <trained>/metrics.json
# Retrain: the three recipes in examples/grpo/offline/muse_glimmer/, then
bash competition/artifacts/final/run/build_adapter.sh
```

Training rows, questions, eval splits and the archive build code are in `bobzhou0/halo-forecasting-dataset`. The
6.1 GB archive is rebuilt from public Common Crawl data with its `archive/build_archive.py` and `sort_archive.sh`.

## Third-party materials

- `meta-models/Muse-Glimmer-30B`, revision `1297fd7dfeac4598948a5d15886968435c81c2b7`.
- Questions and outcomes: public Kalshi, Manifold and Polymarket APIs; ForecastBench 2026-09-27 round.
- Archive: Common Crawl CC-NEWS and `commoncrawl/atlantic-cc-v1.0`.
- Baselines: `nikhilchandak/OpenForecaster-8B`, `LightningRodLabs/foresight-32B`, `gemini-3.8-flash`.

## Platforms used

- Modal: H200 jobs for rollouts, training and evals in the earlier rounds, and in-image CPU tests.
- Firecrawl: dated web evidence for the first-round training and eval questions, kept only when published before
  each forecast date.
- OpenRouter: `anthropic/claude-haiku-5.5` as an outcome-blind judge for first-round reward ties.
- Lovable: the writeup (link to follow).
- The final two-stage training and evals ran on a university GPU cluster (H200 and RTX 6000 PRO).

## Limits

The fixed-slope calibration step hurts when the prompt already holds a crowd price; a context-dependent map is
untested. Fresh-split Brier improves at p 0.077, which is not significant at 0.05; log score and ECE are. The
external baselines retrieved from the 1.1 GB news-only archive (262,504 CC-NEWS articles), not the full archive.

## Acknowledgment

- Rules read and accepted by: @bobzhou-source, 2026-12-11
