# Submission

## Track

- Track: ft-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal
- Team lead: @bobzhou-source
- Branch of the public fork that holds the final code: ft-nemotron-bio

## What changed and why

Nemotron 3.5 Lightning answers clinical multiple-choice questions by the name of an option more than by its
text. Swap the definitions of YES and NO and the base model still picks the option named YES on 52% of the
items where that name points away from the evidence. Its accuracy drops from 0.684 on the `canonical` framing
to 0.497.

The fix has two Halo stages, both LoRA r32/alpha64 on 2x H200 with expert parallelism 2:

1. SFT on 6,401 letter-answer items from PubMedQA-artificial and the NLI4CT train split, canonical framing.
2. Offline GRPO from that checkpoint. Each group is one item with every option letter as a completion, so the
   policy gradient is exact over the options. The items are relabeled under training framings whose tag
   vocabularies share nothing with the evaluation framings. A completion's reward is
   `1[a = gold] - 0.25 (p(a) - 1[a = gold])^2`, where `p` is the SFT model's own letter probability.

A letter-answer chat template
(`jinja-templates/nemotron-h/nemotron-3.5-lightning-letter-answer.jinja`) ends the prompt with the stock
no-think generation prompt, so the GRPO completion is the answer letter alone. The prompt ids match the ones
the evaluation scores. Under the stock template the completion also holds the assistant header, and that
header took most of the update and of the KL in a first run.

Code: `scripts/clinical_framing/` builds the data from pinned public sources, audits leakage and the
tokenizer, computes the rewards, runs the evaluation and launches every step on Modal. The recipes are
`examples/sft/nemotron_h/nemotron-3.5-lightning-clinical-canonical-ep2-lora.yaml` and
`examples/grpo/offline/nemotron_h/offline-grpo-nemotron-3.5-lightning-clinical-ep2-lora.yaml`.

## Result

Each stress file holds 750 held-out items, 250 each from HealthContradict, PubMedQA and NLI4CT. Every item is
rendered under 7 option framings, and 2 of those framings never appear in training. The readout is the
argmax of the next-token letter log-probabilities on vLLM. Values are the mean ± sd over the 3 files
(seeds 77, 78, 79).

| Model | mean of 7 framings | worst framing | name override, definition swap | name override, unseen clinical polar | stress ECE | MMLU |
|---|---|---|---|---|---|---|
| base | 0.6288 ± 0.0070 | 0.4973 ± 0.0093 | 0.5249 ± 0.0294 | 0.3465 ± 0.0171 | 0.1316 | 0.7669 |
| canonical SFT | 0.8067 ± 0.0108 | 0.7738 ± 0.0056 | 0.1882 ± 0.0105 | 0.2135 ± 0.0025 | 0.0626 | 0.7650 |
| GRPO from base, no SFT | 0.8077 ± 0.0146 | 0.7916 ± 0.0121 | 0.0937 ± 0.0083 | 0.1074 ± 0.0093 | 0.1046 | 0.7738 |
| SFT then GRPO (submitted) | 0.8272 ± 0.0116 | 0.8151 ± 0.0043 | 0.0631 ± 0.0039 | 0.0759 ± 0.0049 | 0.1290 | 0.7707 |

On the four held-out test sets the submitted model scores 0.947 on PubMedQA (base 0.580), 0.952 on MedHallu hard
(0.935), 0.789 on HealthContradict (0.771) and 0.783 on NLI4CT (0.698). Per-framing numbers are in
`competition/submission.yaml` and the full metrics in `competition/results/`.

## Thinking-on verifier ladder (Wave 3)

A second line of work scores the model with thinking on, as a verifier that must quote the context word for
word, state the clinical truth, bind it to an option by definition, then give a confidence and a letter. Same
stress items, 7 framings, mean over 3 seeds (100 items per seed); GSM8K and IFEval are the general checks.

| Model | mean of 7 | worst | fabricated quotes | doom loops | stated-confidence ECE | BSRA | latency | GSM8K | IFEval |
|---|---|---|---|---|---|---|---|---|---|
| base | 0.636 | 0.477 | 0.085 | 0.071 | 0.202 | 0.781 | 10.87 s | 0.920 | 0.822 |
| 2A (verifier SFT) | 0.654 | n/a | 0.103 | n/a | 0.209 | 0.787 | n/a | n/a | n/a |
| 2B EMA (GRPO) | 0.783 | 0.687 | 0.258 | 0.004 | 0.149 | 0.830 | 3.91 s | 0.948 | 0.882 |
| W3 Stage 1 (verified SFT + replay, EMA) | 0.741 | 0.633 | 0.043 | 0 | 0.109 | 0.876 | 1.24 s | 0.796 | 0.847 |
| W3 Stage 2 (Dr. GRPO on Stage 1, EMA) | 0.744 | 0.650 | 0.043 | 0 | 0.107 | 0.877 | 1.00 s | 0.808 | 0.845 |
| W3b Stage 1b (SFT, 1,600 replay rows, EMA) | 0.791 | 0.770 | 0.040 | 0 | 0.059 | 0.901 | 1.45 s | 0.916 | 0.843 |
| W3b round 1 (Dr. GRPO on Stage 1b, EMA) | 0.788 | 0.757 | 0.037 | 0 | 0.062 | 0.900 | 1.41 s | 0.932 | 0.833 |
| W3b round 2 (Dr. GRPO on round 1, EMA) | 0.765 | 0.737 | 0.034 | 0 | 0.085 | 0.908 | 1.40 s | 0.920 | 0.827 |

Wave 3 trains on 4,454 programmatically verified rows (every quote an exact, whitespace-normalized span of the
context, at least 40 characters; train splits only; HealthContradict excluded for lack of a clean split; the
evaluation's `definition_swapped` names held out) plus 900 self-distilled replay rows from GSM8K-train and
Tulu-3 persona prompts. LoRA r16/alpha32 on attention and Mamba `in_proj`, debiased Polyak EMA 0.995. Stage 2 is
one Dr. GRPO pass over 1,200 prompts x 8 samples with an exact-quote, Brier and selective-revision reward.

Wave 3 cuts fabricated quotes six-fold and latency four-fold against 2B but trails it on the 7-framing mean, and
misses its own targets (fabricated < 2%, ECE < 0.08, mean ≥ 0.82). A first Stage 2 run at lr 1e-5 with a bonus
for `Evidence: none` on undecidable items collapsed to abstaining (mean 0.569). Adapter, data and evals:
private `bobzhou0/nemotron-3.5-lightning-clinical-verifier-v3`; code `scripts/clinical_framing/verified_sft.py`,
`verifier_lora.py`, `verifier_grpo.py`. Trained and evaluated on one Colab RTX PRO 6000 (96 GB).

Wave 3b keeps the Wave 3 rows and writes the option binding definition-first. 40% of items gain a misaligned
training render that swaps the definitions or flips the polarity on training-only names. Replay grows to 1,600
rows: 650 from GSM8K-train, 650 from Tulu-3 and 300 from MMLU `auxiliary_train`. Each Dr. GRPO round samples
1,400 prompts x 8 on fresh train items and training-only framings, 200 of them GSM8K-train, with a KL penalty
of 0.015 and lr 5e-6 then 3.5e-6.

Round 1 is the W3b adapter, `w3b/` in the private repo at commit `70203cc0`. It beats 2B EMA on the 7-framing
mean, the worst framing, fabricated quotes, calibration, BSRA and latency. It trails 2B EMA on GSM8K, on IFEval
(0.833 against 0.882) and on think-off MMLU (0.758 against 0.768), so it is not the flagship. The RL rounds
moved nothing beyond seed noise at these learning rates, and round 2 lost 2 points of mean. The IFEval gap is
the base model's own long thinking on counting constraints: 57 of 490 replies run out of tokens, against 62
for the base and 28 for 2B EMA. A replay set filtered to short thinking did not change that (IFEval 0.825).

## How to reproduce

```bash
# Score a model (1x H200, about 9 minutes; metrics.json lands in /tmp/cf-eval/<name>):
MODEL=nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 MODEL_REVISION=a9904d24bcc1d289a1950fa9d2b978c47cf903b9 \
  <eval_command from competition/submission.yaml>
<eval_command from competition/submission.yaml>   # the submitted model

# Train on Modal (2x H200, about 22 minutes of wall time for both stages):
modal run scripts/clinical_framing/modal_app.py::download_model
python -m scripts.clinical_framing.sources.build --raw /tmp/cf-raw --out /tmp/cf-items
python -m scripts.clinical_framing.build --items /tmp/cf-items --raw /tmp/cf-raw --tokenizer <local Lightning tokenizer dir> --out /tmp/cf-data
modal run scripts/clinical_framing/modal_app.py::upload_data --data /tmp/cf-data
modal run scripts/clinical_framing/modal_app.py::train_sft --run sft-canonical
modal run scripts/clinical_framing/modal_app.py::rollouts --model sft-canonical --name sft
modal run scripts/clinical_framing/modal_app.py::train_grpo --run grpo-sft --groups sft --model sft-canonical
```

## What it builds on

- qiaojin/PubMedQA, UTAustin-AIHealth/MedHallu, ds4dh/HealthContradict, ai-systems/Task-2-SemEval-2024, cais/mmlu

## Limits

- Calibration does not improve. Stress ECE is 0.129 against 0.132 for the base and 0.063 for canonical SFT,
  and canonical ECE rises on HealthContradict and NLI4CT.
- HealthContradict accuracy moves little, from 0.771 to 0.789.
- Only letter-answer multiple choice with thinking off was evaluated. Free-form answers and thinking mode were
  not tested.
- One training seed.
- HealthContradict and NLI4CT ship no license file.
- Not for clinical use.

## Acknowledgment

- Rules read and accepted by: @bobzhou-source, 2026-12-11
