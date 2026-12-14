# Submission

## Track

- Track: ft-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal, lovable
- Team lead: @bobzhou-source
- Branch of the public fork that holds the final code: ft-nemotron-bio-v3
- Adapter: `bobzhou0/nemotron-3.5-lightning-clinical-verifier-v3` at commit `13bef084`, path
  `w3c_clean/out_w3c_clean/adapter_ema`

## What it does

A LoRA that turns Nemotron 3.5 Lightning (30B total, 3B active) into a clinical evidence verifier. Given a
context and a claim, it quotes the context word for word, states the clinical truth, binds that truth to an
option by its definition rather than its name, and answers with a confidence. A reply takes 0.83 s on one
H200 and about 194 thinking tokens. The base model thinks for 3,402 tokens and took 10.87 s per reply on an
RTX PRO 6000, where adapters of the same reply format ran in 1.41 to 1.45 s (7.7x faster than the base).

On 300 held-out stress items per seed, each rendered under 7 option framings (reordered, polarity-flipped,
redefined, renamed; 2 never seen in training), mean over seeds 77, 78 and 79:

| | worst of 7 | mean of 7 | fabricated quotes | doom loops | BSRA | GSM8K | IFEval | MMLU (think off) |
|---|---|---|---|---|---|---|---|---|
| base | 0.477 | 0.636 | 0.085 | 0.071 | 0.781 | 0.920 | 0.822 | 0.767 |
| submitted | 0.767 | 0.790 | 0.047 | 0 | 0.900 | 0.928 | 0.847 | 0.757 |

BSRA is selective revision accuracy: the mean of commit accuracy when the context decides the item (0.809)
and abstain accuracy when the deciding context is removed (0.992).

## Full public test split

All 10,228 canonical-framing test rows, thinking on, temperature 0. Fabrication is the share of all items
whose quote is not an exact span of the context.

| set | n | accuracy | verbatim quote rate | fabricated |
|---|---|---|---|---|
| PubMedQA-L, context | 890 | 0.8483 | 0.973 | 0.0079 |
| PubMedQA-L, context ablated | 998 | 0.9419 | 0.059 | 0 |
| PubMedQA-L, combined | 1,888 | 0.8978 | 0.490 | 0.0037 |
| MedHallu hard | 1,000 | 0.9290 | 0.968 | 0.0100 |
| HealthContradict | 1,840 | 0.7832 | 0.969 | 0.0272 |
| NLI4CT premise | 5,500 | 0.7175 | 0.934 | 0.0656 |

No reply of the 10,228 was truncated or looped. The ablated PubMedQA rows test abstention: the correct answer
is the abstain option, so few replies quote. HealthContradict accuracy is 0.799 on YES-gold and 0.767 on
NO-gold items. The base model was not run on this full split.

## Method and ablation ladder

Stage 1b is verified SFT: 4,454 rows whose quotes are exact context spans, binding written definition-first,
40% of items given a misaligned training render on training-only names, plus 1,600 self-distilled replay
rows (GSM8K-train, Tulu-3, MMLU `auxiliary_train`). The RL stage starts from Stage 1b and runs one pass of
Dr. GRPO with a CISPO clipped policy gradient over 2,400 prompts x 8 samples and 200 GSM8K-train prompts. The
prompts come from five decontaminated sources, none above 25% and each balanced by class: medical
counterfactuals built from Atlantic-CC clinical abstracts (a results sentence rewritten, flipped or
ablated), MedHallu, NLI4CT, PubMedQA-artificial and SciFact. The reward orders four tiers (wrong and
fabricated, wrong, correct and fabricated, correct) and places a reply inside its tier by quote, calibration,
abstention and length; truncated or looping replies score lowest.

| step | mean of 7 | worst | fabricated | doom loops | BSRA | GSM8K | IFEval |
|---|---|---|---|---|---|---|---|
| base | 0.636 | 0.477 | 0.085 | 0.071 | 0.781 | 0.920 | 0.822 |
| cold GRPO from base (EMA) | 0.783 | 0.687 | 0.258 | 0.004 | 0.830 | 0.948 | 0.882 |
| Stage 1b verified SFT | 0.791 | 0.770 | 0.040 | 0 | 0.900 | 0.916 | 0.843 |
| RL round 1 on Stage 1b | 0.788 | 0.757 | 0.037 | 0 | 0.900 | 0.932 | 0.833 |
| RL round 2 | 0.765 | 0.737 | 0.034 | 0 | 0.908 | 0.920 | 0.827 |
| RL, five sources, KL 0.02 to base | 0.740 | 0.697 | 0.028 | 0.040 | 0.850 | 0.928 | 0.843 |
| RL, five sources, no base KL (submitted) | 0.790 | 0.767 | 0.047 | 0 | 0.900 | 0.928 | 0.847 |

Cold GRPO gains accuracy but fabricates a quarter of its quotes. Rounds 1 and 2 reused the NLI4CT training
pool, drifted toward SUPPORTED (predicted share 0.405 against a gold 0.247 after round 1) and sampled
instruction prompts that no verifier scored. The five-source pool removes both. A KL penalty to the base
model then pulls against the SFT reply format: 8.6% of stress replies truncate and 90.6% are well formed.
Anchoring only to the rollout policy keeps the Stage 1b format (0 truncations) and lifts IFEval to 0.847.

An earlier thinking-off line of this work (letter readout, LoRA SFT then offline GRPO in Halo on Modal) is in
`competition/results/` and the manifest notes.

## How to reproduce

```bash
# Score the submitted adapter (1x H200):
<run.command from competition/submission.yaml>
# Score the base: the eval_command with MODEL=nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
# Full public split: add --parts clinical --items-per-benchmark 10000
```

Training: `scripts/clinical_framing/rl_pool.py` builds the pool, then `verifier_grpo rollouts` and
`verifier_grpo train` as in `finetune.command`.

## Platforms used

- Modal: the thinking-off letter-answer line, LoRA SFT and offline GRPO on 2x H200 with Halo's hopper-1.3.1
  image, and the vLLM letter readout on 1x H200 (`scripts/clinical_framing/modal_app.py`).
- Lovable: hosts the interactive writeup and demo page.
- The thinking-on verifier stages ran on H200, RTX PRO 6000, and A100 GPUs.

## What it builds on

- qiaojin/PubMedQA, UTAustin-AIHealth/MedHallu, ds4dh/HealthContradict, ai-systems/Task-2-SemEval-2024,
  SciFact, Atlantic-CC, openai/gsm8k, allenai/tulu-3-sft-personas-instruction-following, cais/mmlu,
  google/IFEval

## Limits

- Stated confidence is 0.85 on 10,170 of 10,228 public-split replies. The low raw ECE (0.060) reflects a mean
  confidence near mean accuracy, not per-item uncertainty.
- NLI4CT is the weakest set: 0.718 accuracy and 6.6% fabricated quotes.
- MMLU with thinking off drops from 0.767 to 0.757.
- Latency is compared across GPUs (ours H200, base RTX PRO 6000).
- One training seed. HealthContradict and NLI4CT ship no license file. Not for clinical use.

## Acknowledgment

- Rules read and accepted by: @bobzhou-source, 2026-12-11
