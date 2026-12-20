# mathling

Teaching a small language model to solve grade-school math with reinforcement
learning. mathling trains **Qwen2.5-0.5B-Instruct** on **GSM8K** using
**GRPO** (Group Relative Policy Optimization) with rewards that are checked
by code, not by humans. Everything runs on a single 8 GB laptop GPU.

## Results

Evaluated on the full GSM8K test set (1319 questions), greedy decoding,
max 512 new tokens, same prompt for both models.

| Model | Strict accuracy | Format rate | Lenient accuracy* |
|-------|-----------------|-------------|-------------------|
| Qwen2.5-0.5B-Instruct (base) | 20.1% | 60.3% | 34.4% |
| + GRPO (LoRA, 500 steps) | **46.8%** | **98.4%** | **46.9%** |

\*Strict accuracy requires the final answer inside `<answer></answer>` tags.
Lenient accuracy takes the number inside the tag if present, otherwise the
last number in the text. It is a rough, format-independent estimate.

About half of the strict-accuracy gain comes from learning the output format
(format rate 60% to 98%). The lenient metric suggests a real improvement of
roughly 12 points in problem solving, probably slightly overstated because the
base model's last-number extraction is noisy.

![Training curves](results/run1/curves.png)

Curves show per-step means (faint) and a moving average (solid). Correctness
and format rate rise steadily and flatten after about 400 steps. Mean
completion length grows slowly (about 157 to 203 tokens), so the model did not
collapse into short answers.

## Idea

Normally a model learns from examples of correct answers. Here it gets none.
For each question the model writes several different solutions, a small
program checks each final answer, and solutions that did better than the
group average are reinforced. This is called reinforcement learning with
verifiable rewards (RLVR), the same idea behind recent reasoning models,
scaled down to run on a laptop.

GSM8K fits well because every problem has one numeric answer, so correctness
can be verified automatically.

## How it works

1. **Prompt:** the model is asked to think step by step and put the final
   number inside `<answer></answer>` tags. The format reminder is repeated in
   the user message, because the small model largely ignored it in the system
   message alone.
2. **Sampling:** for every question the model generates a group of 8
   completions.
3. **Rewards** (summed, logged separately):
   - correctness: 1.0 if the number in the `<answer>` tag matches the ground
     truth (commas and trailing zeros are normalized, anything that is not a
     plain number counts as wrong)
   - format: 0.2 if the completion has exactly one well-formed
     `<answer></answer>` tag
4. **Update:** GRPO compares each completion with the rest of its group and
   increases the probability of the better ones. There is no separate value
   network.
5. **LoRA** keeps training small enough for a single GPU.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and, for training, a CUDA GPU.

```bash
git clone https://github.com/Shiktary/mathling.git
cd mathling
uv sync
uv run pytest
```

## Usage

```bash
# quick pipeline check (5 steps)
uv run python -m mathling.train --config configs/smoke.yaml

# full training (about 500 steps)
uv run python -m mathling.train --config configs/default.yaml

# evaluate the base model and the trained adapter on the full test set
uv run python -m mathling.evaluate --n 1319 --out results/base_eval_full.json
uv run python -m mathling.evaluate --adapter results/run1 --n 1319 \
    --out results/run1/eval_full.json

# plot training curves
uv run python -m mathling.plot --log results/run1/log_history.json \
    --out results/run1/curves.png --window 10
```

## Training setup

| Item | Value |
|------|-------|
| Base model | Qwen/Qwen2.5-0.5B-Instruct |
| Method | GRPO (TRL `GRPOTrainer`) with LoRA |
| LoRA | r=16, alpha=32, dropout 0.05, q/k/v/o projections |
| Group size | 8 completions per prompt |
| Batch | 8 per device x 4 accumulation = 32 completions (4 prompts) per step |
| Max completion length | 512 tokens |
| Learning rate | 2e-5 |
| Steps | 500 |
| Precision / seed | bf16 / 42 |
| KL penalty | not used (TRL default; no `kl` metric was logged) |
| Hardware | RTX 4060 Laptop GPU, 8 GB |
| Peak VRAM | about 3.7 GB (measured on a 20-step run with the same settings) |
| Training time | about 97 minutes |

## Notes from the experiments

- **Prompt wording mattered.** With the instruction only in the system
  message, the base model used the answer tag in 15.6% of 32 test questions
  (0% strict accuracy). Repeating the format reminder in the user message
  raised it to 53.1% (12.5% strict accuracy) on the same questions. Small
  sample, but the format difference is large.
- **Reward hacking check.** A format reward can encourage skipping the
  reasoning and writing a bare tag. Inspecting tagged base completions showed
  they contained reasoning, and completion length did not shrink during
  training.
- **Base model is capable but ignores the format.** Many correct solutions
  ended with `\boxed{...}` or plain text and earned no reward. This gave GRPO
  a useful signal from the start.

## Project structure

```
src/mathling/
  data.py       GSM8K loading, prompt building, ground-truth extraction
  rewards.py    correctness and format rewards
  train.py      GRPO training (TRL + LoRA)
  evaluate.py   base vs trained evaluation (strict, format, lenient)
  plot.py       training curves
configs/        smoke and full-run settings
tests/          unit tests for data handling and rewards
results/        evaluation JSONs, training log, curves, LoRA adapter
```

## Limitations

- Single training run and single seed; no confidence intervals across seeds.
- The prompt wording was chosen after looking at 32 test questions, a small
  leak whose effect is likely negligible but not zero.
- Lenient accuracy is a heuristic, not a verified grader.
- The answer parser is strict: units, currency symbols or LaTeX inside the tag
  count as wrong.
- Only GSM8K was evaluated; no claim about other tasks or models.

## References

- Shao et al., *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in
  Open Language Models* (introduces GRPO), 2024
- Cobbe et al., *Training Verifiers to Solve Math Word Problems* (GSM8K), 2021
- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, 2021
- Qwen Team, *Qwen2.5 Technical Report*, 2024
- [TRL documentation](https://huggingface.co/docs/trl)

## License

MIT