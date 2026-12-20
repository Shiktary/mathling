# mathling

Teaching a small language model to do grade-school math with reinforcement
learning. mathling trains **Qwen2.5-0.5B-Instruct** on **GSM8K** using
**GRPO** (Group Relative Policy Optimization) with rewards that are checked
by code, not by humans.

> Status: work in progress. Data pipeline is done; rewards, training and
> evaluation are being built step by step.

## Idea

Normally a model learns from examples of correct answers. Here it doesn't
get any. For each question, the model writes several different solutions,
a small program checks each final answer, and solutions that did better than
the group average are reinforced. This is called RL with verifiable rewards,
and it is the same idea behind recent reasoning models, scaled down so it
runs on a single GPU.

Why GSM8K: every problem has one numeric answer, so correctness can be
verified automatically.

## How it works

1. **Prompt:** the model is asked to think step by step and put the final
   number inside `<answer></answer>` tags.
2. **Sampling:** for each question, the model generates a group of completions.
3. **Rewards:**
   - correctness: 1.0 if the number in `<answer>` matches the ground truth
   - format: 0.2 if there is exactly one well-formed `<answer>` tag
4. **Update:** GRPO compares each completion to its group and increases the
   probability of the better ones (no separate value network).
5. **LoRA** keeps training light enough for a single GPU.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and, for full training, a CUDA GPU.

```bash
git clone https://github.com/Shiktary/mathling.git
cd mathling
uv sync
uv run pytest
```

## Usage

```bash
# quick pipeline check (tiny run)
uv run python -m mathling.train --config configs/smoke.yaml

# full training
uv run python -m mathling.train --config configs/default.yaml

# compare base vs trained model
uv run python -m mathling.evaluate
```

(Commands become available as the phases are completed.)

## Project structure

```
src/mathling/
  data.py       GSM8K loading, prompt building, ground-truth extraction
  rewards.py    correctness and format rewards
  train.py      GRPO training (TRL + LoRA)
  evaluate.py   base vs trained evaluation
  plot.py       training curves
configs/        smoke and full-run settings
tests/          unit tests
results/        metrics, plots, sample generations
```

## Results

| Model | Accuracy (GSM8K test) | Format compliance | Samples |
|-------|----------------------|-------------------|---------|
| Base  | TBD | TBD | TBD |
| Trained | TBD | TBD | TBD |

Training curves: TBD

Hardware and training time: TBD

Results will only be filled in from actual runs.

## Limitations

- Small model and small compute budget; results won't match large reasoning models.
- Single seed; no confidence intervals yet.
- Evaluated on GSM8K only, so generalization to other math or reasoning tasks is untested.

## References

- Shao et al., *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models* (GRPO), 2024
- Cobbe et al., *Training Verifiers to Solve Math Word Problems* (GSM8K), 2021
- [TRL documentation](https://huggingface.co/docs/trl)

## License

MIT