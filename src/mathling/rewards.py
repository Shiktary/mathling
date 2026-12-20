"""Reward functions for GRPO."""

import re

ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)

def extract_answer(text: str) -> str | None:
    """Return the content of the <answer> tag, or None if missing."""
    matches = ANSWER_RE.findall(text)
    return matches[-1].strip() if matches else None

def normalize_number(s: str) -> float | None:
    """Turn '1,000', '5.0', '-3' into a float; None if not a number."""
    cleaned = s.strip().replace(",", "")
    try:
        return float(cleaned)
    except ValueError:
        return None

def correctness_reward(completions, answer, **kwargs) -> list[float]:
    """1.0 if the extracted answer matches the ground truth, else 0.0."""
    rewards = []
    for completion, truth in zip(completions, answer):
        text = completion[0]["content"]
        predicted = normalize_number(extract_answer(text) or "")
        expected = normalize_number(truth)
        rewards.append(1.0 if predicted is not None and predicted == expected else 0.0)
    return rewards

def format_reward(completions, **kwargs) -> list[float]:
    """0.2 if the completion has exactly one well-formed <answer> tag."""
    rewards = []
    for completion in completions:
        text = completion[0]["content"]
        well_formed = (
            len(ANSWER_RE.findall(text)) == 1
            and text.count("<answer>") == 1
            and text.count("</answer>") == 1
        )
        rewards.append(0.2 if well_formed else 0.0)
    return rewards