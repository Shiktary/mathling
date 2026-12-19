"""GSM8K loading and prompt construction."""

from datasets import load_dataset, Dataset

SYSTEM_PROMPT = (
    "Solve the math problem. Think step by step, then give the final "
    "numeric answer inside <answer></answer> tags, e.g. <answer>42</answer>."
)

def extract_ground_truth(answer_text: str) -> str:
    """Pull the final number out of a GSM8K solution (the part after '####')."""
    final = answer_text.split("####")[-1]
    return final.strip().replace(",", "")

def build_prompt(question: str) -> list[dict]:
    """Turn a question into chat messages (system + user)."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

def load_gsm8k(split: str, max_samples: int | None = None) -> Dataset:
    """Load GSM8K and add 'prompt' and 'answer' columns."""
    dataset = load_dataset("openai/gsm8k", "main", split=split)
    if max_samples is not None:
        dataset = dataset.select(range(min(max_samples, len(dataset))))

    def _format(example):
        return {
            "prompt": build_prompt(example["question"]),
            "answer": extract_ground_truth(example["answer"]),
        }

    dataset = dataset.map(_format, remove_columns=["question"])

    return dataset