"""Evaluate the base model vs a trained LoRA adapter on GSM8K test."""

import json
import argparse
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from mathling.data import load_gsm8k
from mathling.rewards import format_reward, correctness_reward, extract_answer, normalize_number
import re

def load_model(model_name: str, adapter_dir: str | None = None):
    """Return (model, tokenizer); attach LoRA adapter if given."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.padding_side = "left"
    
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16).to("cuda")

    if adapter_dir is not None:
        model = PeftModel.from_pretrained(model, adapter_dir)
    
    model.eval()
    return model, tokenizer

def generate(model, tokenizer, prompts: list, max_new_tokens: int) -> list[str]:
    """Greedy-decode a batch of chat prompts, return the completions."""
    texts = [
        tokenizer.apply_chat_template(p, tokenize=False, add_generation_prompt=True) for p in prompts
    ]
    
    inputs = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)
    
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    
    new_tokens = output[:, inputs["input_ids"].shape[1]:]
    return tokenizer.batch_decode(new_tokens, skip_special_tokens=True)

def lenient_correct(text: str, truth: str) -> bool:
    source = extract_answer(text) or text
    nums = re.findall(r"-?\d[\d,]*\.?\d*", source)
    if not nums:
        return False
    return normalize_number(nums[-1].rstrip(".,")) == normalize_number(truth)

def evaluate(model_name, adapter_dir, n_samples, max_new_tokens, batch_size=16) -> dict:
    """Run the model on GSM8K test, return accuracy and format rate."""
    model, tokenizer = load_model(model_name, adapter_dir)
    data = load_gsm8k("test", max_samples=n_samples)

    completions = []
    for i in range(0, len(data), batch_size):
        batch_prompts = data[i:i+batch_size]["prompt"]
        completions += generate(model, tokenizer, batch_prompts, max_new_tokens)

    wrapped = [[{"role": "assistant", "content": c}] for c in completions]
    correct = correctness_reward(wrapped, answer=data["answer"])
    fmt = format_reward(wrapped)

    n = len(data)
    lenient = sum(
        lenient_correct(c, a) for c, a in zip(completions, data["answer"])
    ) / n
    return {
        "n_samples": n,
        "accuracy": sum(correct) / n,
        "format_rate": sum(r > 0 for r in fmt) / n,
        "completions": completions,
        "lenient_accuracy": lenient
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    result = evaluate(args.model, args.adapter, args.n, args.max_new_tokens)
    summary = {k: v for k, v in result.items() if k != "completions"}
    summary.update(
        model=args.model, adapter=args.adapter, max_new_tokens=args.max_new_tokens
    )
    payload = {"summary": summary, "examples": result["completions"][:10]}
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)
    print(summary)

if __name__ == "__main__":
    main()