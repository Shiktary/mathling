"""GRPO training entry point."""

import argparse
import yaml
import json
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer
from mathling.data import load_gsm8k
from mathling.rewards import correctness_reward, format_reward

def load_config(path: str) -> dict:
    """Read a YAML config file."""
    with open(path) as f:
        return yaml.safe_load(f)

def build_lora_config(cfg: dict) -> LoraConfig:
    """Create the peft LoraConfig from cfg['lora']."""
    lora = cfg["lora"]
    return LoraConfig(
        r=lora["r"],
        lora_alpha=lora["alpha"],
        lora_dropout=lora["dropout"],
        target_modules=lora["target_modules"],
        task_type="CAUSAL_LM"
    )

def build_grpo_config(cfg: dict) -> GRPOConfig:
    """Create the TRL GRPOConfig from cfg['grpo']."""
    return GRPOConfig(
        output_dir=cfg["output_dir"],
        seed=cfg["seed"],
        **cfg["grpo"],
    )

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    dataset = load_gsm8k("train", max_samples=cfg.get("max_samples"))
    print(dataset)

    grpo_config = build_grpo_config(cfg)
    lora_config = build_lora_config(cfg)

    trainer = GRPOTrainer(
        model=cfg["model_name"],
        reward_funcs=[correctness_reward, format_reward],
        args=grpo_config,
        train_dataset=dataset,
        peft_config=lora_config,
    )
    trainer.train()
    trainer.save_model(cfg["output_dir"])

    with open(f"{cfg['output_dir']}/log_history.json", "w") as f:
        json.dump(trainer.state.log_history, f, indent=2)

if __name__ == "__main__":
    main()