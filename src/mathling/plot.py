"""Plot training curves from log_history.json."""

import argparse
import json

import matplotlib.pyplot as plt


def load_series(path: str, key: str) -> list[float]:
    """Values of `key` from every log entry that has it."""
    with open(path) as f:
        history = json.load(f)
    return [e[key] for e in history if key in e]

def moving_average(values: list[float], window: int) -> list[float]:
    """Smooth a series with a trailing moving average."""
    smoothed = []
    for i in range(len(values)):
        chunk = values[max(0, i - window + 1) : i + 1]
        smoothed.append(sum(chunk) / len(chunk))
    return smoothed


def plot_training(log_path: str, out_path: str, window: int = 10) -> None:
    """Draw reward and completion-length curves and save a PNG."""
    with open(log_path) as f:
        history = json.load(f)
    rows = [e for e in history if "rewards/correctness_reward/mean" in e]

    steps = [e["step"] for e in rows]
    correct = [e["rewards/correctness_reward/mean"] for e in rows]
    fmt = [e["rewards/format_reward/mean"] / 0.2 for e in rows]  # 0.2 = format reward weight
    length = [e["completions/mean_length"] for e in rows]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 7), sharex=True)

    ax1.plot(steps, correct, color="tab:blue", alpha=0.25)
    ax1.plot(steps, moving_average(correct, window), color="tab:blue", label="correctness")
    ax1.plot(steps, fmt, color="tab:orange", alpha=0.25)
    ax1.plot(steps, moving_average(fmt, window), color="tab:orange", label="format rate")
    ax1.set_ylabel("mean reward / rate")
    ax1.set_title("GRPO training on GSM8K")
    ax1.legend()

    ax2.plot(steps, length, color="tab:green", alpha=0.25)
    ax2.plot(steps, moving_average(length, window), color="tab:green")
    ax2.set_ylabel("mean completion length (tokens)")
    ax2.set_xlabel("training step")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--window", type=int, default=10)
    args = parser.parse_args()
    plot_training(args.log, args.out, args.window)


if __name__ == "__main__":
    main()