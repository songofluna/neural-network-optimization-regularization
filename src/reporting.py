"""Export the epoch histories recorded in notebooks 02 and 04."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def save_history(histories, filename):
    """Save the four metrics at the precision printed by the training loop."""
    RESULTS_DIR.mkdir(exist_ok=True)
    frames = []
    for name, history in histories.items():
        frame = pd.DataFrame(history)
        frame.insert(0, "epoch", frame.index)
        frame.insert(0, "name", name)
        frames.append(frame)
    pd.concat(frames, ignore_index=True).to_csv(
        RESULTS_DIR / filename, index=False, float_format="%.4f"
    )


def plot_dev_loss(histories, filename, title):
    """Plot validation loss through the last observed epoch of each run."""
    RESULTS_DIR.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.4))
    colors = ["#34679A", "#BF5A22", "#127B65", "#81539A"]
    for i, (name, history) in enumerate(histories.items()):
        losses = history["dev_loss"]
        ax.plot(
            range(len(losses)), losses, color=colors[i % len(colors)],
            label=name, linewidth=2, marker="o", markersize=3.5,
        )

    ax.set_title(title, loc="left", pad=12, weight="bold")
    ax.set_ylabel("Dev cross-entropy")
    ax.set_xlabel("Epoch")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=False, loc="upper right")
    n = max(len(h["dev_loss"]) for h in histories.values())
    ax.set_xticks(range(0, n, 1 if n <= 10 else 2))
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / filename, dpi=160, bbox_inches="tight", facecolor="white")
    plt.show()
