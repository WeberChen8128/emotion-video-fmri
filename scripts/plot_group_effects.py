"""Draw paired model differences from a locally supplied group summary table."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REGIONS = {
    "amygdala": "Amygdala",
    "anterior_cingulate": "Anterior cingulate",
    "fusiform": "Fusiform",
    "hippocampus": "Hippocampus",
    "insula": "Insula",
    "pericalcarine": "Pericalcarine",
}


def plot(table: Path, output: Path) -> None:
    """Plot the CI of the within-person difference directly from its own model row."""
    summary = pd.read_csv(table, sep="\t")
    fig, axis = plt.subplots(figsize=(8.0, 4.8), layout="constrained")
    positions = np.arange(len(REGIONS))
    for dimension, label, offset, color in [
        ("valence", "Valence", -0.16, "#10635d"),
        ("arousal", "Arousal", 0.16, "#a04124"),
    ]:
        # Marginal CIs for the two models cannot be subtracted to form a paired CI.
        effect = f"{dimension}_joint_minus_emotion"
        rows = summary.loc[summary.effect.eq(effect)].set_index("roi").loc[list(REGIONS)]
        errors = np.stack([rows["mean"] - rows.ci_low, rows.ci_high - rows["mean"]])
        axis.errorbar(rows["mean"], positions + offset, xerr=errors, fmt="o",
                      label=label, color=color, capsize=3, markersize=5)
    axis.axvline(0, color="#737373", linestyle="--", linewidth=1)
    axis.set_yticks(positions, REGIONS.values())
    axis.invert_yaxis()
    axis.set_xlabel("Adjusted - unadjusted slope (percent-scaled BOLD per rating point)")
    axis.set_title("Visual adjustment in the simultaneous V + A model", loc="left")
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=170, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, required=True, help="Local simultaneous-model group TSV")
    parser.add_argument("--output", type=Path, default=Path("outputs/paired_changes.png"))
    args = parser.parse_args()
    plot(args.table, args.output)
