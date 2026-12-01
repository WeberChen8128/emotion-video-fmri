"""Simulate a paired visual-adjustment analysis using the study's ROI GLM code."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import lfilter

from emotion_fmri.va import model_events
from emotion_fmri.va_imaging import make_design
from emotion_fmri.va_single_emotion import fit_coefficients, single_designs, test_effect
from emotion_fmri.va_stability import fdr

VISUALS = ["brightness_mean", "contrast_rms_mean", "motion_mean", "flicker_mean"]
N_RUNS, N_TRIALS, N_PARTICIPANTS = 4, 20, 12
TR = 2.0
N_SCANS = 145
SETTINGS = {
    "features": {"groups": {"visual": VISUALS}},
    "glm": {"valence_quadratic": False, "slice_time_ref": 0.5,
            "hrf_model": "spm", "drift_model": "cosine", "high_pass": 0.01,
            "min_residual_df": 30},
}


def simulate_design(run, rng):
    """Use fixed simulated movies across people; vary movies between runs."""
    activation = rng.normal(size=N_TRIALS)
    arousal = np.clip(5 + activation, 1, 9)
    valence = np.clip(5 - 0.7 * activation + rng.normal(0, 0.6, N_TRIALS), 1, 9)
    trials = pd.DataFrame({
        "video_id": [f"movie-{run:02}-{i:02}" for i in range(N_TRIALS)],
        "onset": 4.0 + np.arange(N_TRIALS) * 13.0,
        "duration": 8.0,
        "arousal": arousal, "valence": valence,
        "brightness_mean": rng.normal(size=N_TRIALS),
        "contrast_rms_mean": rng.normal(size=N_TRIALS),
        "motion_mean": 0.75 * activation + rng.normal(0, 0.55, N_TRIALS),
        "flicker_mean": rng.normal(size=N_TRIALS),
    })
    # Both fits see identical eight-second boxcars, HRF, timing and nuisance terms.
    nuisance = pd.DataFrame({"motion_nuisance": rng.normal(size=N_SCANS)})
    base = {}
    for model in ["emotion", "joint"]:
        events, _ = model_events(trials, SETTINGS, controlled=model == "joint")
        base[model] = make_design(events, nuisance, N_SCANS, TR, SETTINGS)
    return trials, base["joint"], single_designs(base, SETTINGS, VISUALS)


def simulate(seed):
    rng = np.random.default_rng(seed)
    records, events = [], []
    # The simulated ROI responds to both arousal and visual motion. Their positive
    # correlation makes omitted-variable effects observable in the unadjusted fit.
    arousal_weights = rng.normal(0.10, 0.025, N_PARTICIPANTS)
    motion_weights = rng.normal(0.15, 0.035, N_PARTICIPANTS)
    for run in range(1, N_RUNS + 1):
        trials, full, designs = simulate_design(run, rng)
        events.append(trials.assign(run=run))
        for i in range(N_PARTICIPANTS):
            innovations = rng.normal(0, 0.16, N_SCANS)
            noise = lfilter([1.0], [1.0, -0.35], innovations)
            # Simulate directly on a percent-scaled BOLD scale for one fictional ROI.
            signal = (0.30 * full.video + arousal_weights[i] * full.arousal
                      + motion_weights[i] * full.motion_mean
                      + 0.04 * full.motion_nuisance + noise)
            for (dimension, model), design in designs.items():
                betas = fit_coefficients(signal.to_numpy()[:, None], design, "ar1")
                # GLM inputs use run-standardized ratings. Undo this scaling before
                # averaging runs with different rating distributions.
                slope = betas[design.columns.get_loc(dimension), 0] / trials[dimension].std(ddof=0)
                records.append((i + 1, run, dimension, model, slope))
    coefficients = pd.DataFrame(records, columns=["participant", "run", "dimension", "model", "slope"])
    return pd.concat(events, ignore_index=True), coefficients


def summarize(coefficients):
    slopes = coefficients.groupby(["participant", "dimension", "model"]).slope.mean().unstack("model")
    # Pair the two models within participant. Every participant now contributes one
    # difference per dimension, independent of the number of runs and trials.
    slopes["joint_minus_emotion"] = slopes.joint - slopes.emotion
    rows = []
    for dimension, data in slopes.groupby(level="dimension"):
        for effect in ["emotion", "joint", "joint_minus_emotion"]:
            rows.append({"dimension": dimension, "effect": effect,
                         **test_effect(data[effect].to_numpy())})
    group = pd.DataFrame(rows)
    group["q_bh_6"] = fdr(group.p_two_sided.to_numpy())
    return slopes.reset_index(), group


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/synthetic"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    events, coefficients = simulate(args.seed)
    slopes, group = summarize(coefficients)
    for name, frame in [("events", events), ("run_slopes", coefficients),
                        ("participant_slopes", slopes), ("group_effects", group)]:
        frame.to_csv(args.output / f"{name}.tsv", sep="\t", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(7, 4), sharey=True, layout="constrained")
    for ax, (dimension, data) in zip(axes, slopes.groupby("dimension")):
        ax.plot([0, 1], data[["emotion", "joint"]].to_numpy().T, color="#587d86", alpha=0.55)
        ax.set_xticks([0, 1], ["Unadjusted", "Adjusted"])
        ax.set_title(dimension.capitalize())
    axes[0].set_ylabel("ROI slope per rating point")
    fig.suptitle("Synthetic example · paired participant estimates")
    fig.savefig(args.output / "synthetic_pairs.png", dpi=150)
    plt.close(fig)
    print(group[["dimension", "effect", "mean", "q_bh_6"]].to_string(index=False))
    print(f"Synthetic tables and plot: {args.output.resolve()}")


if __name__ == "__main__":
    main()
