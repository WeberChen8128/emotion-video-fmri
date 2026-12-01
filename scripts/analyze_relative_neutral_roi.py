"""Exploratory rating-defined video contrasts using runwise anatomical ROI LSA GLMs.

The stimulus rule is determined exclusively by external ratings, before reading any
brain estimates. Both separate model estimates and their within-participant paired
differences (visual-adjusted minus unadjusted) are tested at the group level.
"""
from __future__ import annotations

import os
for thread_variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(thread_variable, "1")

from functools import partial
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from _study import check_trial_targets, parser
from _trial_stats import small_ols
from emotion_fmri.roi import fdr_bh as bh
from emotion_fmri.va import load_settings, read_table, require_stage

FEATURES = ["brightness_mean", "contrast_rms_mean", "motion_mean", "flicker_mean"]
ROIS = ["amygdala", "anterior_cingulate", "fusiform", "hippocampus", "insula", "pericalcarine"]


def save_table(output, frame: pd.DataFrame, name: str) -> None:
    frame.to_csv(output / name, sep="\t", index=False, float_format="%.12g")


def group_test(values: np.ndarray, n_subjects: int) -> dict:
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n != n_subjects or n < 3 or not np.isfinite(values).all():
        raise ValueError(f"Unexpected group input: n={n}")
    mean = float(values.mean())
    sd = float(values.std(ddof=1))
    if sd <= 0:
        if mean != 0:
            raise ValueError("Deterministic nonzero group contrast with zero variance; t-test undefined")
        return dict(n_subjects=n, mean_psc=0.0, sd_psc=0.0, t=0.0, df=n - 1,
                    p_two_sided=1.0, ci_low=0.0, ci_high=0.0, cohens_dz=0.0)
    se = sd / np.sqrt(n)
    t, p = stats.ttest_1samp(values, 0)
    half = stats.t.ppf(.975, n - 1) * se
    return dict(n_subjects=n, mean_psc=mean, sd_psc=sd, t=float(t), df=n - 1,
                p_two_sided=float(p), ci_low=mean - half, ci_high=mean + half,
                cohens_dz=mean / sd)


def subject_glm(part: pd.DataFrame, adjusted: bool) -> tuple[float, float]:
    """Second-stage OLS on independent LSA estimates, with run fixed effects."""
    condition = part.condition.eq("high_arousal").to_numpy(dtype=float)
    run_codes = pd.Categorical(part.run).codes
    run_dummies = np.column_stack([(run_codes == j).astype(float)
                                   for j in range(1, len(np.unique(run_codes)))])
    columns = [np.ones(len(part)), condition, run_dummies]
    if adjusted:
        visual = part[FEATURES].to_numpy(dtype=float)
        sd = visual.std(axis=0)
        if (sd <= 1e-12).any():
            raise ValueError("Constant visual covariate in subject subset")
        columns.append((visual - visual.mean(axis=0)) / sd)
    x = np.column_stack(columns)
    b, pivot_ratio = small_ols(x, part.beta.to_numpy(dtype=float))
    return float(b[1]), float(pivot_ratio)


def main() -> None:
    cli = parser(__doc__)
    cli.add_argument("--output", type=Path, help="Defaults to a sibling of the study output")
    args = cli.parse_args()
    cfg = load_settings(args.config)
    base = Path(cfg["paths"]["output"])
    output = args.output or base.parent / "relative_neutral"
    meta = read_table(require_stage(cfg, "metadata") / "stimulus_metadata.tsv")
    targets = read_table(
        require_stage(
            cfg,
            "anatomical_trial_targets",
            expected_details={"target_method": "subject_anatomical_LSA_PSC_v1"},
        )
        / "trial_betas.tsv"
    )
    n_subjects = check_trial_targets(cfg, targets, ROIS)
    output.mkdir(parents=True, exist_ok=True)
    save = partial(save_table, output)
    if meta.video_id.duplicated().any():
        raise ValueError("Expected distinct rated videos")
    if set(targets.roi) != set(ROIS) or targets.duplicated(["subject", "run", "video_id", "roi"]).any():
        raise ValueError("Unexpected ROI target keys")
    if targets.groupby(["subject", "run", "video_id"]).roi.nunique().ne(6).any():
        raise ValueError("Trial missing ROI target")

    # Uses within-set quartiles as an exploratory relative classification conditional
    # on this stimulus pool rather than a universal neutrality cutoff.
    q1, q3 = meta.arousal.quantile([.25, .75]).tolist()
    meta["relative_neutral"] = (meta.valence.sub(5).abs() <= 1) & (meta.arousal <= q1)
    meta["high_arousal"] = meta.arousal >= q3
    meta["negative_high_arousal"] = meta.high_arousal & (meta.valence <= 4)
    if (meta.relative_neutral & meta.high_arousal).any():
        raise ValueError("Overlapping categories")
    save(meta, "stimulus_classification.tsv")

    rating_files = sorted(Path(cfg["paths"]["ratings"]).glob("*_ratings_clean.csv"))
    if rating_files:
        original = pd.read_csv(rating_files[0], dtype={"video_no": str})
        if "video_type" in original:
            labeled = meta.merge(original[["video_no", "video_type"]], left_on="video_id",
                                 right_on="video_no", validate="one_to_one")
            by_type = labeled.groupby("video_type")[["valence", "arousal"]].agg(["count", "mean", "std"])
            by_type.columns = ["_".join(name) for name in by_type.columns]
            save(by_type.reset_index(), "original_type_rating_audit.tsv")

    data = targets.merge(meta, on="video_id", how="left", validate="many_to_one", indicator=True)
    if not data._merge.eq("both").all() or not np.isfinite(data.beta).all():
        raise ValueError("Invalid merge or response values")
    results = []
    counts = []
    for comparison, emotional_col in [("high_arousal_vs_relative_neutral", "high_arousal"),
                                       ("negative_high_arousal_vs_relative_neutral", "negative_high_arousal")]:
        selected = data[data.relative_neutral | data[emotional_col]].copy()
        selected["condition"] = np.where(selected[emotional_col], "high_arousal", "relative_neutral")
        for (subject, roi), part in selected.groupby(["subject", "roi"], sort=True):
            for run, run_part in part.groupby("run"):
                n_emotional = int(run_part.condition.eq("high_arousal").sum())
                n_neutral = int(run_part.condition.eq("relative_neutral").sum())
                if min(n_emotional, n_neutral) < 1:
                    raise ValueError(f"Empty within-run comparison: {subject}/{run}/{roi}")
                counts.append(dict(comparison=comparison, subject=subject, run=run, roi=roi,
                                   n_high_arousal=n_emotional, n_relative_neutral=n_neutral,
                                   mean_difference_psc=(run_part.loc[run_part.condition.eq("high_arousal"), "beta"].mean()
                                                        - run_part.loc[run_part.condition.eq("relative_neutral"), "beta"].mean())))
            unadjusted_coef, unadjusted_pivot = subject_glm(part, False)
            adjusted_coef, adjusted_pivot = subject_glm(part, True)
            for model, coefficient, pivot_ratio in [
                ("run_adjusted", unadjusted_coef, unadjusted_pivot),
                ("run_and_visual_adjusted", adjusted_coef, adjusted_pivot),
                ("run_and_visual_adjusted_minus_run_adjusted", adjusted_coef - unadjusted_coef, max(unadjusted_pivot, adjusted_pivot)),
            ]:
                results.append(dict(comparison=comparison, model=model, subject=subject, roi=roi,
                                    contrast_psc=coefficient, normal_eq_pivot_ratio=pivot_ratio,
                                    n_trials=len(part), n_runs=part.run.nunique()))
    subjects = pd.DataFrame(results)
    run_table = pd.DataFrame(counts)
    save(subjects, "subject_roi_contrasts.tsv")
    save(run_table, "run_roi_descriptives.tsv")
    groups = []
    for (comparison, model, roi), part in subjects.groupby(["comparison", "model", "roi"], sort=True):
        groups.append(dict(comparison=comparison, model=model, roi=roi,
                           **group_test(part.contrast_psc.to_numpy(), n_subjects)))
    group = pd.DataFrame(groups)
    group["q_bh_36"] = bh(group.p_two_sided.to_numpy())
    save(group, "group_roi_effects.tsv")

    balance = []
    for comparison, flag in [("high_arousal_vs_relative_neutral", "high_arousal"),
                             ("negative_high_arousal_vs_relative_neutral", "negative_high_arousal")]:
        a, b = meta[meta[flag]], meta[meta.relative_neutral]
        for variable in ["valence", "arousal", *FEATURES]:
            mean_a, mean_b = a[variable].mean(), b[variable].mean()
            if len(a) >= 2 and len(b) >= 2:
                pooled_sd = float(np.sqrt((a[variable].var(ddof=1) + b[variable].var(ddof=1)) / 2))
            else:
                pooled_sd = np.nan
            smd = (mean_a - mean_b) / pooled_sd if np.isfinite(pooled_sd) and pooled_sd > 0 else np.nan
            balance.append(dict(comparison=comparison, variable=variable, n_high=len(a), n_relative_neutral=len(b),
                                mean_high=mean_a, mean_neutral=mean_b,
                                standardized_mean_difference=smd))
    save(pd.DataFrame(balance), "stimulus_balance.tsv")

    print(f"Saved {len(group)} group contrasts to {output}")


if __name__ == "__main__":
    main()
