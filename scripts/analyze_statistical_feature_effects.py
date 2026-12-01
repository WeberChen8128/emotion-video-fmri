"""Subject-level statistical factor effects on independent ROI trial GLM estimates.

Unlike nested encoding, this quantifies sample-level conditional associations and
in-sample variance reduction. No partial R2 is used as a significance test.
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
from _study import check_trial_targets, group_subsets, parser
from _trial_stats import small_ols
from emotion_fmri.roi import fdr_bh as bh
from emotion_fmri.va import load_settings, read_table, require_stage

EMOTION = ["valence", "arousal"]
VISUAL = ["brightness_mean", "contrast_rms_mean", "motion_mean", "flicker_mean"]
PREDICTORS = EMOTION + VISUAL


def save_table(output, table: pd.DataFrame, name: str) -> None:
    table.to_csv(output / name, sep="\t", index=False, float_format="%.12g")


def test(values: np.ndarray, n_subjects: int) -> dict:
    values = np.asarray(values, float)
    if len(values) != n_subjects or n_subjects < 3 or not np.isfinite(values).all():
        raise ValueError("Missing or invalid subject estimates")
    n = len(values)
    mean = float(values.mean())
    sd = float(values.std(ddof=1))
    if sd <= 0:
        if mean != 0:
            raise ValueError("Deterministic nonzero subject estimate with zero variance; t-test undefined")
        return dict(n_subjects=n, mean=0.0, sd=0.0, t=0.0, df=n - 1,
                    p_two_sided=1.0, ci_low=0.0, ci_high=0.0, cohens_dz=0.0)
    t, p = stats.ttest_1samp(values, 0)
    half = stats.t.ppf(.975, n - 1) * sd / np.sqrt(n)
    return dict(n_subjects=n, mean=mean, sd=sd, t=float(t), df=n - 1,
                p_two_sided=float(p), ci_low=mean - half, ci_high=mean + half,
                cohens_dz=mean / sd)


def fit(base: np.ndarray, predictor_data: dict[str, np.ndarray],
        columns: list[str], y: np.ndarray) -> tuple[dict[str, float], float, float]:
    x = np.column_stack([base, *[predictor_data[name] for name in columns]])
    beta, pivot_ratio = small_ols(x, y)
    residual = y - x @ beta
    sse = float((residual * residual).sum())
    if not np.isfinite(sse) or sse < 0:
        raise ValueError("Invalid SSE")
    return dict(zip(columns, beta[base.shape[1]:])), sse, pivot_ratio


def main() -> None:
    cli = parser(__doc__)
    cli.add_argument("--output", type=Path, help="Defaults to a sibling of the study output")
    args = cli.parse_args()
    cfg = load_settings(args.config)
    base = Path(cfg["paths"]["output"])
    output = args.output or base.parent / "statistical_feature_effects"
    meta = read_table(require_stage(cfg, "metadata") / "stimulus_metadata.tsv")
    target = read_table(
        require_stage(
            cfg,
            "anatomical_trial_targets",
            expected_details={"target_method": "subject_anatomical_LSA_PSC_v1"},
        )
        / "trial_betas.tsv"
    )
    roi_names = ["amygdala", "hippocampus", "anterior_cingulate", "insula", "pericalcarine", "fusiform"]
    n_subjects = check_trial_targets(cfg, target, roi_names)
    output.mkdir(exist_ok=True, parents=True)
    save = partial(save_table, output)
    # Descriptive second-stage GLM using a common stimulus-set scale across participants.
    scaling = []
    for name in PREDICTORS:
        values = meta[name].to_numpy(float)
        mean, sd = float(values.mean()), float(values.std(ddof=0))
        if not np.isfinite(values).all() or sd <= 1e-12:
            raise ValueError(f"Invalid predictor: {name}")
        meta[f"z_{name}"] = (values - mean) / sd
        scaling.append(dict(predictor=name, video_mean=mean, video_sd=sd, ddof=0))
    save(pd.DataFrame(scaling), "predictor_scaling.tsv")
    correlations = meta[PREDICTORS].corr().rename_axis("predictor").reset_index()
    save(correlations, "predictor_correlations.tsv")
    data = target.merge(meta, on="video_id", how="left", validate="many_to_one", indicator=True)
    if not data._merge.eq("both").all() or not np.isfinite(data.beta).all():
        raise ValueError("Trial predictor merge failed")
    effects, variance, diagnostics, shifts = [], [], [], []
    for (subject, roi), part in data.groupby(["subject", "roi"], sort=True):
        part = part.sort_values(["run", "video_id"])
        if part.video_id.duplicated().any() or part.run.nunique() < 3:
            raise ValueError(f"Bad subject trial layout: {subject}/{roi}")
        y = part.beta.to_numpy(float)
        run = pd.get_dummies(part.run, drop_first=True, dtype=float).to_numpy()
        base_mat = np.column_stack([np.ones(len(part)), run])
        predictors = {name: part[f"z_{name}"].to_numpy(float) for name in PREDICTORS}
        sst = float(sum(((p.beta - p.beta.mean()) ** 2).sum() for _, p in part.groupby("run")))
        if sst <= 1e-12:
            raise ValueError("Zero within-run response variance")
        b0, sse0, cond0 = fit(base_mat, predictors, [], y)
        be, ssee, conde = fit(base_mat, predictors, EMOTION, y)
        bv, ssev, condv = fit(base_mat, predictors, VISUAL, y)
        bj, ssej, condj = fit(base_mat, predictors, PREDICTORS, y)
        if abs(sse0 - sst) > 1e-8 * max(1, sst):
            raise ValueError("Run baseline SSE mismatch")
        if ssej > min(ssee, ssev) + 1e-8:
            raise ValueError("Nested regression increased SSE")
        model_sse = dict(run_only=sse0, emotion=ssee, visual=ssev, joint=ssej)
        for model, sse in model_sse.items():
            variance.append(dict(subject=subject, roi=roi, term=f"model_{model}_r2",
                                 value=1 - sse / sst, sse_full=sse, sse_reduced=np.nan, sst=sst))
        # Each feature competes with the other five for the same variance.
        # The full-versus-deleted fit measures unique in-sample association.
        reduced_fit = {name: fit(base_mat, predictors, [x for x in PREDICTORS if x != name], y)
                       for name in PREDICTORS}
        for name in PREDICTORS:
            reduced_coefficients, reduced_sse, _ = reduced_fit[name]
            if reduced_sse + 1e-8 < ssej:
                raise ValueError("Drop-one regression has lower SSE")
            partial_r2 = (reduced_sse - ssej) / reduced_sse if reduced_sse > 1e-12 else np.nan
            variance.append(dict(subject=subject, roi=roi, term=f"unique_partial_r2_{name}",
                                 value=partial_r2,
                                 sse_full=ssej, sse_reduced=reduced_sse, sst=sst))
            variance.append(dict(subject=subject, roi=roi, term=f"unique_semipartial_r2_{name}",
                                 value=(reduced_sse - ssej) / sst,
                                 sse_full=ssej, sse_reduced=reduced_sse, sst=sst))
            if name in VISUAL:
                for emotion_name in EMOTION:
                    shifts.append(dict(subject=subject, roi=roi, visual_feature=name,
                                       emotion_dimension=emotion_name,
                                       coefficient_shift=bj[emotion_name] - reduced_coefficients[emotion_name]))
        for name, sse_reduced in [("visual_block", ssee), ("emotion_block", ssev)]:
            block_partial = (sse_reduced - ssej) / sse_reduced if sse_reduced > 1e-12 else np.nan
            variance.append(dict(subject=subject, roi=roi, term=f"partial_r2_{name}",
                                 value=block_partial,
                                 sse_full=ssej, sse_reduced=sse_reduced, sst=sst))
        variance.append(dict(subject=subject, roi=roi, term="ideal_null_reference_visual_block_partial_r2",
                             value=len(VISUAL) / (len(part) - base_mat.shape[1] - len(EMOTION)),
                             sse_full=np.nan, sse_reduced=np.nan, sst=sst))
        for name in EMOTION:
            for label, value in [(f"{name}_emotion", be[name]),
                                 (f"{name}_joint", bj[name]),
                                 (f"{name}_joint_minus_emotion", bj[name] - be[name])]:
                effects.append(dict(subject=subject, roi=roi, effect=label, beta_psc_per_sd=value))
        for name in VISUAL:
            effects.append(dict(subject=subject, roi=roi, effect=f"{name}_joint",
                                beta_psc_per_sd=bj[name]))
        diagnostics.append(dict(subject=subject, roi=roi, n_trials=len(part), n_runs=part.run.nunique(),
                                n_regressors_joint=base_mat.shape[1] + len(PREDICTORS),
                                normal_eq_pivot_ratio_joint=condj))
    effect = pd.DataFrame(effects)
    subject_var = pd.DataFrame(variance)
    save(effect, "subject_coefficients.tsv")
    save(subject_var, "subject_variance.tsv")
    save(pd.DataFrame(diagnostics), "model_diagnostics.tsv")
    shift_subject = pd.DataFrame(shifts)
    save(shift_subject, "subject_feature_shifts.tsv")
    group_rows = []
    for (roi, label), part in effect.groupby(["roi", "effect"], sort=True):
        family = "visual_coefficients_24" if any(label.startswith(name) for name in VISUAL) else "emotion_coefficients_and_shifts_36"
        group_rows.append(dict(roi=roi, effect=label, family=family,
                               **test(part.beta_psc_per_sd.to_numpy(), n_subjects)))
    group = pd.DataFrame(group_rows)
    group["q_fdr"] = np.nan
    for _, sub in group.groupby("family"):
        group.loc[sub.index, "q_fdr"] = bh(sub.p_two_sided.to_numpy())
    save(group, "group_coefficients.tsv")
    shift_group = []
    for (roi, visual_feature, emotion_dimension), part in shift_subject.groupby(
            ["roi", "visual_feature", "emotion_dimension"], sort=True):
        shift_group.append(dict(roi=roi, visual_feature=visual_feature,
                                emotion_dimension=emotion_dimension,
                                **test(part.coefficient_shift.to_numpy(), n_subjects)))
    shift_group = pd.DataFrame(shift_group)
    shift_group["q_fdr_48"] = bh(shift_group.p_two_sided.to_numpy())
    save(shift_group, "group_feature_shifts.tsv")
    sensitivity = []
    for name, kept in group_subsets(cfg, sorted(effect.subject.unique())):
        subset = effect[effect.subject.isin(kept)]
        rows = []
        for (roi, label), part in subset.groupby(["roi", "effect"], sort=True):
            values = part.beta_psc_per_sd.to_numpy(float)
            sd_val = float(values.std(ddof=1))
            p = float(stats.ttest_1samp(values, 0)[1]) if sd_val > 0 else (1.0 if values.mean() == 0 else np.nan)
            family = "visual_coefficients_24" if any(label.startswith(f) for f in VISUAL) else "emotion_coefficients_and_shifts_36"
            rows.append(dict(cohort=name, roi=roi, effect=label, family=family,
                             n_subjects=len(values), mean=values.mean(), p_two_sided=p))
        frame = pd.DataFrame(rows)
        frame["q_fdr"] = np.nan
        for _, sub in frame.groupby("family"):
            frame.loc[sub.index, "q_fdr"] = bh(sub.p_two_sided.to_numpy())
        sensitivity.append(frame)
    save(pd.concat(sensitivity, ignore_index=True), "group_cohort_sensitivity.tsv")
    var_rows = []
    for (roi, term), part in subject_var.groupby(["roi", "term"], sort=True):
        values = part.value.to_numpy(float)
        finite_vals = values[np.isfinite(values)]
        if len(finite_vals):
            var_rows.append(dict(roi=roi, term=term, n_subjects=len(finite_vals), mean=finite_vals.mean(),
                                 median=np.median(finite_vals), min=finite_vals.min(), max=finite_vals.max()))
        else:
            var_rows.append(dict(roi=roi, term=term, n_subjects=0, mean=np.nan, median=np.nan, min=np.nan, max=np.nan))
    group_var = pd.DataFrame(var_rows)
    save(group_var, "group_variance_descriptive.tsv")

    print(f"Saved {len(group)} group coefficients to {output}")


if __name__ == "__main__":
    main()
