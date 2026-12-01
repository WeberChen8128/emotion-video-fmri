"""Direct runwise ROI BOLD GLM for valence/arousal and visual coefficients.

Uses the same 8-second events, nuisance design, smoothing and AR(1) settings as
the first-level voxel GLM, fits each subject's ROI mean PSC series, rescales
run-standardized coefficients by each run's stimulus SD to percent BOLD per raw
predictor unit, and averages runs with equal weight within each participant.
"""
from __future__ import annotations

import os
for thread_variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(thread_variable, "4")

import gc
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from nilearn.glm.first_level import run_glm
from nilearn.maskers import NiftiMasker
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from _study import parser
from emotion_fmri.va import digest, load_settings, require_stage, signature
from emotion_fmri.va_imaging import discover, load_subject
from emotion_fmri.roi import fdr_bh as bh


PREDICTORS = ["valence", "arousal", "brightness_mean", "contrast_rms_mean", "motion_mean", "flicker_mean"]


def save(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, sep="\t", index=False, float_format="%.12g")


def group_test(values: np.ndarray, n_subjects: int) -> dict:
    values = np.asarray(values, float)
    if len(values) != n_subjects or n_subjects < 3 or not np.isfinite(values).all():
        raise ValueError("Missing or invalid participant effects")
    mean = float(values.mean())
    sd = float(values.std(ddof=1))
    if sd <= 0:
        if mean != 0:
            raise ValueError("Deterministic nonzero participant effect with zero variance; t-test undefined")
        return dict(n_subjects=n_subjects, mean=0.0, ci_low=0.0, ci_high=0.0,
                    sd=0.0, t=0.0, df=n_subjects - 1, p_two_sided=1.0, cohens_dz=0.0)
    t, p = stats.ttest_1samp(values, 0)
    half = stats.t.ppf(.975, n_subjects - 1) * sd / np.sqrt(n_subjects)
    return dict(n_subjects=n_subjects, mean=mean, ci_low=mean - half, ci_high=mean + half,
                sd=sd, t=float(t), df=n_subjects - 1, p_two_sided=float(p), cohens_dz=mean / sd)


def main() -> None:
    cli = parser(__doc__)
    cli.add_argument("--output", type=Path, help="Defaults to direct_roi_glm beside the study output")
    args = cli.parse_args()
    cfg = load_settings(args.config)
    base = Path(cfg["paths"]["output"])
    output = args.output or base.parent / "direct_roi_glm"
    checkpoint = output / "run_checkpoints"
    require_stage(cfg, "events")
    first = require_stage(cfg, "first_level")
    runs = discover(cfg)
    subjects = sorted({run["subject"] for run in runs})
    labels = json.loads((base / "anatomical_rois/provenance.json").read_text())["labels"]
    if len(subjects) < cfg["inference"]["min_subjects"] or len(labels) != 6:
        raise ValueError("Expected six study regions and enough participants for group inference")

    # A run TSV can only be reused with the exact cohort, extraction and design
    # that generated it. Bind cheap metadata to a single plan before processing.
    plan_path = output / "checkpoint_plan.json"
    seg_paths = [base / "anatomical_rois" / f"{sub}_aparcaseg_MNI.nii.gz" for sub in subjects]
    plan = dict(config=signature(cfg), source=digest(__file__),
                units="percent_signal_change_per_raw_predictor_unit",
                first_level_manifest=digest(first / "manifest.json"), labels=labels,
                segmentation_sha256={p.name: digest(p) for p in seg_paths})
    if plan_path.exists():
        if json.loads(plan_path.read_text(encoding="utf-8")) != plan:
            raise ValueError("The run cache belongs to different inputs; select a new output directory")
    else:
        if output.is_dir() and any(output.iterdir()):
            raise ValueError("The output directory has no matching checkpoint plan")
        output.mkdir(exist_ok=True, parents=True)
        plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    checkpoint.mkdir(exist_ok=True)
    for subject in subjects:
        subset = [r for r in runs if r["subject"] == subject]
        pending = [r for r in subset if not (checkpoint / f'{subject}_run-{r["run"]}.tsv').exists()]
        if not pending:
            print(f"{subject}: all runs cached", flush=True)
            continue
        images, common, designs, _, trials, _ = load_subject(cfg, subset)
        seg = nib.load(base / "anatomical_rois" / f"{subject}_aparcaseg_MNI.nii.gz")
        if seg.shape != common.shape or not np.allclose(seg.affine, common.affine):
            raise ValueError(f"ROI grid mismatch: {subject}")
        own_mask = common.get_fdata() > 0
        seg_data = np.rint(seg.get_fdata()).astype(int)
        union_data = own_mask & np.isin(seg_data, sorted({code for codes in labels.values() for code in codes}))
        union_img = nib.Nifti1Image(union_data.astype(np.uint8), common.affine)
        flat = {roi: (np.isin(seg_data, codes) & own_mask)[union_data] for roi, codes in labels.items()}
        if any(not support.any() for support in flat.values()):
            raise ValueError(f"Empty ROI in {subject}")
        masker = NiftiMasker(mask_img=union_img, smoothing_fwhm=cfg["glm"]["smoothing_fwhm"],
                             standardize=None, detrend=False).fit()
        for index, (run, image, trial) in enumerate(zip(subset, images, trials)):
            path = checkpoint / f'{subject}_run-{run["run"]}.tsv'
            if path.exists():
                continue
            print(f"{subject} run {run['run']}: extracting ROI BOLD", flush=True)
            signals = masker.transform(image)
            if not np.isfinite(signals).all():
                raise ValueError(f"Nonfinite BOLD: {subject}/{run['run']}")
            y = np.column_stack([signals[:, support].mean(axis=1) for support in flat.values()])
            del signals
            means = y.mean(axis=0)
            if (means <= 0).any():
                raise ValueError(f"Nonpositive ROI mean: {subject}/{run['run']}")
            # Dividing by the run mean puts all ROI series on a common percent scale;
            # dividing fitted slopes by run_predictor_sd restores raw predictor units.
            y = 100 * (y / means - 1)
            rows = []
            for mode in ["emotion", "joint"]:
                design = designs[mode][index]
                if len(design) != len(y):
                    raise ValueError("Design/series length mismatch")
                groups, fitted = run_glm(y, design.to_numpy(dtype=float), noise_model=cfg["glm"]["noise_model"])
                beta = np.empty((design.shape[1], y.shape[1]))
                for label, result in fitted.items():
                    beta[:, groups == label] = result.theta
                for roi_index, roi in enumerate(flat):
                    for predictor in PREDICTORS:
                        if predictor in design:
                            sd = float(trial[predictor].std(ddof=0))
                            if not np.isfinite(sd) or sd <= 1e-12:
                                raise ValueError(f"Zero or nonfinite predictor SD: {subject}/{run['run']}/{predictor}")
                            beta_std = float(beta[design.columns.get_loc(predictor), roi_index])
                            rows.append(dict(
                                subject=subject,
                                run=run["run"],
                                roi=roi,
                                model=mode,
                                predictor=predictor,
                                run_predictor_sd=sd,
                                beta_psc_per_run_sd=beta_std,
                                beta_per_predictor_unit=beta_std / sd,
                            ))
            run_frame = pd.DataFrame(rows)
            if len(run_frame) != 48 or not np.isfinite(run_frame[["beta_psc_per_run_sd", "beta_per_predictor_unit"]]).all().all():
                raise ValueError(f"Invalid run result: {subject}/{run['run']}")
            tmp = path.with_suffix(".tmp")
            save(run_frame, tmp)
            tmp.replace(path)
            del y
            gc.collect()
    # Read the prespecified cohort rather than discovering extra files left by
    # earlier analyses. Equal-weight run averaging gives each run and subject
    # consistent weight on the unstandardized percent-BOLD-per-unit scale.
    files = [checkpoint / f"{r['subject']}_run-{r['run']}.tsv" for r in runs]
    runs_table = pd.concat([pd.read_csv(p, sep="\t", dtype={"run": str}) for p in files],
                           ignore_index=True)
    cell = ["subject", "run", "roi", "model", "predictor"]
    expected_cells = {(r["subject"], r["run"], roi, model, predictor)
                      for r in runs for roi in labels for model in ("emotion", "joint")
                      for predictor in (PREDICTORS[:2] if model == "emotion" else PREDICTORS)}
    if (runs_table.duplicated(cell).any()
            or not np.isfinite(runs_table[["beta_psc_per_run_sd", "beta_per_predictor_unit"]]).all().all()
            or set(runs_table[cell].itertuples(index=False, name=None)) != expected_cells):
        raise ValueError("Invalid checkpoint coverage; inspect the run-level outputs")
    save(runs_table, output / "run_coefficients.tsv")
    subject_coefficients = runs_table.groupby(
        ["subject", "roi", "model", "predictor"], as_index=False
    ).beta_per_predictor_unit.mean()
    save(subject_coefficients, output / "subject_coefficients.tsv")
    effects = subject_coefficients.rename(columns={"predictor": "effect", "beta_per_predictor_unit": "value"})
    effects["effect"] = effects["effect"] + "_" + effects["model"]
    effects = effects[["subject", "roi", "effect", "value"]]
    diffs = []
    for name in ["valence", "arousal"]:
        a = subject_coefficients[(subject_coefficients.model == "emotion") & (subject_coefficients.predictor == name)]
        b = subject_coefficients[(subject_coefficients.model == "joint") & (subject_coefficients.predictor == name)]
        merged = a.merge(b, on=["subject", "roi", "predictor"], validate="one_to_one", suffixes=("_emotion", "_joint"))
        diffs.append(pd.DataFrame(dict(
            subject=merged.subject,
            roi=merged.roi,
            effect=name + "_joint_minus_emotion",
            value=merged.beta_per_predictor_unit_joint - merged.beta_per_predictor_unit_emotion,
        )))
    effects = pd.concat([effects, *diffs], ignore_index=True)
    save(effects, output / "subject_effects.tsv")
    group_rows = []
    for (roi, effect), part in effects.groupby(["roi", "effect"], sort=True):
        family = "visual_coefficients_24" if effect.startswith(("brightness", "contrast", "motion", "flicker")) else "emotion_coefficients_and_shifts_36"
        group_rows.append(dict(roi=roi, effect=effect, family=family,
                               **group_test(part.value.to_numpy(), len(subjects))))
    group = pd.DataFrame(group_rows)
    group["q_fdr"] = np.nan
    for _, rows in group.groupby("family"):
        group.loc[rows.index, "q_fdr"] = bh(rows.p_two_sided.to_numpy())
    save(group, output / "group_effects.tsv")
    print(f"Saved {len(group)} group coefficients to {output}")


if __name__ == "__main__":
    main()
