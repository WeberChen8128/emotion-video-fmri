"""Subject-anatomical ROI LSA targets followed by nested run-wise feature ablation."""
import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(name, '4')

import gc
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
import nibabel as nib
import numpy as np
import pandas as pd
from nilearn.maskers import NiftiMasker
from nilearn.glm.first_level import run_glm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from emotion_fmri.va import load_settings, portable_path, require_stage, stage, finish, save, read_table, signature
from emotion_fmri.va_imaging import discover, load_subject, make_design, check_design, run_timing_config
from emotion_fmri.va_encoding import encode, encoding_group, model_sets
from _study import parser

TARGET_STAGE = 'anatomical_trial_targets'
TARGET_METHOD = 'subject_anatomical_LSA_PSC_v1'
ENCODING_STAGE = 'anatomical_encoding'
GROUP_STAGE = 'anatomical_encoding_group'


def status(output, stage_name, state='running', **kwargs):
    payload = dict(stage=stage_name, status=state, utc=datetime.now(timezone.utc).isoformat(), **kwargs)
    (output / 'feature_contributions_state.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')


def targets(cfg, output):
    require_stage(cfg, 'metadata')
    require_stage(cfg, 'preflight')
    first = require_stage(cfg, 'first_level')
    runs = discover(cfg)
    subjects = sorted({r['subject'] for r in runs}, key=str)
    anatomy = output / 'anatomical_rois'
    definitions = json.loads((anatomy / 'provenance.json').read_text())['labels']
    inputs = [anatomy / 'provenance.json', cfg['paths']['cohort']]
    for r in runs:
        for k in ('bold', 'mask', 'confounds', 'events'):
            inputs.append(r[k])
        if r.get('confounds_json') is not None:
            inputs.append(r['confounds_json'])
    inputs += [p for s in subjects for p in (anatomy / f'{s}_aparcaseg_MNI.nii.gz', first / s / 'common_mask.nii.gz')]
    plan = dict(config=signature(cfg), method=TARGET_METHOD,
                inputs=[dict(path=portable_path(p, cfg), size=Path(p).stat().st_size, mtime=Path(p).stat().st_mtime_ns) for p in inputs])
    out = output / TARGET_STAGE
    if out.exists():
        plan_file = out / 'plan.json'
        if not plan_file.is_file() or json.loads(plan_file.read_text(encoding='utf-8')) != plan:
            raise ValueError('Existing anatomical target checkpoint has different inputs or configuration')
    else:
        out = stage(cfg, TARGET_STAGE)
        (out / 'plan.json').write_text(json.dumps(plan, indent=2), encoding='utf-8')
    coverage = []
    tables = []
    for subject in subjects:
        subset = [r for r in runs if r['subject'] == subject]
        images, own, _, _, trials, nuisances = load_subject(cfg, subset)
        mask_data = own.get_fdata() > 0
        seg = nib.load(anatomy / f'{subject}_aparcaseg_MNI.nii.gz')
        if seg.shape != own.shape or not np.allclose(seg.affine, own.affine):
            raise ValueError(f'ROI grid mismatch: {subject}')
        labels = np.rint(seg.get_fdata()).astype(int)
        flat = {}
        for roi, codes in definitions.items():
            anatomical = np.isin(labels, codes)
            selected = anatomical & mask_data
            if not selected.any():
                raise ValueError(f'Empty ROI: {subject}/{roi}')
            flat[roi] = selected[mask_data]
            coverage.append(dict(subject=subject, roi=roi, anatomical_voxels=int(anatomical.sum()),
                                 included_voxels=int(selected.sum()), coverage=float(selected.sum() / anatomical.sum())))
        masker = NiftiMasker(mask_img=own, smoothing_fwhm=cfg['glm']['smoothing_fwhm'], standardize=None, detrend=False).fit()
        for run, image, trial, nuisance in zip(subset, images, trials, nuisances):
            stem = f'{subject}_run-{run["run"]}'
            checkpoint = out / f'{stem}_trial_betas.tsv'
            status(output, TARGET_STAGE, subject=subject, run=run['run'])
            if checkpoint.exists():
                table = read_table(checkpoint)
            else:
                print(f'Extracting {stem}', flush=True)
                signals = masker.transform(image)
                if not np.isfinite(signals).all():
                    raise ValueError(f'Nonfinite signal: {stem}')
                y = np.column_stack([signals[:, support].mean(axis=1) for support in flat.values()])
                del signals
                means = y.mean(axis=0)
                if (means <= 0).any():
                    raise ValueError(f'Nonpositive ROI temporal mean: {stem}')
                y = 100 * (y / means - 1)
                # Each trial gets its own regressor. Keep ratings and visual features out
                # of this target model, so prediction cannot use them on both sides.
                events = trial[['onset', 'duration']].copy()
                events['trial_type'] = [f'trial_{i:03d}' for i in range(len(trial))]
                names = events.trial_type.tolist()
                tr = float(image.header.get_zooms()[3])
                design = make_design(events, nuisance, len(y), tr, run_timing_config(cfg, run['bold'], tr))
                save(design.rename_axis('frame_time').reset_index(), out / f'{stem}_lsa_design.tsv')
                save(pd.DataFrame([check_design(design, cfg)]), out / f'{stem}_lsa_qc.tsv')
                groups, results = run_glm(y, design.to_numpy(), noise_model=cfg['glm']['noise_model'])
                beta = np.empty((design.shape[1], y.shape[1]))
                for label, result in results.items():
                    beta[:, groups == label] = result.theta
                table = pd.DataFrame([dict(subject=subject, run=run['run'], video_id=video, roi=roi,
                    beta=float(beta[design.columns.get_loc(names[i]), j]))
                    for j, roi in enumerate(flat) for i, video in enumerate(trial.video_id)])
            if len(table) != len(trial) * len(flat) or table.duplicated(['subject', 'run', 'video_id', 'roi']).any() or not np.isfinite(table.beta).all():
                raise ValueError(f'Invalid trial target checkpoint: {stem}')
            if not checkpoint.exists():
                save(table, checkpoint)
            tables.append(table)
            gc.collect()
    save(pd.concat(tables, ignore_index=True), out / 'trial_betas.tsv')
    save(pd.DataFrame(coverage), out / 'coverage.tsv')
    finish(cfg, out, inputs,
           target='runwise_LSA_subject_anatomical_ROI_mean_PSC',
           target_method=TARGET_METHOD,
           note='Six predefined anatomical ROIs; subject-specific masks, fixed across runs; no stimulus predictors in target GLM')


def summary(cfg, output):
    predictions = read_table(output / ENCODING_STAGE / 'oof_predictions.tsv')
    expected = len(read_table(output / TARGET_STAGE / 'trial_betas.tsv')) * len(model_sets(cfg))
    if len(predictions) != expected or not np.isfinite(predictions[['observed', 'predicted']]).all().all():
        raise ValueError('Unexpected prediction count or nonfinite predictions')
    scores = read_table(output / ENCODING_STAGE / 'subject_scores.tsv')
    for row in scores.itertuples():
        part = predictions[(predictions.subject == row.subject) & (predictions.roi == row.roi) & (predictions.model == row.model)]
        sse = float(((part.observed - part.predicted) ** 2).sum())
        if not np.isclose(sse, row.sse, rtol=1e-8, atol=1e-8):
            raise ValueError('Saved held-out prediction SSE mismatch')
    group = read_table(output / GROUP_STAGE / 'contribution_summary.tsv')
    feature = group[group.contribution.str.startswith('feature_')]
    save(feature, output / GROUP_STAGE / 'individual_feature_summary.tsv')
    lines = [
        "# Independent held-out prediction gain", "",
        "The outer split holds out an entire run. Targets are demeaned within each run, and predictor scaling and ridge tuning use training runs only.",
        "Gain is the held-out within-run R^2 of the full model minus that of a refitted, feature-deleted model.",
        "Correlated features can share signal. Gains can be negative and do not sum to 100%.",
        f"Adjusted p-values come from all {len(group)} ROI-by-contribution tests. "
        "Intervals are unadjusted participant bootstrap intervals.", "",
        "| ROI | Feature | Mean gain | 95% CI | q |", "|---|---|---:|---|---:|",
    ]
    for row in feature.itertuples():
        lines.append(f'| {row.roi} | {row.contribution} | {row.mean:.5f} | [{row.ci_low:.5f}, {row.ci_high:.5f}] | {row.p_fdr:.4g} |')
    (output / GROUP_STAGE / 'FEATURE_RESULTS.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    cfg = load_settings(parser(__doc__).parse_args().config)
    output = Path(cfg['paths']['output'])
    if not output.is_dir():
        raise FileNotFoundError('Complete the full GLM and anatomical ROI stages first')
    try:
        if (output / TARGET_STAGE / 'manifest.json').exists():
            require_stage(cfg, TARGET_STAGE, expected_details={'target_method': TARGET_METHOD})
        else:
            targets(cfg, output)
        status(output, ENCODING_STAGE)
        if (output / ENCODING_STAGE / 'manifest.json').exists():
            require_stage(cfg, ENCODING_STAGE, expected_details={'target_stage': TARGET_STAGE})
        else:
            encode(
                cfg,
                target_stage=TARGET_STAGE,
                expected_target_method=TARGET_METHOD,
                encoding_stage=ENCODING_STAGE,
            )
        status(output, GROUP_STAGE)
        if (output / GROUP_STAGE / 'manifest.json').exists():
            require_stage(cfg, GROUP_STAGE, expected_details={'source_encoding_stage': ENCODING_STAGE})
        else:
            encoding_group(cfg, encoding_stage=ENCODING_STAGE, group_stage=GROUP_STAGE)
        status(output, 'summary')
        summary(cfg, output)
        status(output, 'all', 'complete')
    except Exception as error:
        status(output, 'failed', 'failed', error=str(error))
        raise


if __name__ == '__main__':
    main()
