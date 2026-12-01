"""Strict BIDS preflight, paired GLMs, group maps and ROI trial targets."""
from __future__ import annotations

import copy
import json
import re
import warnings
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from nilearn.glm import threshold_stats_img
from nilearn.glm.first_level import FirstLevelModel, make_first_level_design_matrix, run_glm
from nilearn.glm.second_level import SecondLevelModel
from nilearn.image import resample_to_img
from nilearn.maskers import NiftiMasker
from scipy import stats

from .bids import parse_bids_entities
from .va import (cohort, finish, merge_trials, model_events, read_table, require_stage,
                 save, stage, validate_metadata, visual_columns)


def inventory(cfg, event_dir):
    """Inventory all logs, not merely the already converted BIDS subset."""
    rows = []
    for path in sorted(Path(event_dir).glob('*-Block*.csv')):
        if path.stem.endswith('Mark'):
            continue
        data = read_table(path)
        if data.empty or data.ID.nunique() != 1 or data.Block.nunique() != 1:
            raise ValueError(f'Ambiguous trial log: {path}')
        subject, run = f'sub-{int(data.ID.iloc[0])}', f'{int(data.Block.iloc[0]):02d}'
        bolds = list((Path(cfg['paths']['bids']) / subject / 'func').glob(f'*task-{cfg["dataset"]["task"]}_run-{run}_bold.nii.gz'))
        rows.append(dict(subject=subject, run=run, include=0, reason='pending_cohort_selection',
                         n_trials=len(data), raw_bold_present=bool(bolds), trial_log=str(path.resolve())))
    if not rows:
        raise FileNotFoundError('No trial logs found')
    out = stage(cfg, 'inventory')
    save(pd.DataFrame(rows), out / 'cohort_candidate.tsv')
    finish(cfg, out, [r['trial_log'] for r in rows], note='Inventory is not an inclusion or imaging-QC decision')
    return out


def _identity(path):
    ent = parse_bids_entities(path)
    if 'subject' not in ent or 'run' not in ent:
        return None
    return ent['subject'], str(int(ent['run'])).zfill(2)


def _one(candidates, subject, run, role, cfg, spatial=False):
    matched = []
    for p in candidates:
        ent = parse_bids_entities(p)
        if _identity(p) != (subject, run) or ent.get('task') != cfg['dataset']['task']:
            continue
        if spatial and (ent.get('space') != cfg['dataset']['space'] or ent.get('res') != str(cfg['dataset']['resolution'])):
            continue
        matched.append(p)
    if len(matched) != 1:
        raise ValueError(f'{subject} run-{run}: expected exactly one {role}, found {len(matched)}')
    if 'ses' in parse_bids_entities(matched[0]) or 'echo' in parse_bids_entities(matched[0]):
        raise ValueError('This pipeline expects single-session, single-echo inputs; do not collapse entities')
    return matched[0]


def discover(cfg, preprocessed=True):
    selected = cohort(cfg)
    bids = Path(cfg['paths']['bids'])
    root = Path(cfg['paths']['fmriprep'])
    overrides = cfg.get('preprocessed_subject_roots', {}) if preprocessed else {}
    events = list(bids.glob('sub-*/func/*_events.tsv'))
    raw = list(bids.glob('sub-*/func/*_bold.nii.gz'))

    def derivatives(pattern):
        files = [p for p in root.glob(f'sub-*/func/{pattern}') if p.parent.parent.name not in overrides]
        for subject, alternate in overrides.items():
            files.extend((Path(alternate) / subject / 'func').glob(pattern))
        return files

    bolds = derivatives('*desc-preproc_bold.nii.gz') if preprocessed else []
    masks = derivatives('*desc-brain_mask.nii.gz') if preprocessed else []
    confounds = derivatives('*desc-confounds_timeseries.tsv') if preprocessed else []
    rows = []
    for row in selected.itertuples():
        item = dict(subject=row.subject, run=row.run,
                    events=_one(events, row.subject, row.run, 'events', cfg),
                    raw=_one(raw, row.subject, row.run, 'raw BOLD', cfg))
        if preprocessed:
            conf_tsv = _one(confounds, row.subject, row.run, 'confounds', cfg)
            conf_json = Path(conf_tsv).with_suffix('.json')
            item.update(bold=_one(bolds, row.subject, row.run, 'preprocessed BOLD', cfg, True),
                        mask=_one(masks, row.subject, row.run, 'brain mask', cfg, True),
                        confounds=conf_tsv,
                        confounds_json=conf_json if conf_json.is_file() else None)
        rows.append(item)
    return rows


def _run_provenance_files(runs, keys):
    files = []
    for run in runs:
        for key in keys:
            if run.get(key) is not None:
                files.append(run[key])
        if 'confounds' in keys and run.get('confounds_json') is not None:
            files.append(run['confounds_json'])
    return files


def prepare_events(cfg):
    metadata_dir = require_stage(cfg, 'metadata')
    meta_path = metadata_dir / 'stimulus_metadata.tsv'
    meta = validate_metadata(read_table(meta_path), cfg)
    runs = discover(cfg, preprocessed=False)
    prepared, ids = [], {}
    for run in runs:
        trials = merge_trials(read_table(run['events']), meta, cfg['dataset']['expected_trials'])
        used = ids.setdefault(run['subject'], set())
        if used & set(trials.video_id):
            raise ValueError(f'Repeated stimulus across runs for {run["subject"]}; run CV would leak stimulus identity')
        used.update(trials.video_id)
        image = nib.load(run['raw'])
        if len(image.shape) != 4 or (trials.onset + trials.duration).max() > image.shape[3] * image.header.get_zooms()[3]:
            raise ValueError(f'Events exceed acquisition: {run["raw"]}')
        prepared.append((run, trials))
    out = stage(cfg, 'events')
    for run, trials in prepared:
        dest = out / run['subject']
        dest.mkdir(exist_ok=True)
        stem = f'run-{run["run"]}'
        save(trials, dest / f'{stem}_trials.tsv')
        for mode in ['emotion', 'joint']:
            events, scaling = model_events(trials, cfg, controlled=mode == 'joint')
            save(events, dest / f'{stem}_{mode}_events.tsv')
        save(scaling, dest / f'{stem}_scaling.tsv')
    finish(cfg, out, [meta_path, cfg['paths']['cohort'], *_run_provenance_files(runs, ['events', 'raw'])],
           n_runs=len(runs), scaling='per_run_population_sd_same_in_both_GLMs', orthogonalization=False)
    return out


def _compcor_rank(column_name: str) -> int:
    suffix = column_name.rsplit('_', 1)[-1]
    return int(suffix) if suffix.isdigit() else 10**9


def strict_confounds(path, cfg):
    frame = read_table(path)
    base = list(cfg['confounds']['base'])
    if not set(base).issubset(frame):
        raise ValueError(f'Missing base confounds: {set(base) - set(frame)} in {path}')
    acomp = cfg['confounds']['acompcor']
    if not isinstance(acomp, dict) or not isinstance(acomp.get('enabled'), bool):
        raise ValueError('confounds.acompcor must be a validated configuration dictionary')
    compcor: list[str] = []
    cosine_cols: list[str] = []
    if acomp['enabled']:
        if {'csf', 'white_matter'} & set(base):
            raise ValueError('Remove mean csf/white_matter from confounds.base when aCompCor is enabled')
        sidecar_path = Path(path).with_suffix('.json')
        if not sidecar_path.is_file():
            raise FileNotFoundError(
                f'Missing confounds JSON sidecar required to filter aCompCor Mask metadata: {sidecar_path}'
            )
        sidecar_meta = json.loads(sidecar_path.read_text(encoding='utf-8-sig'))
        mask_spec = acomp.get('mask', 'combined')
        masks = [mask_spec] if isinstance(mask_spec, str) else list(mask_spec)
        n_components = int(acomp.get('n_components', 5))
        for target_mask in masks:
            candidates = sorted(
                (
                    col for col in frame.columns
                    if col.startswith('a_comp_cor_')
                    and isinstance(sidecar_meta.get(col), dict)
                    and sidecar_meta[col].get('Mask') == target_mask
                ),
                key=_compcor_rank,
            )
            if not candidates:
                raise ValueError(f"No aCompCor regressors with Mask='{target_mask}' in {sidecar_path}")
            compcor.extend(candidates[:n_components])
        if acomp.get('use_fmriprep_cosine', True):
            cosine_cols = sorted(
                (col for col in frame.columns if re.fullmatch(r'cosine\d+', str(col))),
                key=lambda col: int(str(col).removeprefix('cosine')),
            )
    columns = list(dict.fromkeys([*base, *compcor, *cosine_cols]))
    if cfg['confounds']['include_outliers']:
        outliers = [c for c in frame.columns if c.startswith(('motion_outlier', 'non_steady_state_outlier'))]
        columns = list(dict.fromkeys([*columns, *outliers]))
    result = frame[columns].apply(pd.to_numeric, errors='raise')
    allowed = {'framewise_displacement', 'std_dvars'}
    for col in result:
        bad = ~np.isfinite(result[col].to_numpy())
        if bad.any():
            if col in allowed and np.flatnonzero(bad).tolist() == [0] and pd.isna(result[col].iloc[0]):
                result.loc[result.index[0], col] = 0.0
            else:
                raise ValueError(f'Unexpected missing/infinite confound {col}: {path}')
    dropped = [c for c in result if np.ptp(result[c]) <= 1e-12]
    return result.drop(columns=dropped), columns, dropped


def check_design(design, cfg):
    values = design.to_numpy(dtype=float)
    rank = np.linalg.matrix_rank(values)
    df = len(design) - rank
    if not np.isfinite(values).all() or rank != values.shape[1] or df < cfg['glm']['min_residual_df']:
        raise ValueError(f'Invalid design: rank={rank}/{values.shape[1]}, residual df={df}')
    return dict(n_scans=len(design), n_columns=values.shape[1], rank=int(rank), residual_df=int(df),
                condition_number=float(np.linalg.cond(values)))


def make_design(events, confounds, n_scans, tr, cfg):
    g = cfg['glm']
    uses_fmriprep_cosine = any(re.fullmatch(r'cosine\d+', str(col)) for col in confounds.columns)
    drift_model = None if uses_fmriprep_cosine else g['drift_model']
    with warnings.catch_warnings():
        # Nilearn otherwise regularizes singular matrices before we can inspect them.
        warnings.filterwarnings('error', message='.*[Ss]ingular.*')
        design = make_first_level_design_matrix(
            (np.arange(n_scans) + g['slice_time_ref']) * tr,
            events=events,
            hrf_model=g['hrf_model'],
            drift_model=drift_model,
            high_pass=g['high_pass'],
            add_regs=confounds.to_numpy(),
            add_reg_names=list(confounds),
        )
    check_design(design, cfg)
    return design


def run_timing_config(cfg, bold_path, tr):
    ref = cfg['glm']['slice_time_ref']
    if ref != 'from_sidecar':
        if isinstance(ref, bool) or not isinstance(ref, (int, float)) or not np.isfinite(ref) or not 0.0 <= float(ref) <= 1.0:
            raise ValueError(f'Numeric slice_time_ref must lie in [0, 1], got {ref!r}')
        result = copy.deepcopy(cfg)
        result['glm']['slice_time_ref'] = float(ref)
        return result
    sidecar = Path(str(bold_path).removesuffix('.nii.gz') + '.json')
    if not sidecar.is_file():
        raise FileNotFoundError(f'Missing preprocessed BOLD JSON sidecar for slice timing: {sidecar}')
    metadata = json.loads(sidecar.read_text(encoding='utf-8-sig'))
    if 'StartTime' not in metadata or metadata['StartTime'] is None:
        raise ValueError(
            f"Missing 'StartTime' in {sidecar}; specify a numeric glm.slice_time_ref in [0, 1] "
            "when slice-timing correction was not applied."
        )
    start = float(metadata['StartTime'])
    if not np.isfinite(start) or not 0 <= start < tr:
        raise ValueError(f'Invalid slice timing StartTime ({start!r}) for TR={tr}: {sidecar}')
    result = copy.deepcopy(cfg)
    # The JSON offset is in seconds; the design builder expects a fraction of TR.
    result['glm']['slice_time_ref'] = start / tr
    return result


def load_subject(cfg, runs):
    event_root = require_stage(cfg, 'events')
    designs = {'emotion': [], 'joint': []}
    images, mask_data, details, trials, confounds_all = [], None, [], [], []
    ref = None
    for run in runs:
        image = nib.load(run['bold'])
        mask = nib.load(run['mask'])
        if len(image.shape) != 4 or image.shape[:3] != mask.shape or not np.allclose(image.affine, mask.affine):
            raise ValueError(f'BOLD/mask grid mismatch: {run["bold"]}')
        tr = float(image.header.get_zooms()[3])
        if tr <= 0:
            raise ValueError('Invalid TR')
        raw = nib.load(run['raw'])
        if raw.shape[3] != image.shape[3] or not np.isclose(raw.header.get_zooms()[3], tr):
            raise ValueError('Raw/preprocessed temporal grid differs; event timing must be reconciled')
        if ref is not None and (image.shape[:3] != ref.shape[:3] or not np.allclose(image.affine, ref.affine)
                                or not np.isclose(tr, ref.header.get_zooms()[3])):
            raise ValueError('Runs must share spatial grid and TR')
        ref = image
        values = mask.get_fdata()
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite brain mask')
        values = values > 0
        mask_data = values if mask_data is None else mask_data & values
        nuisance, selected, dropped = strict_confounds(run['confounds'], cfg)
        if len(nuisance) != image.shape[3]:
            raise ValueError('Confound rows do not equal BOLD volumes')
        dest = event_root / run['subject']
        trial = read_table(dest / f'run-{run["run"]}_trials.tsv')
        if (trial.onset + trial.duration).max() > image.shape[3] * tr:
            raise ValueError('Events exceed preprocessed run')
        trials.append(trial)
        confounds_all.append(nuisance)
        images.append(image)
        run_cfg = run_timing_config(cfg, run['bold'], tr)
        for mode in designs:
            ev = read_table(dest / f'run-{run["run"]}_{mode}_events.tsv')
            design = make_design(ev, nuisance, image.shape[3], tr, run_cfg)
            designs[mode].append(design)
        details.append(dict(
            subject=run['subject'],
            run=run['run'],
            n_acompcor=sum(c.startswith('a_comp_cor_') for c in nuisance.columns),
            n_cosine=sum(bool(re.fullmatch(r'cosine\d+', str(c))) for c in nuisance.columns),
            selected_columns=','.join(selected),
            dropped_constant_columns=','.join(dropped),
            slice_time_ref=run_cfg['glm']['slice_time_ref'],
            mean_fd=float(read_table(run['confounds']).framewise_displacement.mean()),
        ))
    if mask_data is None or not mask_data.any():
        raise ValueError('Empty intersection of run brain masks')
    common = nib.Nifti1Image(mask_data.astype('uint8'), ref.affine)
    return images, common, designs, details, trials, confounds_all


def save_design(design, out, stem, cfg):
    from .design import variance_inflation_factors
    predictors = [c for c in ['video', 'valence', 'arousal', 'valence_quadratic', *visual_columns(cfg)] if c in design]
    save(design.rename_axis('frame_time').reset_index(), out / f'{stem}_design.tsv')
    save(pd.DataFrame([check_design(design, cfg)]), out / f'{stem}_qc.tsv')
    save(design[predictors].corr(), out / f'{stem}_correlation.tsv', index=True)
    save(variance_inflation_factors(design, predictors), out / f'{stem}_vif.tsv')


def preflight(cfg):
    require_stage(cfg, 'metadata')
    require_stage(cfg, 'events')
    runs = discover(cfg)
    rows = []
    for subject in sorted({r['subject'] for r in runs}):
        subset = [r for r in runs if r['subject'] == subject]
        _, mask, designs, details, _, _ = load_subject(cfg, subset)
        for mode, ds in designs.items():
            for run, design, detail in zip(subset, ds, details):
                rows.append(dict(**detail, model=mode, **check_design(design, cfg),
                                 common_mask_voxels=int(mask.get_fdata().sum())))
    out = stage(cfg, 'preflight')
    save(pd.DataFrame(rows), out / 'run_qc.tsv')
    finish(cfg, out, [cfg['paths']['cohort'], *_run_provenance_files(runs, ['bold', 'mask', 'confounds', 'events'])],
           note='Automated checks do not replace visual fMRIPrep HTML QC')
    return out


def _predictor_run_sd(trial: pd.DataFrame, contrast: str, cfg: dict) -> float:
    if contrast == 'valence_quadratic':
        values = (trial['valence'].to_numpy(dtype=float) - np.mean(cfg['ratings']['range'])) ** 2
    else:
        values = trial[contrast].to_numpy(dtype=float)
    sd = float(values.std(ddof=0))
    if not np.isfinite(sd) or sd <= 1e-12:
        raise ValueError(f'Nonfinite or zero run SD for {contrast}')
    return sd


def _equal_weight_contrast_maps(
    run_models: list[FirstLevelModel],
    designs: list[pd.DataFrame],
    run_sds: list[float],
    contrast: str,
    mask: nib.Nifti1Image,
) -> dict[str, nib.Nifti1Image]:
    """Unscale each run slope by its stimulus SD and average equally across runs."""
    support = mask.get_fdata() > 0
    n_runs = len(run_models)
    if n_runs < 1:
        raise ValueError('At least one run is required for first-level contrast estimation')
    effect_sum = np.zeros(int(support.sum()), dtype=np.float64)
    variance_sum = np.zeros(int(support.sum()), dtype=np.float64)
    total_df = 0
    for model, design, sd in zip(run_models, designs, run_sds):
        vector = np.asarray([1.0 / sd if col == contrast else 0.0 for col in design.columns], dtype=float)
        run_maps = model.compute_contrast(vector, output_type='all')
        eff = run_maps['effect_size'].get_fdata()[support]
        var = run_maps['effect_variance'].get_fdata()[support]
        if not np.isfinite(eff).all() or not np.isfinite(var).all() or (var <= 0).any():
            raise ValueError(f'Invalid run-level contrast or variance map for {contrast}')
        effect_sum += eff
        variance_sum += var
        total_df += int(len(design) - np.linalg.matrix_rank(design.to_numpy(dtype=float)))
    mean_effect = effect_sum / n_runs
    mean_variance = variance_sum / (n_runs ** 2)
    t_stat = mean_effect / np.sqrt(mean_variance)
    # Clip two-sided tail probability at 1e-300 before inverse-normal mapping to prevent +/-inf z-scores.
    tail_prob = np.maximum(stats.t.sf(np.abs(t_stat), max(1, total_df)), 1e-300)
    z_score = np.sign(t_stat) * stats.norm.isf(tail_prob)

    outputs: dict[str, nib.Nifti1Image] = {}
    for name, values in [
        ('effect_size', mean_effect),
        ('effect_variance', mean_variance),
        ('stat', t_stat),
        ('z_score', z_score),
    ]:
        volume = np.zeros(mask.shape, dtype=np.float64)
        volume[support] = values
        outputs[name] = nib.Nifti1Image(volume, mask.affine)
    return outputs


def first_level(cfg):
    require_stage(cfg, 'metadata')
    require_stage(cfg, 'preflight')
    runs = discover(cfg)
    out = stage(cfg, 'first_level')
    contrasts = ['valence', 'arousal'] + (['valence_quadratic'] if cfg['glm']['valence_quadratic'] else [])
    g = cfg['glm']
    completed = []
    for subject in sorted({r['subject'] for r in runs}):
        subset = [r for r in runs if r['subject'] == subject]
        images, mask, designs, details, trials, _ = load_subject(cfg, subset)
        dest = out / subject
        dest.mkdir()
        mask.to_filename(dest / 'common_mask.nii.gz')
        save(pd.DataFrame(details), dest / 'confounds_qc.tsv')
        effects = {}
        for mode, ds in designs.items():
            print(f'Fitting {subject} {mode}: {len(images)} runs', flush=True)
            run_models = []
            for run, image, d in zip(subset, images, ds):
                save_design(d, dest, f'{mode}_run-{run["run"]}', cfg)
                run_model = FirstLevelModel(
                    mask_img=mask,
                    smoothing_fwhm=g['smoothing_fwhm'],
                    noise_model=g['noise_model'],
                    standardize=False,
                    signal_scaling=0,
                    minimize_memory=True,
                )
                run_model.fit(image, design_matrices=d)
                run_models.append(run_model)
            for contrast in contrasts:
                run_sds = [_predictor_run_sd(trial, contrast, cfg) for trial in trials]
                maps = _equal_weight_contrast_maps(run_models, ds, run_sds, contrast, mask)
                for name in ['effect_size', 'effect_variance', 'z_score', 'stat']:
                    maps[name].to_filename(dest / f'{mode}_{contrast}_{name}.nii.gz')
                effects[mode, contrast] = maps['effect_size']
        for contrast in contrasts:
            difference = effects['joint', contrast].get_fdata() - effects['emotion', contrast].get_fdata()
            nib.Nifti1Image(difference, mask.affine).to_filename(dest / f'difference_{contrast}_effect_size.nii.gz')
        completed.append(subject)
    finish(cfg, out, [cfg['paths']['cohort'], *_run_provenance_files(runs, ['bold', 'mask', 'confounds'])],
           subjects=completed, contrasts=contrasts,
           units='percent_signal_change_per_raw_predictor_unit',
           run_aggregation='equal_weight_mean_across_included_runs',
           difference='joint_minus_emotion',
           difference_variance='Not computed: model estimates share data; never sum their variances')
    return out


def common_group_mask(paths):
    ref = nib.load(paths[0])
    result = ref.get_fdata() > 0
    for path in paths[1:]:
        img = nib.load(path)
        if img.shape != ref.shape or not np.allclose(img.affine, ref.affine):
            raise ValueError('Subject grids differ; group input needs a common grid')
        result &= img.get_fdata() > 0
    if not result.any():
        raise ValueError('No common group voxels')
    return nib.Nifti1Image(result.astype('uint8'), ref.affine)


def group_maps(cfg):
    first = require_stage(cfg, 'first_level')
    subjects = sorted(cohort(cfg).subject.unique())
    if len(subjects) < cfg['inference']['min_subjects']:
        raise ValueError('Too few subjects for configured group inference')
    mask = common_group_mask([first / s / 'common_mask.nii.gz' for s in subjects])
    contrasts = ['valence', 'arousal'] + (['valence_quadratic'] if cfg['glm']['valence_quadratic'] else [])
    out = stage(cfg, 'group')
    mask.to_filename(out / 'group_mask.nii.gz')
    records, inputs = [], []
    for mode in ['emotion', 'joint', 'difference']:
        for contrast in contrasts:
            paths = [first / s / f'{mode}_{contrast}_effect_size.nii.gz' for s in subjects]
            inputs += paths
            model = SecondLevelModel(mask_img=mask, smoothing_fwhm=None).fit(
                paths, design_matrix=pd.DataFrame({'intercept': np.ones(len(paths))}))
            maps = model.compute_contrast('intercept', output_type='all')
            for name in ['effect_size', 'stat', 'z_score', 'p_value']:
                maps[name].to_filename(out / f'{mode}_{contrast}_{name}.nii.gz')
            thresholded, threshold = threshold_stats_img(maps['z_score'], mask_img=mask,
                alpha=cfg['inference']['fdr_alpha'], height_control='fdr', two_sided=True, cluster_threshold=0)
            thresholded.to_filename(out / f'{mode}_{contrast}_fdr.nii.gz')
            records.append(dict(model=mode, contrast=contrast, n_subjects=len(subjects), df=len(subjects) - 1,
                                z_threshold=threshold, correction='two_sided_voxel_FDR_separate_per_map'))
    save(pd.DataFrame(records), out / 'inference.tsv')
    finish(cfg, out, inputs, subjects=subjects, difference_test='one_sample_t_on_within_subject_beta_differences')
    return out


def roi_masks(cfg, reference, brain_mask):
    path = Path(cfg['paths']['rois'])
    table = read_table(path)
    if table.empty or not {'roi', 'mask', 'space'}.issubset(table):
        raise ValueError('Supply a nonempty ROI TSV (roi, mask, space) with masks in the configured template')
    if table.roi.duplicated().any() or not table.roi.str.fullmatch(r'[A-Za-z][A-Za-z0-9_]*').all():
        raise ValueError('ROI names must be unique safe identifiers')
    masks, coverage, inputs = {}, [], [path]
    for row in table.itertuples():
        if row.space != cfg['dataset']['space']:
            raise ValueError(f'{row.roi}: template mismatch; resampling is not nonlinear registration')
        source = (path.parent / row.mask).resolve()
        inputs.append(source)
        img = nib.load(source)
        if len(img.shape) != 3 or not np.isfinite(img.get_fdata()).all() or not np.isin(img.get_fdata(), [0, 1]).all():
            raise ValueError(f'{row.roi}: provide a finite binary 3D mask')
        sampled = resample_to_img(img, reference, interpolation='nearest', force_resample=True, copy_header=True).get_fdata() > 0
        retained = sampled & (brain_mask.get_fdata() > 0)
        count = int(retained.sum())
        if count == 0:
            raise ValueError(f'{row.roi}: no coverage in common brain mask')
        masks[row.roi] = retained
        coverage.append(dict(roi=row.roi, grid_voxels=int(sampled.sum()), covered_voxels=count,
                             coverage_fraction=count / int(sampled.sum())))
    return masks, coverage, inputs


def roi_effects(cfg):
    first = require_stage(cfg, 'first_level')
    from .va_encoding import summarize_samples
    rows, coverage, inputs = [], [], []
    subjects = sorted(cohort(cfg).subject.unique())
    mask = common_group_mask([first / s / 'common_mask.nii.gz' for s in subjects])
    masks, coverage, inputs = roi_masks(cfg, mask, mask)
    contrasts = ['valence', 'arousal'] + (['valence_quadratic'] if cfg['glm']['valence_quadratic'] else [])
    for subject in subjects:
        for mode in ['emotion', 'joint', 'difference']:
            for contrast in contrasts:
                path = first / subject / f'{mode}_{contrast}_effect_size.nii.gz'
                inputs.append(path)
                data = nib.load(path).get_fdata()
                for name, roi in masks.items():
                    if not np.isfinite(data[roi]).all():
                        raise ValueError('Nonfinite ROI effect values')
                    rows.append(dict(subject=subject, roi=name, model=mode, contrast=contrast, value=float(data[roi].mean())))
    frame = pd.DataFrame(rows)
    summary = summarize_samples(frame, ['roi', 'model', 'contrast'], cfg)
    out = stage(cfg, 'roi')
    save(frame, out / 'subject_effects.tsv')
    save(summary, out / 'group_effects.tsv')
    save(pd.DataFrame(coverage), out / 'coverage.tsv')
    finish(cfg, out, inputs, correction_family='all_ROIs_models_contrasts_in_group_effects',
           units='percent_signal_change_per_raw_predictor_unit',
           difference='joint_minus_emotion; paired subject differences')
    return out


def trial_targets(cfg):
    """LSA on template-mask ROI mean PSC time series, independently per run; no emotion labels."""
    require_stage(cfg, 'metadata')
    require_stage(cfg, 'preflight')
    runs = discover(cfg)
    group_mask = common_group_mask([r['mask'] for r in runs])
    masks, coverage, inputs = roi_masks(cfg, group_mask, group_mask)
    out = stage(cfg, 'trial_targets')
    save(pd.DataFrame(coverage), out / 'coverage.tsv')
    masker = NiftiMasker(mask_img=group_mask, smoothing_fwhm=cfg['glm']['smoothing_fwhm'], standardize=None, detrend=False)
    masker.fit()
    flat_rois = {name: values[group_mask.get_fdata() > 0] for name, values in masks.items()}
    targets = []
    for subject in sorted({r['subject'] for r in runs}):
        subset = [r for r in runs if r['subject'] == subject]
        images, _, _, _, trials, nuisances = load_subject(cfg, subset)
        for run, image, trial, nuisance in zip(subset, images, trials, nuisances):
            print(f'ROI trial betas: {subject} run-{run["run"]}', flush=True)
            signals = masker.transform(image)
            if not np.isfinite(signals).all():
                raise ValueError('Nonfinite BOLD in brain mask')
            y = np.column_stack([signals[:, selected].mean(axis=1) for selected in flat_rois.values()])
            means = y.mean(axis=0)
            if (means <= 0).any():
                raise ValueError('Nonpositive ROI mean intensity; PSC target undefined')
            y = 100 * (y / means - 1)
            events = trial[['onset', 'duration']].copy()
            events['trial_type'] = [f'trial_{i:03d}' for i in range(len(trial))]
            names = events.trial_type.tolist()
            tr = float(image.header.get_zooms()[3])
            design = make_design(events, nuisance, len(y), tr, run_timing_config(cfg, run['bold'], tr))
            save(design.rename_axis('frame_time').reset_index(), out / f'{subject}_run-{run["run"]}_lsa_design.tsv')
            save(pd.DataFrame([check_design(design, cfg)]), out / f'{subject}_run-{run["run"]}_lsa_qc.tsv')
            labels, results = run_glm(y, design.to_numpy(), noise_model=cfg['glm']['noise_model'])
            beta = np.empty((design.shape[1], y.shape[1]))
            for label, result in results.items():
                beta[:, labels == label] = result.theta
            for j, name in enumerate(flat_rois):
                for i, video in enumerate(trial.video_id):
                    targets.append(dict(subject=subject, run=run['run'], video_id=video, roi=name,
                                        beta=float(beta[design.columns.get_loc(names[i]), j])))
    save(pd.DataFrame(targets), out / 'trial_betas.tsv')
    inputs += _run_provenance_files(runs, ['bold', 'mask', 'confounds'])
    finish(cfg, out, inputs,
           target='runwise_LSA_ROI_mean_PSC',
           target_method='template_group_mask_LSA_PSC_v1',
           note='All trials modeled; no valence/arousal/visual features in target estimation; same ROI support across subjects')
    return out
