"""Single-emotion conditional ROI GLMs with genuine model refitting and run caches."""
from __future__ import annotations

import gc
import hashlib
import inspect
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from typing import Mapping

import nibabel as nib
import numpy as np
import pandas as pd
import yaml
from nilearn.glm.first_level import run_glm
from nilearn.maskers import NiftiMasker
from scipy import stats

from .va import PROJECT_ROOT, load_settings, portable_path, require_stage
from .va_imaging import check_design, discover, load_subject
from .va_stability import (attach_icc_summary, equal_splits, fdr, group_metrics,
                           reliability_and_amplitude, save, signature, split_estimates,
                           stimulus_balance, subject_metrics, write_json)

THREAD_ENV_VARS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')


def configure_worker_threads(threads_per_worker: int) -> int:
    """Configure BLAS and OpenMP thread limits for the current worker process."""
    if isinstance(threads_per_worker, bool) or int(threads_per_worker) < 1:
        raise ValueError('threads_per_worker must be a positive integer')
    threads = int(threads_per_worker)
    value = str(threads)
    for key in THREAD_ENV_VARS:
        os.environ[key] = value
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=threads, user_api='blas')
    except Exception:
        pass
    return threads


def small_signature(
    path: Path,
    *,
    cfg: Mapping[str, object] | None = None,
    project_root: Path | None = PROJECT_ROOT,
    extra_roots: Mapping[str, str | Path] | None = None,
) -> dict:
    return signature(path, cfg=cfg, project_root=project_root, extra_roots=extra_roots)


def large_signature(
    path: Path,
    *,
    cfg: Mapping[str, object] | None = None,
    project_root: Path | None = PROJECT_ROOT,
    extra_roots: Mapping[str, str | Path] | None = None,
) -> dict:
    path = Path(path)
    stat = path.stat()
    return dict(
        path=portable_path(path, cfg, project_root=project_root, extra_roots=extra_roots),
        size=stat.st_size,
        mtime_ns=stat.st_mtime_ns,
    )


def write_atomic_json(path: Path, payload: dict) -> None:
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    write_json(temp, payload)
    os.replace(temp, path)


def single_designs(designs: dict, cfg: dict, visuals: list[str]) -> dict:
    """Delete the omitted emotion regressor(s), retaining the identical nuisance design."""
    result = {}
    for dimension, other in [('valence', 'arousal'), ('arousal', 'valence')]:
        drop_cols = [other]
        if other == 'valence' and 'valence_quadratic' in designs['emotion'].columns:
            drop_cols.append('valence_quadratic')
        for mode in ['emotion', 'joint']:
            design = designs[mode]
            if not {dimension, other, 'video'}.issubset(design):
                raise ValueError('Source design is not the expected simultaneous V/A model')
            if any((name in design) != (mode == 'joint') for name in visuals):
                raise ValueError('Unexpected visual variables in source design')
            selected = design.drop(columns=[c for c in drop_cols if c in design]).copy()
            if any(c in selected for c in drop_cols) or dimension not in selected:
                raise ValueError('The omitted emotion dimension was not removed')
            check_design(selected, cfg)
            result[(dimension, mode)] = selected
    return result


def fit_coefficients(y: np.ndarray, design: pd.DataFrame, noise_model: str) -> np.ndarray:
    if len(y) != len(design) or not np.isfinite(y).all():
        raise ValueError('Invalid ROI signals/design')
    labels, results = run_glm(y, design.to_numpy(dtype=float), noise_model=noise_model)
    betas = np.full((design.shape[1], y.shape[1]), np.nan)
    for label, result in results.items():
        betas[:, labels == label] = result.theta
    if not np.isfinite(betas).all():
        raise ValueError('Nonfinite fitted beta')
    return betas


def extract_signals(image, common, segmentation, definitions: dict, smoothing: float) -> tuple[np.ndarray, list[str]]:
    """Same smoothing/ROI averaging/percent scaling as existing direct ROI GLMs."""
    if segmentation.shape != common.shape or not np.allclose(segmentation.affine, common.affine):
        raise ValueError('ROI grid mismatch')
    mask = common.get_fdata() > 0
    labels = np.rint(segmentation.get_fdata()).astype(int)
    union = mask & np.isin(labels, sorted({code for values in definitions.values() for code in values}))
    masks = {name: (np.isin(labels, codes) & mask)[union] for name, codes in definitions.items()}
    if any(not support.any() for support in masks.values()):
        raise ValueError('Empty anatomical ROI')
    union_image = nib.Nifti1Image(union.astype('uint8'), common.affine)
    masker = NiftiMasker(mask_img=union_image, smoothing_fwhm=smoothing, standardize=None, detrend=False).fit()
    values = masker.transform(image)
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite BOLD')
    signals = np.column_stack([values[:, support].mean(axis=1) for support in masks.values()])
    del values
    mean = signals.mean(axis=0)
    if (mean <= 0).any():
        raise ValueError('Invalid ROI BOLD mean')
    signals = 100*(signals/mean-1)
    if not np.isfinite(signals).all():
        raise ValueError('Invalid percent-scaled ROI BOLD')
    return signals, list(masks)


def ensure_run_table(frame: pd.DataFrame, rois: list[str], visuals: list[str]) -> None:
    expected = {(roi, dim, mode, predictor) for roi in rois for dim in ['valence', 'arousal']
                for mode in ['emotion', 'joint'] for predictor in ([dim] if mode == 'emotion' else [dim, *visuals])}
    columns = ['roi', 'dimension', 'model', 'predictor']
    if frame.duplicated(columns).any() or set(frame[columns].itertuples(index=False, name=None)) != expected:
        raise ValueError('Invalid separated model coefficient grid')
    if not np.isfinite(frame[['beta_per_run_sd', 'beta_per_predictor_unit']]).all().all():
        raise ValueError('Invalid separated model coefficients')


def fit_subject(
    config_path: str,
    source_path: str,
    subject: str,
    output: str,
    cache_root: str,
    threads_per_worker: int | None = None,
) -> dict:
    options = yaml.safe_load(Path(config_path).read_text(encoding='utf-8'))
    configure_worker_threads(
        options.get('threads_per_worker', 1) if threads_per_worker is None else threads_per_worker
    )
    source_resolved = Path(source_path).resolve()
    project_root = source_resolved.parent.parent if source_resolved.parent.name == 'config' else source_resolved.parent
    cfg = load_settings(source_resolved)
    base = Path(cfg['paths']['output'])
    out_dir = Path(output).resolve()
    dest = out_dir / 'run_checkpoints'
    dest.mkdir(exist_ok=True)
    cache_dir = Path(cache_root).resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    extra_roots = {'<OUTPUT>': out_dir, '<ROI_CACHE>': cache_dir}
    runs = [r for r in discover(cfg) if r['subject'] == subject]
    provenance = base / 'anatomical_rois/provenance.json'
    definitions = json.loads(provenance.read_text(encoding='utf-8'))['labels']
    definitions = {name: definitions[name] for name in options['rois']}
    images, common, source_designs, _, trials, _ = load_subject(cfg, runs)
    segmentation_path = base / 'anatomical_rois' / f'{subject}_aparcaseg_MNI.nii.gz'
    segmentation = nib.load(segmentation_path)
    mask_hash = hashlib.sha256((common.get_fdata() > 0).astype('uint8').tobytes()).hexdigest()
    extraction_hash = hashlib.sha256(inspect.getsource(extract_signals).encode()).hexdigest()
    fit_hash = hashlib.sha256((inspect.getsource(single_designs)+inspect.getsource(fit_coefficients)).encode()).hexdigest()
    source_coefficients = pd.read_csv(project_root / options['reference_coefficients'], sep='\t', dtype={'run': str})
    completed = []
    for i, (item, image, trial) in enumerate(zip(runs, images, trials)):
        run_id = item['run']
        stem = f'{subject}_run-{run_id}'
        cache_file, cache_plan = cache_dir / f'{stem}.npz', cache_dir / f'{stem}.json'
        signal_inputs = dict(
            bold=large_signature(item['bold'], cfg=cfg, project_root=project_root, extra_roots=extra_roots),
            mask=large_signature(item['mask'], cfg=cfg, project_root=project_root, extra_roots=extra_roots),
            segmentation=small_signature(segmentation_path, cfg=cfg, project_root=project_root, extra_roots=extra_roots),
            common_mask_hash=mask_hash,
            smoothing=cfg['glm']['smoothing_fwhm'],
            labels=definitions,
            extraction_code_hash=extraction_hash,
            shape=list(image.shape),
        )
        coef_file, coef_plan = dest / f'{stem}.tsv', dest / f'{stem}.json'
        frozen_trials = base / 'events' / subject / f'run-{run_id}_trials.tsv'
        model_inputs = dict(
            signals=signal_inputs,
            trial=small_signature(frozen_trials, cfg=cfg, project_root=project_root, extra_roots=extra_roots),
            confounds=large_signature(item['confounds'], cfg=cfg, project_root=project_root, extra_roots=extra_roots),
            config=small_signature(source_resolved, cfg=cfg, project_root=project_root, extra_roots=extra_roots),
            fit_hash=fit_hash,
            design_hash={mode: hashlib.sha256(source_designs[mode][i].to_csv().encode()).hexdigest()
                         for mode in ['emotion', 'joint']},
        )
        if coef_file.exists() and coef_plan.exists():
            known = json.loads(coef_plan.read_text(encoding='utf-8'))
            if known['inputs'] != model_inputs or known['coefficient_sha256'] != signature(coef_file)['sha256']:
                raise ValueError(f'Stale/altered coefficient cache: {stem}; use a fresh output directory')
            frame = pd.read_csv(coef_file, sep='\t', dtype={'run': str})
            ensure_run_table(frame, options['rois'], options['visual_features'])
            completed.append(stem)
            print(f'{stem}: coefficient cache verified', flush=True)
            continue
        if cache_file.exists() or cache_plan.exists():
            if not cache_file.exists() or not cache_plan.exists():
                raise ValueError(f'Incomplete signal cache pair: {stem}')
            known = json.loads(cache_plan.read_text(encoding='utf-8'))
            if known['inputs'] != signal_inputs or known['signal_sha256'] != signature(cache_file)['sha256']:
                raise ValueError(f'Stale/altered signal cache: {stem}')
            with np.load(cache_file, allow_pickle=False) as archive:
                y = archive['signals']
                roi_names = archive['rois'].tolist()
            print(f'{stem}: using cached ROI BOLD', flush=True)
        else:
            print(f'{stem}: extracting ROI BOLD', flush=True)
            y, roi_names = extract_signals(image, common, segmentation, definitions, cfg['glm']['smoothing_fwhm'])
            temp = cache_file.with_name(cache_file.name+f'.{os.getpid()}.tmp.npz')
            np.savez_compressed(temp, signals=y, rois=np.asarray(roi_names, dtype='U40'))
            os.replace(temp, cache_file)
            write_atomic_json(cache_plan, dict(inputs=signal_inputs, signal_sha256=signature(cache_file)['sha256']))
        if roi_names != options['rois'] or y.shape != (image.shape[3], len(roi_names)):
            raise ValueError('Cached signal dimensions or ROI order differ')
        original = {mode: source_designs[mode][i] for mode in ['emotion', 'joint']}
        designs = single_designs(original, cfg, options['visual_features'])
        rows, diagnostics, reference = [], [], []
        for (dimension, mode), design in designs.items():
            betas = fit_coefficients(y, design, cfg['glm']['noise_model'])
            diagnostics.append(dict(subject=subject, run=run_id, dimension=dimension, model=mode,
                                    **check_design(design, cfg), other_dimension_present=False))
            save(design.rename_axis('frame_time').reset_index(), dest / f'{stem}_{dimension}_{mode}_design.tsv')
            for predictor in ([dimension] if mode == 'emotion' else [dimension, *options['visual_features']]):
                sd = float(trial[predictor].std(ddof=0))
                if sd <= 1e-12:
                    raise ValueError('Zero predictor SD')
                for j, roi in enumerate(roi_names):
                    beta = float(betas[design.columns.get_loc(predictor), j])
                    rows.append(dict(subject=subject, run=run_id, roi=roi, dimension=dimension, model=mode,
                                     predictor=predictor, run_predictor_sd=sd,
                                     beta_per_run_sd=beta, beta_per_predictor_unit=beta/sd))
        for mode, design in original.items():
            betas = fit_coefficients(y, design, cfg['glm']['noise_model'])
            for predictor in ['valence', 'arousal']:
                for j, roi in enumerate(roi_names):
                    beta = float(betas[design.columns.get_loc(predictor), j])
                    old = source_coefficients[(source_coefficients.subject==subject)&(source_coefficients.run==run_id)&
                                              (source_coefficients.roi==roi)&(source_coefficients.model==mode)&
                                              (source_coefficients.predictor==predictor)].beta_psc_per_run_sd
                    if len(old) != 1:
                        raise ValueError('Missing simultaneous-model reference coefficient')
                    reference.append(dict(subject=subject, run=run_id, roi=roi, model=mode, predictor=predictor,
                                          new_reference_beta=beta, saved_reference_beta=old.item(),
                                          absolute_difference=abs(beta-old.item())))
        frame = pd.DataFrame(rows)
        ensure_run_table(frame, options['rois'], options['visual_features'])
        if max(row['absolute_difference'] for row in reference) > 1e-5:
            raise ValueError(f'ROI extraction does not reproduce simultaneous-model reference: {stem}')
        temp = coef_file.with_name(coef_file.name + f'.{os.getpid()}.tmp')
        save(frame, temp)
        os.replace(temp, coef_file)
        save(pd.DataFrame(diagnostics), dest / f'{stem}_diagnostics.tsv')
        save(pd.DataFrame(reference), dest / f'{stem}_reference.tsv')
        write_atomic_json(coef_plan, dict(inputs=model_inputs, coefficient_sha256=signature(coef_file)['sha256']))
        completed.append(stem)
        print(f'{stem}: four single-emotion GLMs complete', flush=True)
        del y
        gc.collect()
    return dict(subject=subject, completed_runs=len(completed))


def test_effect(values: np.ndarray) -> dict:
    values = np.asarray(values, float)
    if not np.isfinite(values).all() or len(values) < 4:
        raise ValueError('Invalid group effect')
    mean, sd, n = float(values.mean()), float(values.std(ddof=1)), len(values)
    if sd <= 0:
        if mean != 0:
            raise ValueError('Deterministic nonzero group effect with zero variance; t-test undefined')
        return dict(n_subjects=n, mean=0.0, sd=0.0, t=0.0, df=n - 1, p_two_sided=1.0,
                    ci_low=0.0, ci_high=0.0, cohens_dz=0.0)
    t, p = stats.ttest_1samp(values, 0)
    half = stats.t.ppf(.975, n - 1) * sd / np.sqrt(n)
    return dict(n_subjects=n, mean=mean, sd=sd, t=float(t), df=n - 1, p_two_sided=float(p),
                ci_low=mean - half, ci_high=mean + half, cohens_dz=mean / sd)


def aggregate(options: dict, cfg: dict, root: Path, out: Path, expected_runs: list[dict]) -> None:
    frames, references, diagnostics, input_files = [], [], [], []
    extra_roots = {'<OUTPUT>': out}
    for item in expected_runs:
        stem = f'{item["subject"]}_run-{item["run"]}'
        folder = out / 'run_checkpoints'
        path = folder / f'{stem}.tsv'
        frame = pd.read_csv(path, sep='\t', dtype={'run': str})
        ensure_run_table(frame, options['rois'], options['visual_features'])
        checkpoint = json.loads((folder/f'{stem}.json').read_text(encoding='utf-8'))
        if checkpoint['coefficient_sha256'] != signature(path, project_root=root, extra_roots=extra_roots)['sha256']:
            raise ValueError(f'Coefficient checksum mismatch: {stem}')
        if set(frame.subject) != {item['subject']} or set(frame.run) != {item['run']}:
            raise ValueError(f'Coefficient subject/run mismatch: {stem}')
        recorded_bold = checkpoint['inputs']['signals']['bold']
        expected_bold = large_signature(item['bold'], cfg=cfg, project_root=root, extra_roots=extra_roots)
        if recorded_bold != expected_bold and recorded_bold != large_signature(item['bold']):
            raise ValueError(f'Source BOLD changed since fit: {stem}')
        frames.append(frame)
        references.append(pd.read_csv(folder / f'{stem}_reference.tsv', sep='\t'))
        diagnostics.append(pd.read_csv(folder / f'{stem}_diagnostics.tsv', sep='\t'))
        input_files.extend([path, folder/f'{stem}.json', folder/f'{stem}_reference.tsv', folder/f'{stem}_diagnostics.tsv'])
    data = pd.concat(frames, ignore_index=True)
    if data.subject.nunique() != options['expected_subjects'] or data.groupby(['subject', 'run']).ngroups != options['expected_runs']:
        raise ValueError('Incomplete full-cohort coefficient input')
    save(data, out / 'run_coefficients.tsv')
    reference = pd.concat(references, ignore_index=True)
    save(reference, out / 'simultaneous_reference_check.tsv')
    save(pd.concat(diagnostics, ignore_index=True), out / 'design_diagnostics.tsv')
    # Large mismatches would mean the new signal extraction is not comparable.
    if reference.absolute_difference.max() > 1e-5:
        raise ValueError(f'Extraction reference mismatch: max beta difference {reference.absolute_difference.max()}')
    # Average slopes within each participant before forming paired group contrasts.
    # Counting runs here as independent observations would inflate the sample size.
    emotion = data[data.predictor.eq(data.dimension)].copy()
    subject = emotion.groupby(['subject', 'roi', 'dimension', 'model'], as_index=False).beta_per_predictor_unit.mean()
    subject = subject.rename(columns={'beta_per_predictor_unit': 'beta_per_rating_point'})
    save(subject, out / 'subject_emotion_coefficients.tsv')
    effects = []
    for (roi, dimension), part in subject.groupby(['roi', 'dimension'], sort=True):
        paired = part.pivot(index='subject', columns='model', values='beta_per_rating_point')
        if len(paired) != options['expected_subjects'] or not np.isfinite(paired).all().all():
            raise ValueError('Invalid independent-subject contrast layout')
        for who, row in paired.iterrows():
            for effect, value in [('emotion', row.emotion), ('joint', row.joint), ('joint_minus_emotion', row.joint-row.emotion)]:
                effects.append(dict(subject=who, roi=roi, dimension=dimension, effect=effect, value=value))
    effects = pd.DataFrame(effects)
    save(effects, out / 'subject_effects.tsv')
    rows = [dict(roi=roi, dimension=dim, effect=effect, **test_effect(part.value.to_numpy()))
            for (roi, dim, effect), part in effects.groupby(['roi', 'dimension', 'effect'], sort=True)]
    group = pd.DataFrame(rows)
    if len(group) != options['inference']['primary_effect_family']:
        raise ValueError('Unexpected primary coefficient FDR family')
    group['q_bh_36'] = fdr(group.p_two_sided.to_numpy())
    save(group, out / 'group_emotion_effects.tsv')
    sensitivities = []
    for label, excluded in options['inference']['secondary_exclusions'].items():
        subset = effects[~effects.subject.isin(excluded)]
        current = pd.DataFrame([dict(cohort=label, roi=roi, dimension=dim, effect=effect,
                                     **test_effect(part.value.to_numpy()))
                                for (roi, dim, effect), part in subset.groupby(['roi', 'dimension', 'effect'], sort=True)])
        current['q_bh_36'] = fdr(current.p_two_sided.to_numpy())
        sensitivities.append(current)
    if sensitivities:
        save(pd.concat(sensitivities, ignore_index=True), out / 'group_cohort_sensitivity.tsv')
    visual = data[~data.predictor.eq(data.dimension)].groupby(['subject', 'roi', 'dimension', 'predictor'], as_index=False).beta_per_predictor_unit.mean()
    visual_group = pd.DataFrame([dict(roi=roi, dimension=dim, predictor=pred, **test_effect(part.beta_per_predictor_unit.to_numpy()))
                                for (roi, dim, pred), part in visual.groupby(['roi', 'dimension', 'predictor'], sort=True)])
    if len(visual_group) != 48:
        raise ValueError('Unexpected visual coefficient family')
    visual_group['q_bh_48'] = fdr(visual_group.p_two_sided.to_numpy())
    save(visual_group, out / 'group_visual_effects.tsv')
    # The existing stability functions operate on per-rating-point emotion slopes.
    raw = emotion.rename(columns={'beta_per_predictor_unit': 'beta_per_rating_point'})
    planned_runs = {'01', '02', '03', '04'}
    video_sets, people, extra, skipped, coverage_rows = {}, [], [], [], []
    for who, part in raw.groupby('subject', sort=True):
        runs = sorted(part.run.unique())
        if not set(runs).issubset(planned_runs):
            raise ValueError(f'Unexpected stability run identifier for {who}: {runs}')
        if runs == ['01', '02', '03', '04']:
            people.append(who)
            status_label, reason = 'included_primary_4run', 'four_complete_runs'
        elif len(runs) == 3:
            extra.append((who, runs))
            status_label, reason = 'included_supplementary_3run', 'three_runs_descriptive_only'
        else:
            skipped.append((who, runs))
            status_label, reason = 'skipped_insufficient_runs', 'fewer_than_three_runs_skipped'
        coverage_rows.append(dict(
            subject=who,
            n_runs=len(runs),
            runs=','.join(runs),
            primary_include=int(runs == ['01', '02', '03', '04']),
            supplementary_include=int(len(runs) == 3),
            status=status_label,
            reason=reason,
        ))
        for run_id in runs:
            path = Path(cfg['paths']['output']) / 'events' / who / f'run-{run_id}_trials.tsv'
            trial = pd.read_csv(path, sep='\t', dtype={'video_id': str})
            video_sets[(who, run_id)] = set(trial.video_id)
    if len(people) != options['expected_primary_stability_subjects']:
        raise ValueError('Unexpected primary stability sample size')
    halves, partitions = split_estimates(raw, people, equal_splits(['01', '02', '03', '04']), video_sets)
    stability_subject = subject_metrics(halves)
    stability_group = group_metrics(stability_subject, options['inference'], 12)
    split_icc, icc_summary, amplitude = reliability_and_amplitude(halves, options['inference'])
    stability_group = attach_icc_summary(stability_group, icc_summary)
    stability_dir = out / 'stability'
    stability_dir.mkdir(exist_ok=True)
    save(pd.DataFrame(coverage_rows), stability_dir / 'cohort_coverage.tsv')
    save(halves, stability_dir / 'split_half_coefficients.tsv')
    save(partitions, stability_dir / 'partition_audit.tsv')
    save(stability_subject, stability_dir / 'subject_stability.tsv')
    save(stability_group, stability_dir / 'group_stability.tsv')
    save(split_icc, stability_dir / 'split_icc.tsv')
    save(icc_summary, stability_dir / 'icc_summary.tsv')
    save(amplitude, stability_dir / 'beta_amplitude.tsv')
    metadata = pd.read_csv(Path(cfg['paths']['output'])/'metadata/stimulus_metadata.tsv', sep='\t', dtype={'video_id': str})
    save(stimulus_balance(partitions, metadata, ['valence', 'arousal', *options['visual_features']]), stability_dir/'stimulus_balance.tsv')
    supplementary = []
    for who, runs in extra:
        half, _ = split_estimates(raw, [who], [((r,), tuple(x for x in runs if x!=r)) for r in runs], video_sets)
        metrics = subject_metrics(half)
        metrics['design'] = '1_vs_2_descriptive_only'
        supplementary.append(metrics)
    if supplementary:
        save(pd.concat(supplementary, ignore_index=True), stability_dir/'supplementary_three_run.tsv')
    old_raw = pd.read_csv(root/options['reference_coefficients'], sep='\t', dtype={'run': str})
    old_raw = old_raw[old_raw.predictor.isin(['valence', 'arousal'])]
    scales = emotion[['subject', 'run', 'roi', 'model', 'predictor', 'run_predictor_sd']]
    old_raw = old_raw.merge(scales, on=['subject', 'run', 'roi', 'model', 'predictor'], validate='one_to_one')
    old_raw['beta_per_rating_point'] = old_raw.beta_psc_per_run_sd/old_raw.run_predictor_sd
    old_subject = old_raw.groupby(['subject', 'roi', 'predictor', 'model'], as_index=False).beta_per_rating_point.mean()
    comparison = subject.merge(old_subject, left_on=['subject', 'roi', 'dimension', 'model'],
                               right_on=['subject', 'roi', 'predictor', 'model'], validate='one_to_one', suffixes=('_single', '_simultaneous'))
    save(comparison, out/'single_vs_simultaneous_subjects.tsv')
    render_report(group, stability_group, out, float(reference.absolute_difference.max()))
    manifest_inputs = [
        signature(root / options['reference_coefficients'], cfg=cfg, project_root=root, extra_roots=extra_roots),
        *[signature(p, cfg=cfg, project_root=root, extra_roots=extra_roots) for p in input_files],
    ]
    outputs = {
        p.relative_to(out).as_posix(): signature(p, project_root=out)['sha256']
        for p in sorted(out.rglob('*'))
        if p.is_file() and p.suffix in ['.tsv', '.md', '.png'] and 'run_checkpoints' not in p.parts
    }
    write_json(out/'manifest.json', dict(status='complete', n_subjects=options['expected_subjects'], n_runs=options['expected_runs'],
                                         primary_coefficient_tests=36, stability_tests=12, n_stability_subjects=len(people),
                                         n_supplementary_three_run_subjects=len(extra), n_skipped_stability_subjects=len(skipped),
                                         source_reference_max_abs_difference=float(reference.absolute_difference.max()),
                                         inputs=manifest_inputs, outputs=outputs, interpretation=options['interpretation']))


def render_report(group: pd.DataFrame, stability: pd.DataFrame, out: Path, reference_error: float) -> None:
    """Write results for the fitted cohort, including paired model differences and ICC shifts."""
    lines = [
        "# Single-dimension ROI GLMs", "",
        f"Coefficient tests use {int(group.n_subjects.iloc[0])} participants. "
        "Coefficients are in units of percent-scaled ROI BOLD per rating point. "
        "Each run contributes equally within a participant.", "",
        f"Maximum discrepancy when refitting the reference V+A model: {reference_error:.3g}.", "",
        "| ROI | Dimension | Unadjusted beta | Adjusted beta | Paired change | BH q for change |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for (roi, dimension), rows in group.groupby(["roi", "dimension"]):
        effects = rows.set_index("effect")
        change = effects.loc["joint_minus_emotion"]
        lines.append(f"| {roi} | {dimension} | {effects.loc['emotion', 'mean']:.5g} "
                     f"| {effects.loc['joint', 'mean']:.5g} | {change['mean']:.5g} | {change.q_bh_36:.4g} |")
    lines.extend([
        "", "## Cross-run stability", "",
        f"Stability tests use {int(stability.n_subjects.iloc[0])} four-run participants. "
        "Positive Delta D values indicate smaller squared half-slope differences after adjustment, "
        "which must be interpreted jointly with scale-free Delta ICC(A,1) to distinguish "
        "reliability gains from slope shrinkage toward zero.", "",
        "| ROI | Predictor | Paired Delta D | BH q (Delta D) | Delta ICC(A,1) | 95% CI (Delta ICC) |",
        "|---|---|---:|---:|---:|---|",
    ])
    for row in stability.itertuples():
        lines.append(
            f"| {row.roi} | {row.predictor} | {row.mean_improvement:.5g} | {row.q_bh_12:.4g} | "
            f"{row.delta_mean_icc_a1:.4g} | [{row.delta_icc_a1_ci_low:.4g}, {row.delta_icc_a1_ci_high:.4g}] |"
        )
    lines.extend(["", "Each single-dimension coefficient includes variation shared with the omitted emotion dimension."])
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(
    config_path: Path,
    root: Path,
    output: Path | None = None,
    workers: int | None = None,
    subjects: list[str] | None = None,
    aggregate_only: bool = False,
    threads_per_worker: int | None = None,
) -> None:
    options = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    cfg = load_settings(root/options['source_config'])
    require_stage(cfg, 'events')
    require_stage(cfg, 'first_level')
    out = (root/output).resolve() if output else (root/options['output']).resolve()
    out.mkdir(parents=True, exist_ok=True)
    for name in ['run_checkpoints', 'stability']:
        (out/name).mkdir(exist_ok=True)
    extra_roots = {'<OUTPUT>': out}
    code_inputs = [config_path, Path(__file__), root/'scripts/run_single_emotion_glm.py', root/'src/emotion_fmri/va_stability.py',
                   root/options['source_config']]
    plan = dict(
        options=options,
        output=portable_path(out, cfg, project_root=root, extra_roots=extra_roots),
        code_inputs=[signature(p, cfg=cfg, project_root=root, extra_roots=extra_roots) for p in code_inputs],
    )
    plan_path = out/'analysis_plan.json'
    if plan_path.exists():
        if json.loads(plan_path.read_text(encoding='utf-8')) != plan:
            raise ValueError('Existing output has different code/config; use a new --output')
    else:
        write_json(plan_path,plan)
    runs = discover(cfg)
    everyone = sorted({r['subject'] for r in runs}, key=lambda x:int(x.split('-')[1]))
    if len(runs) != options['expected_runs'] or len(everyone) != options['expected_subjects']:
        raise ValueError('Unexpected cohort size')
    selected = everyone if not subjects else [s if s.startswith('sub-') else 'sub-'+s for s in subjects]
    if not set(selected).issubset(everyone):
        raise ValueError('Requested subject absent from cohort')
    state = dict(status='running', total_runs=len(runs), selected_subjects=selected)
    write_atomic_json(out/'state.json',state)
    if not aggregate_only:
        raw_workers = options.get('workers', 1) if workers is None else workers
        if isinstance(raw_workers, bool) or int(raw_workers) < 1:
            raise ValueError('workers must be a positive integer')
        n_workers = int(raw_workers)
        raw_threads = options.get('threads_per_worker', 1) if threads_per_worker is None else threads_per_worker
        threads = configure_worker_threads(raw_threads)
        jobs = [
            (
                str(config_path),
                str((root/options['source_config']).resolve()),
                who,
                str(out),
                str((root/options['roi_cache']).resolve()),
                threads,
            )
            for who in selected
        ]
        if n_workers == 1:
            for job in jobs:
                fit_subject(*job)
        else:
            with ProcessPoolExecutor(
                max_workers=n_workers,
                initializer=configure_worker_threads,
                initargs=(threads,),
            ) as pool:
                futures={pool.submit(fit_subject,*job):job[2] for job in jobs}
                for future in as_completed(futures):
                    finished=future.result()
                    state['last_completed_subject']=finished
                    write_atomic_json(out/'state.json',state)
                    print(f'Subject complete: {finished}',flush=True)
    complete = sum((out/'run_checkpoints'/f'{r["subject"]}_run-{r["run"]}.tsv').exists() for r in runs)
    state['completed_runs']=complete
    if complete != len(runs):
        state['status']='pilot_complete' if subjects else 'incomplete'
        write_atomic_json(out/'state.json',state)
        print(f'Partial run complete: {complete}/{len(runs)} checkpoints; group analysis deferred',flush=True)
        return
    print('All runs complete; aggregating separated-emotion effects and stability',flush=True)
    aggregate(options,cfg,root,out,runs)
    state['status']='complete'
    write_atomic_json(out/'state.json',state)
    print(f'Complete: {out}',flush=True)
