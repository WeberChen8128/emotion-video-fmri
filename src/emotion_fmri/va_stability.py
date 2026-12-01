"""Cross-run stability of emotion slopes before/after visual adjustment.

The primary sampling unit is the participant, not a split or trial. This evaluates
two estimators on fixed videos and is not a test of causal validity or test-retest
reliability. Source slopes are transformed algebraically, not refitted to outcomes.
"""
from __future__ import annotations

import hashlib
import json
import platform
from itertools import combinations
from pathlib import Path

from typing import Mapping

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from .va import PROJECT_ROOT, portable_path


def signature(
    path: Path,
    *,
    cfg: Mapping[str, object] | None = None,
    project_root: Path | None = PROJECT_ROOT,
    extra_roots: Mapping[str, str | Path] | None = None,
) -> dict:
    path = Path(path)
    return dict(
        path=portable_path(path, cfg, project_root=project_root, extra_roots=extra_roots),
        size=path.stat().st_size,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def save(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, sep='\t', index=False, float_format='%.12g')


def read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep='\t', dtype={'subject': str, 'run': str, 'video_id': str})


def normalize_run(values: pd.Series) -> pd.Series:
    if values.isna().any() or not values.str.fullmatch(r'\d+').all():
        raise ValueError('Missing or invalid run identifier')
    return values.map(lambda value: str(int(value)).zfill(2))


def raw_slopes(beta: np.ndarray, sd: np.ndarray) -> np.ndarray:
    beta, sd = np.asarray(beta, float), np.asarray(sd, float)
    if not np.isfinite(beta).all() or not np.isfinite(sd).all() or (sd <= 1e-12).any():
        raise ValueError('Nonfinite coefficient or invalid predictor SD')
    # A one-point increase is 1 / SD units on a run-standardized design column.
    return beta / sd


def equal_splits(runs: list[str]) -> list[tuple[tuple[str, ...], tuple[str, ...]]]:
    if len(runs) != 4 or len(set(runs)) != 4:
        raise ValueError('Primary analysis requires four distinct runs')
    runs = sorted(runs)
    # Fix the first run in A to avoid counting A/B and B/A twice.
    return [(a, tuple(r for r in runs if r not in a))
            for a in combinations(runs, 2) if runs[0] in a]


def fdr(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('Invalid p-values; cannot silently shrink the FDR family')
    return stats.false_discovery_control(p, method='bh')


def icc(x: np.ndarray, agreement: bool = True) -> np.ndarray:
    """Two-way single-measure ICC(A,1) or ICC(C,1); final axes are subjects, halves.

    Allows batched/bootstrap arrays, retains negative ICC, returns NaN if undefined.
    ICCs are secondary/descriptive because these are different video sets, not retests.
    """
    x = np.asarray(x, float)
    n, k = x.shape[-2:]
    if n < 3 or k != 2 or not np.isfinite(x).all():
        raise ValueError('ICC requires >=3 subjects and exactly two finite measurements')
    row, col = x.mean(axis=-1, keepdims=True), x.mean(axis=-2, keepdims=True)
    grand = x.mean(axis=(-2, -1), keepdims=True)
    msr = k * ((row - grand) ** 2).sum(axis=(-2, -1)) / (n - 1)
    msc = n * ((col - grand) ** 2).sum(axis=(-2, -1)) / (k - 1)
    mse = ((x - row - col + grand) ** 2).sum(axis=(-2, -1)) / ((n - 1) * (k - 1))
    denominator = msr + (k - 1) * mse
    if agreement:
        denominator = denominator + k * (msc - mse) / n
    result = np.full_like(denominator, np.nan, dtype=float)
    np.divide(msr - mse, denominator, out=result, where=np.abs(denominator) > 1e-24)
    return result


def validate_and_convert(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict, list[Path], dict]:
    paths = cfg['paths']
    source = read(paths['coefficients'])
    required = ['subject', 'run', 'roi', 'model', 'predictor', 'beta_psc_per_run_sd']
    if not set(required).issubset(source) or source.empty:
        raise ValueError('Missing coefficient columns or empty source')
    source['run'] = normalize_run(source.run)
    keys = ['subject', 'run', 'roi', 'model', 'predictor']
    if source.duplicated(keys).any() or not np.isfinite(source.beta_psc_per_run_sd).all():
        raise ValueError('Duplicate or nonfinite source coefficient')
    rois = cfg['rois']
    emotions, visuals = cfg['emotion_predictors'], cfg['visual_predictors']
    expected_keys = {(roi, model, predictor) for roi in rois for model in cfg['models']
                     for predictor in (emotions if model == 'emotion' else emotions + visuals)}
    cohort = read(paths['cohort'])
    cohort['run'] = normalize_run(cohort.run)
    if cohort.duplicated(['subject', 'run']).any():
        raise ValueError('Duplicate cohort run')
    selected = cohort[pd.to_numeric(cohort.include, errors='raise').eq(1)]
    expected_runs = set(selected[['subject', 'run']].itertuples(index=False, name=None))
    groups = list(source.groupby(['subject', 'run'], sort=True))
    actual_runs = {key for key, _ in groups}
    if actual_runs != expected_runs or len(groups) != cfg['expected_runs']:
        raise ValueError('Coefficient run set differs from included cohort')
    if source.subject.nunique() != cfg['expected_subjects']:
        raise ValueError('Unexpected number of subjects')
    metadata = read(paths['metadata'])
    predictors = emotions + visuals
    if metadata.video_id.duplicated().any() or not np.isfinite(metadata[predictors]).all().all():
        raise ValueError('Invalid frozen stimulus metadata')
    input_paths = [paths[name] for name in ['coefficients', 'cohort', 'metadata', 'source_config', 'source_script']]
    scaling_rows, trial_parts = [], []
    coverage = []
    all_video_sets = {}
    primary_runs = set(cfg['primary_runs'])
    for (subject, run), frame in groups:
        if set(frame[['roi', 'model', 'predictor']].itertuples(index=False, name=None)) != expected_keys:
            raise ValueError(f'Incomplete model/ROI/predictor grid: {subject}/{run}')
        checkpoint = paths['checkpoints'] / f'{subject}_run-{run}.tsv'
        cached = read(checkpoint)
        cached['run'] = normalize_run(cached.run)
        pd.testing.assert_frame_equal(frame[required].sort_values(keys).reset_index(drop=True),
                                      cached[required].sort_values(keys).reset_index(drop=True),
                                      check_dtype=False, check_exact=False, rtol=1e-10, atol=1e-12)
        input_paths.append(checkpoint)
        event_dir = paths['events'] / subject
        trial_path, scale_path = event_dir / f'run-{run}_trials.tsv', event_dir / f'run-{run}_scaling.tsv'
        trial, scale = read(trial_path), read(scale_path)
        if len(trial) != cfg['expected_trials_per_run'] or trial.video_id.duplicated().any():
            raise ValueError(f'Invalid trial count or repeated video in {subject}/{run}')
        if not np.allclose(trial.duration, cfg['expected_duration_seconds'], atol=1e-9, rtol=0):
            raise ValueError('Unexpected video event duration')
        if not np.isfinite(trial[['onset', 'duration', *predictors]]).all().all():
            raise ValueError('Invalid trial numeric value')
        ordered = trial.onset.to_numpy()
        if (ordered < 0).any() or (np.diff(ordered) <= 0).any():
            raise ValueError('Invalid event ordering')
        matched = trial[['video_id', *predictors]].merge(metadata[['video_id', *predictors]],
                                                       on='video_id', validate='one_to_one', indicator=True,
                                                       suffixes=('_trial', '_meta'))
        if not matched._merge.eq('both').all():
            raise ValueError('Trial video missing from metadata')
        for predictor in predictors:
            if not np.allclose(matched[predictor + '_trial'], matched[predictor + '_meta'], atol=1e-10, rtol=1e-10):
                raise ValueError('Trial predictors differ from frozen metadata')
        if scale.predictor.duplicated().any() or set(scale.predictor) != set(predictors):
            raise ValueError('Unexpected scaling table')
        for predictor in predictors:
            values = trial[predictor].to_numpy(float)
            mean, sd = float(values.mean()), float(values.std(ddof=0))
            recorded = scale[scale.predictor.eq(predictor)].iloc[0]
            if sd <= 1e-12 or recorded.ddof != 0 or not np.allclose([mean, sd], [recorded['mean'], recorded.sd], atol=1e-10, rtol=1e-10):
                raise ValueError(f'Scaling mismatch: {subject}/{run}/{predictor}')
            scaling_rows.append(dict(subject=subject, run=run, predictor=predictor,
                                     mean=mean, sd=sd, ddof=0))
        for model in cfg['models']:
            event_path = event_dir / f'run-{run}_{model}_events.tsv'
            events = read(event_path)
            names = ['video', *emotions, *(visuals if model == 'joint' else [])]
            if set(events.trial_type) != set(names) or len(events) != len(trial) * len(names):
                raise ValueError('Unexpected source event model; cannot reuse coefficients')
            for name in names:
                block = events[events.trial_type.eq(name)]
                expected = np.ones(len(trial)) if name == 'video' else (
                    trial[name].to_numpy() - trial[name].mean()) / trial[name].std(ddof=0)
                if not np.allclose(block[['onset', 'duration']], trial[['onset', 'duration']], atol=1e-10, rtol=0):
                    raise ValueError('Source event timing mismatch')
                if not np.allclose(block.modulation, expected, atol=1e-9, rtol=1e-9):
                    raise ValueError('Source event modulation mismatch')
            input_paths.append(event_path)
        trial['subject'], trial['run'] = subject, run
        trial_parts.append(trial[['subject', 'run', 'video_id', *emotions]])
        all_video_sets[(subject, run)] = set(trial.video_id)
        input_paths += [trial_path, scale_path]
    primary_subjects = []
    supplementary_subjects = []
    skipped_subjects = []
    for subject, part in source.groupby('subject', sort=True):
        runs = set(part.run)
        if not runs.issubset(primary_runs):
            raise ValueError(f'Unexpected run outside planned set: {subject}')
        combined = [v for run in sorted(runs) for v in all_video_sets[(subject, run)]]
        if len(set(combined)) != len(combined):
            raise ValueError(f'Videos repeat across runs within {subject}; split independence differs from plan')
        primary = runs == primary_runs
        supplementary = (not primary) and len(runs) == 3
        if primary:
            primary_subjects.append(subject)
            status_label = 'included_primary_4run'
            reason = 'four_complete_runs'
        elif supplementary:
            supplementary_subjects.append(subject)
            status_label = 'included_supplementary_3run'
            reason = 'three_runs_descriptive_only'
        else:
            skipped_subjects.append(subject)
            status_label = 'skipped_insufficient_runs'
            reason = 'fewer_than_three_runs_skipped'
        coverage.append(dict(
            subject=subject,
            n_runs=len(runs),
            runs=','.join(sorted(runs)),
            primary_include=int(primary),
            supplementary_include=int(supplementary),
            status=status_label,
            reason=reason,
        ))
    if len(primary_subjects) != cfg['expected_primary_subjects']:
        raise ValueError('Unexpected primary cohort; update the plan explicitly')
    scaling = pd.DataFrame(scaling_rows)
    raw = source[source.predictor.isin(emotions)].merge(scaling, on=['subject', 'run', 'predictor'], validate='many_to_one')
    raw['beta_per_rating_point'] = raw_slopes(raw.beta_psc_per_run_sd.to_numpy(), raw.sd.to_numpy())
    if 'beta_per_predictor_unit' in raw.columns:
        if not np.allclose(raw['beta_per_predictor_unit'].to_numpy(dtype=float), raw['beta_per_rating_point'].to_numpy(dtype=float), rtol=1e-9, atol=1e-12):
            raise ValueError('Source beta_per_predictor_unit disagrees with rescaled beta_psc_per_run_sd / sd')
    audit = dict(
        subjects=source.subject.nunique(),
        runs=len(groups),
        source_coefficients=len(source),
        emotion_coefficients=len(raw),
        primary_subjects=len(primary_subjects),
        supplementary_three_run_subjects=len(supplementary_subjects),
        skipped_insufficient_run_subjects=len(skipped_subjects),
        skipped_subjects=skipped_subjects,
        primary_runs=cfg['primary_runs'],
        events_and_scaling_verified=True,
        source_checkpoints_verified=True,
        within_subject_video_overlap=0,
        coefficient_transform='beta_per_rating_point = beta_psc_per_run_sd / predictor_run_sd',
        response_units='GLM beta on 100*(ROI_BOLD/run_temporal_mean - 1); not HRF peak PSC',
        cache_limitation='Source run GLM cache has no immutable fit-time manifest; current checkpoints, event tables and source files are checked and hashed, not a new BOLD refit.',
    )
    return raw, scaling, pd.DataFrame(coverage), audit, input_paths, all_video_sets


def split_estimates(raw: pd.DataFrame, subjects: list[str], splits: list, video_sets: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, partition_rows = [], []
    for subject in subjects:
        for split_id, (a, b) in enumerate(splits, 1):
            videos_a = set().union(*(video_sets[(subject, r)] for r in a))
            videos_b = set().union(*(video_sets[(subject, r)] for r in b))
            if videos_a & videos_b:
                raise ValueError('Overlapping videos in the two halves')
            partition_rows.append(dict(subject=subject, split=split_id, runs_a=','.join(a), runs_b=','.join(b),
                                       n_videos_a=len(videos_a), n_videos_b=len(videos_b), overlap=0,
                                       video_ids_a=','.join(sorted(videos_a)), video_ids_b=','.join(sorted(videos_b))))
        for (roi, predictor, model), part in raw[raw.subject.eq(subject)].groupby(['roi', 'predictor', 'model'], sort=True):
            indexed = part.set_index('run').beta_per_rating_point
            for split_id, (a, b) in enumerate(splits, 1):
                beta_a, beta_b = float(indexed.loc[list(a)].mean()), float(indexed.loc[list(b)].mean())
                rows.append(dict(subject=subject, roi=roi, predictor=predictor, model=model, split=split_id,
                                 beta_a=beta_a, beta_b=beta_b, half_difference=beta_a-beta_b,
                                 squared_difference=(beta_a-beta_b)**2,
                                 same_sign=int(beta_a*beta_b > 0)))
    return pd.DataFrame(rows), pd.DataFrame(partition_rows)


def subject_metrics(halves: pd.DataFrame) -> pd.DataFrame:
    keys = ['subject', 'roi', 'predictor']
    summary = halves.groupby([*keys, 'model'], as_index=False).agg(
        d=('squared_difference', 'mean'), sign_agreement=('same_sign', 'mean'))
    before = summary[summary.model.eq('emotion')].drop(columns='model')
    after = summary[summary.model.eq('joint')].drop(columns='model')
    merged = before.merge(after, on=keys, validate='one_to_one', suffixes=('_emotion', '_joint'))
    merged['improvement'] = merged.d_emotion - merged.d_joint
    merged['relative_improvement'] = np.where(merged.d_emotion > 1e-20, merged.improvement / merged.d_emotion, np.nan)
    merged['n_splits'] = halves.groupby(keys).split.nunique().reindex(pd.MultiIndex.from_frame(merged[keys])).to_numpy()
    return merged


def stimulus_balance(partitions: pd.DataFrame, metadata: pd.DataFrame, predictors: list[str]) -> pd.DataFrame:
    indexed = metadata.set_index('video_id')
    rows = []
    for part in partitions.itertuples():
        a = indexed.loc[part.video_ids_a.split(',')]
        b = indexed.loc[part.video_ids_b.split(',')]
        for name in predictors:
            pooled = np.sqrt((a[name].var(ddof=1) + b[name].var(ddof=1)) / 2)
            rows.append(dict(subject=part.subject, split=part.split, predictor=name,
                             n_a=len(a), n_b=len(b), mean_a=a[name].mean(), mean_b=b[name].mean(),
                             sd_a=a[name].std(ddof=0), sd_b=b[name].std(ddof=0),
                             min_a=a[name].min(), max_a=a[name].max(), min_b=b[name].min(), max_b=b[name].max(),
                             standardized_mean_difference=(a[name].mean()-b[name].mean())/pooled if pooled > 0 else np.nan,
                             valence_arousal_r_a=a.valence.corr(a.arousal), valence_arousal_r_b=b.valence.corr(b.arousal)))
    return pd.DataFrame(rows)


def group_metrics(subjects: pd.DataFrame, settings: dict, expected_cells: int) -> pd.DataFrame:
    """Paired t on subject-level Delta D; paired subject bootstrap; sign-flip sensitivity."""
    keys = ['roi', 'predictor']
    identities = sorted(set(subjects[keys].itertuples(index=False, name=None)))
    people = sorted(subjects.subject.unique())
    if len(identities) != expected_cells or len(people) < 4:
        raise ValueError('Unexpected endpoint family or insufficient subjects')
    if subjects.duplicated(['subject', *keys]).any():
        raise ValueError('Subject counted more than once in an inference cell')
    cells = [subjects[(subjects.roi == roi) & (subjects.predictor == pred)].set_index('subject').loc[people]
             for roi, pred in identities]
    before = np.column_stack([part.d_emotion for part in cells])
    after = np.column_stack([part.d_joint for part in cells])
    values = before - after
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite stability metric')
    n, count = values.shape
    rng = np.random.default_rng(settings['seed'])
    indices = rng.integers(0, n, size=(settings['bootstrap_samples'], n))
    boot = values[indices].mean(axis=1)
    ci = np.quantile(boot, [.025, .975], axis=0)
    means, sd = values.mean(axis=0), values.std(axis=0, ddof=1)
    t, p = np.zeros(count), np.ones(count)
    variable = sd > 0
    t[variable] = means[variable] / (sd[variable] / np.sqrt(n))
    p[variable] = 2 * stats.t.sf(np.abs(t[variable]), n-1)
    if np.any(~variable & (means != 0)):
        raise ValueError('Nonzero deterministic improvement; inferential t test undefined')
    # Swapping method labels within subject equals flipping Delta's sign. This is
    # a sensitivity test under symmetric/exchangeable paired differences, not randomization.
    exceed = np.zeros(count, dtype=int)
    total = settings['sign_flip_samples']
    for start in range(0, total, 2048):
        signs = 2*rng.integers(0, 2, size=(min(2048, total-start), n, 1))-1
        null_mean = (values[None, :, :] * signs).mean(axis=1)
        exceed += (np.abs(null_mean) >= np.abs(means)[None, :] - 1e-15).sum(axis=0)
    p_flip = (exceed + 1) / (total + 1)
    q, q_flip = fdr(p), fdr(p_flip)
    loo = (values.sum(axis=0)[None, :] - values) / (n-1)
    rows = []
    for j, (roi, predictor) in enumerate(identities):
        rows.append(dict(roi=roi, predictor=predictor, n_subjects=n, n_splits_per_subject=int(cells[j].n_splits.iloc[0]),
                         mean_d_emotion=float(before[:, j].mean()), mean_d_joint=float(after[:, j].mean()),
                         mean_improvement=float(means[j]), sd_improvement=float(sd[j]),
                         relative_reduction_of_mean_d=float(means[j]/before[:, j].mean()) if before[:, j].mean() > 1e-20 else np.nan,
                         ci_low=float(ci[0, j]), ci_high=float(ci[1, j]), t=float(t[j]), df=n-1,
                         p_two_sided=float(p[j]), q_bh_12=float(q[j]),
                         p_sign_flip_two_sided=float(p_flip[j]), q_sign_flip_bh_12=float(q_flip[j]),
                         n_improved_subjects=int((values[:, j] > 0).sum()),
                         proportion_improved=float((values[:, j] > 0).mean()),
                         loo_min_mean=float(loo[:, j].min()), loo_max_mean=float(loo[:, j].max()),
                         significant_improvement=bool(means[j] > 0 and q[j] < settings['alpha']),
                         significant_worsening=bool(means[j] < 0 and q[j] < settings['alpha'])))
    return pd.DataFrame(rows)


def reliability_and_amplitude(halves: pd.DataFrame, settings: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    split_rows, icc_rows, amplitude_rows = [], [], []
    people = sorted(halves.subject.unique())
    rng = np.random.default_rng(settings['seed'] + 1)
    indices = rng.integers(0, len(people), size=(settings['bootstrap_samples'], len(people)))
    for (roi, predictor), group in halves.groupby(['roi', 'predictor'], sort=True):
        matrices = {}
        for model in ['emotion', 'joint']:
            current = group[group.model.eq(model)]
            stack = []
            for split, part in current.groupby('split', sort=True):
                data = part.set_index('subject').loc[people, ['beta_a', 'beta_b']].to_numpy()
                stack.append(data)
                split_rows.append(dict(roi=roi, predictor=predictor, model=model, split=split,
                                       n_subjects=len(people), icc_a1=float(icc(data)),
                                       icc_c1=float(icc(data, False))))
            matrices[model] = np.stack(stack)
            # Each half equally sized, so their mean is the four-run mean. The
            # three partitions repeat this mean; collapse to one value per person.
            beta = matrices[model].mean(axis=(0, 2))
            rms = np.sqrt((matrices[model]**2).mean(axis=(0, 2)))
            mean_ci = np.quantile(beta[indices].mean(axis=1), [.025, .975])
            amplitude_rows.append(dict(roi=roi, predictor=predictor, model=model,
                                       mean_beta=float(beta.mean()), mean_beta_ci_low=float(mean_ci[0]),
                                       mean_beta_ci_high=float(mean_ci[1]),
                                       mean_abs_beta=float(np.abs(beta).mean()), mean_half_beta_rms=float(rms.mean()),
                                       half_sign_agreement=float(current.same_sign.mean()), n_subjects=len(people)))
        original = {m: icc(x).mean() for m, x in matrices.items()}
        bootstrap = {}
        for model, data in matrices.items():
            # shape: bootstrap, split, subject, half; each resample uses the same
            # people for all methods and partitions.
            sampled = data[:, indices, :].transpose(1, 0, 2, 3)
            bootstrap[model] = icc(sampled).mean(axis=1)
        delta = bootstrap['joint'] - bootstrap['emotion']
        valid = np.isfinite(delta)
        bounds = np.quantile(delta[valid], [.025, .975]) if valid.any() else [np.nan, np.nan]
        icc_rows.append(dict(roi=roi, predictor=predictor, mean_icc_a1_emotion=float(original['emotion']),
                             mean_icc_a1_joint=float(original['joint']),
                             delta_mean_icc_a1=float(original['joint'] - original['emotion']),
                             delta_ci_low=float(bounds[0]), delta_ci_high=float(bounds[1]),
                             finite_bootstrap_fraction=float(valid.mean()), inference='secondary_descriptive_no_p_values'))
    return pd.DataFrame(split_rows), pd.DataFrame(icc_rows), pd.DataFrame(amplitude_rows)


def attach_icc_summary(group: pd.DataFrame, icc_summary: pd.DataFrame) -> pd.DataFrame:
    """Merge scale-free ICC(A,1) changes onto the primary dispersion summary table."""
    icc_cols = icc_summary[
        ['roi', 'predictor', 'mean_icc_a1_emotion', 'mean_icc_a1_joint', 'delta_mean_icc_a1', 'delta_ci_low', 'delta_ci_high']
    ].rename(columns={'delta_ci_low': 'delta_icc_a1_ci_low', 'delta_ci_high': 'delta_icc_a1_ci_high'})
    return group.merge(icc_cols, on=['roi', 'predictor'], how='left', validate='one_to_one')


def make_plot(group: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    data = group.sort_values(['roi', 'predictor']).reset_index(drop=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.7), sharey=True, constrained_layout=True)
    y = np.arange(len(data))
    labels = [f'{r.roi} / {r.predictor}' for r in data.itertuples()]
    axes[0].scatter(data.mean_d_emotion, y-.10, label='V + A', marker='o', color='#475569')
    axes[0].scatter(data.mean_d_joint, y+.10, label='V + A + visual', marker='s', color='#2563eb')
    axes[0].set_yticks(y, labels)
    axes[0].set_xlabel('Mean squared half-difference')
    axes[0].set_title('Coefficient inconsistency (lower is better)')
    axes[0].legend(loc='best', fontsize=8)
    for j, row in enumerate(data.itertuples()):
        color = '#15803d' if row.mean_improvement > 0 else '#b91c1c'
        axes[1].plot([row.ci_low, row.ci_high], [j, j], color=color, linewidth=2)
        significant = row.significant_improvement or row.significant_worsening
        axes[1].scatter(row.mean_improvement, j, color=color, marker='s' if significant else 'o')
    axes[1].axvline(0, color='#64748b', linewidth=1)
    axes[1].set_title('Paired improvement; 95% subject bootstrap CI')
    axes[1].set_xlabel('D(V + A) - D(V + A + visual)')
    for ax in axes:
        ax.ticklabel_format(axis='x', style='sci', scilimits=(0, 0))
        ax.grid(axis='x', alpha=.18)
    axes[0].invert_yaxis()
    fig.suptitle(f'Exploratory internal stability | {int(data.n_subjects.iloc[0])} subjects | 3 partitions per subject\n'
                 'Coefficient units: GLM beta on percent-scaled BOLD per rating point; squares: BH q < .05', fontsize=10)
    fig.savefig(out / 'stability_overview.png', dpi=180)
    plt.close(fig)


def report(group: pd.DataFrame, audit: dict, out: Path) -> None:
    """Summarize primary dispersion tests jointly with scale-free ICC(A,1) shifts."""
    improved = int(group.significant_improvement.sum())
    worsened = int(group.significant_worsening.sum())
    skipped_note = (
        f" ({audit.get('skipped_insufficient_run_subjects', 0)} participants with <3 runs skipped)"
        if audit.get('skipped_insufficient_run_subjects', 0)
        else ""
    )
    lines = [
        "# Stability of V/A slopes across runs", "",
        f"The primary analysis includes {audit['primary_subjects']} four-run participants "
        f"from a cohort of {audit['subjects']} participants and {audit['runs']} runs{skipped_note}.", "",
        "Each coefficient is measured on percent-scaled ROI BOLD per rating point. "
        "Within a participant, D averages the squared difference between half-slopes "
        "over all three unique 2+2 partitions. Because D is unnormalized, attenuating "
        "slope magnitude toward zero mechanically lowers D; interpret changes in D "
        "jointly with scale-free absolute-agreement ICC(A,1) and beta amplitude.", "",
        f"Two-sided participant-level tests on D with BH correction across 12 tests identified "
        f"{improved} reductions and {worsened} increases in squared half-difference.", "",
        "| ROI | Predictor | Mean D before | Mean D after | Paired Delta D | 95% CI (Delta D) | BH q | Delta ICC(A,1) | 95% CI (Delta ICC) |",
        "|---|---|---:|---:|---:|---|---:|---:|---|",
    ]
    for row in group.itertuples():
        delta_icc = getattr(row, 'delta_mean_icc_a1', np.nan)
        icc_lo = getattr(row, 'delta_icc_a1_ci_low', np.nan)
        icc_hi = getattr(row, 'delta_icc_a1_ci_high', np.nan)
        lines.append(
            f"| {row.roi} | {row.predictor} | {row.mean_d_emotion:.5g} | "
            f"{row.mean_d_joint:.5g} | {row.mean_improvement:.5g} | "
            f"[{row.ci_low:.5g}, {row.ci_high:.5g}] | {row.q_bh_12:.4g} | "
            f"{delta_icc:.4g} | [{icc_lo:.4g}, {icc_hi:.4g}] |"
        )
    lines.extend(["", "Intervals are unadjusted participant-level bootstrap intervals. "
                  "All partitions reuse the same four runs and are aggregated within participant. "
                  "Each run contains different videos. Inference is conditional on these stimuli.",
                  "", "The group table includes a secondary sign-flip test, ICC(A,1) shifts, "
                  "and companion tables for coefficient amplitude and stimulus balance."])
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(config_path: Path, root: Path, output: Path | None = None, preflight_only: bool = False) -> Path:
    cfg = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    if cfg.get('schema_version') != 1 or cfg['models'] != ['emotion', 'joint']:
        raise ValueError('Unsupported model specification')
    if len(set(cfg['rois'])) != 6 or cfg['emotion_predictors'] != ['valence', 'arousal']:
        raise ValueError('Expected six distinct planned ROIs and V/A')
    if len(set(cfg['visual_predictors'])) != 4:
        raise ValueError('Expected four distinct visual features')
    inference = cfg['inference']
    if inference['primary_test'] != 'two_sided_subject_t' or inference['correction'] != 'bh_12':
        raise ValueError('Unsupported primary inference')
    if inference['bootstrap_samples'] < 1000 or inference['sign_flip_samples'] < 1000:
        raise ValueError('At least 1000 resamples required')
    cfg['paths'] = {name: (root / path).resolve() for name, path in cfg['paths'].items()}
    out = ((root / output).resolve() if output else cfg['paths']['output'])
    protected = [p for name, p in cfg['paths'].items() if name != 'output']
    if any(out == p or out in p.parents or (p.is_dir() and p in out.parents) for p in protected):
        raise ValueError('Output must be separate from source input paths')
    extra_roots = {
        '<OUTPUT>': out,
        **{f'<paths.{key}>': value for key, value in cfg['paths'].items()},
    }
    effective = {
        **cfg,
        'paths': {
            key: portable_path(value, project_root=root, extra_roots=extra_roots)
            for key, value in cfg['paths'].items()
        },
    }
    effective['paths']['output'] = portable_path(out, project_root=root, extra_roots=extra_roots)
    raw, scaling, coverage, audit, inputs, video_sets = validate_and_convert(cfg)
    inputs += [config_path, Path(__file__).resolve(), root / 'scripts/run_va_stability.py']
    input_signatures = [
        signature(path, project_root=root, extra_roots=extra_roots)
        for path in sorted(set(inputs))
    ]
    plan = dict(configuration=effective, inputs=input_signatures)
    if out.exists() and any(out.iterdir()):
        old_plan = out / 'analysis_plan.json'
        if not old_plan.exists() or json.loads(old_plan.read_text(encoding='utf-8')) != plan:
            raise ValueError('Existing output uses a different plan/input/code; choose --output with a new directory')
        manifest_path = out / 'manifest.json'
        if manifest_path.exists():
            old_manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
            if old_manifest.get('status') == 'complete':
                if any(signature(out / name)['sha256'] != expected for name, expected in old_manifest['outputs'].items()):
                    raise ValueError('Completed output checksum mismatch; choose a new output directory')
                print(f'Complete cached analysis verified: {out}', flush=True)
                return out
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / 'analysis_plan.json', plan)
    write_json(out / 'input_audit.json', audit)
    save(raw, out / 'source_run_coefficients.tsv')
    save(scaling, out / 'scaling_audit.tsv')
    save(coverage, out / 'cohort.tsv')
    print(f'Input validation complete: {audit["subjects"]} subjects, {audit["runs"]} runs; {audit["primary_subjects"]} primary subjects', flush=True)
    if preflight_only:
        return out
    splits = equal_splits(cfg['primary_runs'])
    people = coverage.loc[coverage.primary_include.eq(1), 'subject'].tolist()
    halves, partitions = split_estimates(raw, people, splits, video_sets)
    subject = subject_metrics(halves)
    if len(subject) != len(people)*12 or not subject.n_splits.eq(3).all():
        raise ValueError('Invalid primary inference layout')
    save(halves, out / 'split_half_coefficients.tsv')
    save(partitions, out / 'partition_audit.tsv')
    save(stimulus_balance(partitions, read(cfg['paths']['metadata']), cfg['emotion_predictors'] + cfg['visual_predictors']),
         out / 'partition_stimulus_balance.tsv')
    reference = raw[raw.subject.isin(people)].groupby(['subject', 'roi', 'predictor', 'model']).beta_per_rating_point.var(ddof=1)
    actual = halves.groupby(['subject', 'roi', 'predictor', 'model']).squared_difference.mean()
    if not np.allclose(reference.sort_index(), actual.sort_index(), rtol=1e-9, atol=1e-20):
        raise ValueError('Split metric does not equal four-run sample variance')
    save(subject, out / 'subject_stability.tsv')
    group = group_metrics(subject, inference, 12)
    print('Primary paired inference complete; computing secondary ICC and amplitude checks', flush=True)
    split_icc, group_icc, amplitude = reliability_and_amplitude(halves, inference)
    group = attach_icc_summary(group, group_icc)
    save(group, out / 'group_stability.tsv')
    save(split_icc, out / 'split_icc.tsv')
    save(group_icc, out / 'icc_summary.tsv')
    save(amplitude, out / 'beta_amplitude.tsv')
    supplementary, supplementary_halves = [], []
    for who in coverage.loc[coverage.supplementary_include.eq(1), 'subject']:
        runs = sorted(raw.loc[raw.subject.eq(who), 'run'].unique())
        triplets = [((r,), tuple(s for s in runs if s != r)) for r in runs]
        extra, _ = split_estimates(raw, [who], triplets, video_sets)
        supplementary_halves.append(extra)
        metrics = subject_metrics(extra)
        metrics['design'] = '1_vs_2_runs_descriptive_only'
        supplementary.append(metrics)
    save(pd.concat(supplementary, ignore_index=True) if supplementary else pd.DataFrame(columns=subject.columns),
         out / 'supplementary_three_run.tsv')
    save(pd.concat(supplementary_halves, ignore_index=True) if supplementary_halves else pd.DataFrame(columns=halves.columns),
         out / 'supplementary_half_coefficients.tsv')
    sensitivities = []
    for label, excluded in inference['secondary_exclusions'].items():
        if not set(excluded).issubset(people):
            raise ValueError('Sensitivity exclusion absent from primary cohort')
        kept_people = [who for who in people if who not in excluded]
        current = group_metrics(subject[subject.subject.isin(kept_people)], inference, 12)
        _, subset_icc, _ = reliability_and_amplitude(halves[halves.subject.isin(kept_people)], inference)
        current = attach_icc_summary(current, subset_icc)
        current.insert(0, 'cohort', label)
        current.insert(1, 'excluded_subjects', ','.join(excluded))
        sensitivities.append(current)
    if sensitivities:
        save(pd.concat(sensitivities, ignore_index=True), out / 'cohort_sensitivity.tsv')
    report(group, audit, out)
    if cfg.get('plot', False):
        make_plot(group, out)
    outputs = {path.name: signature(path)['sha256'] for path in sorted(out.iterdir())
               if path.is_file() and path.name != 'manifest.json'}
    write_json(out / 'manifest.json', dict(
        status='complete',
        inputs=input_signatures,
        outputs=outputs,
        python=platform.python_version(),
        numpy=np.__version__,
        pandas=pd.__version__,
        primary_sampling_unit='subject',
        n_primary_subjects=len(people),
        n_supplementary_three_run_subjects=int(coverage.supplementary_include.sum()),
        n_skipped_subjects=int((coverage.status == 'skipped_insufficient_runs').sum()),
        n_primary_tests=12,
        inference_scope=cfg['interpretation'],
    ))
    print(f'Complete: {out}; improvements={int(group.significant_improvement.sum())}/12, worsening={int(group.significant_worsening.sum())}/12', flush=True)
    return out
