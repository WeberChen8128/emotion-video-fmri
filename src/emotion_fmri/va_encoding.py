"""Nested leave-one-run-out ROI encoding; no random time-point splits.

Inputs are independently estimated runwise LSA trial betas, demeaned within each run
to match the within-run SST denominator without leaking test-run predictor weights.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .roi import fdr_bh
from .va import finish, read_table, require_stage, save, stage, visual_columns


def model_sets(cfg):
    emotion = ['valence', 'arousal']
    if cfg['glm']['valence_quadratic']:
        emotion += ['valence_quadratic']
    visual = visual_columns(cfg)
    full = emotion + visual
    models = {'baseline': [], 'emotion': emotion, 'visual': visual, 'joint': full}
    for name, columns in cfg['features']['groups'].items():
        models[f'only_{name}'] = columns
        models[f'without_{name}'] = [c for c in full if c not in columns]
    # Unique emotion dimensions, conditional on the other dimension and visuals.
    for name in ['valence', 'arousal']:
        remove = [name, 'valence_quadratic'] if name == 'valence' else [name]
        models[f'without_{name}'] = [c for c in full if c not in remove]
    if cfg['encoding'].get('individual_features', False):
        for column in visual:
            models[f'without_feature_{column}'] = [c for c in full if c != column]
    return models


def demean_by_run(values: np.ndarray, runs: np.ndarray) -> np.ndarray:
    """Subtract each run's mean trial response independently within that run."""
    values = np.asarray(values, dtype=float)
    runs = np.asarray(runs)
    centered = np.empty_like(values, dtype=float)
    for run_id in np.unique(runs):
        mask = runs == run_id
        centered[mask] = values[mask] - values[mask].mean()
    return centered


def fit_predict(x_train, y_train, x_test, alpha):
    if x_train.shape[1] == 0:
        return np.full(len(x_test), y_train.mean())
    model = make_pipeline(StandardScaler(), Ridge(alpha=float(alpha), fit_intercept=True, solver='svd'))
    model.fit(x_train, y_train)
    return model.predict(x_test)


def nested_predictions(x, y, runs, alphas):
    x, y, runs = np.asarray(x, float), np.asarray(y, float), np.asarray(runs)
    if x.ndim != 2 or len(x) != len(y) or len(y) != len(runs) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Invalid encoding arrays')
    unique = np.unique(runs)
    y_centered = demean_by_run(y, runs)
    if len(unique) < 3 or np.var(y_centered) <= 1e-15:
        raise ValueError('Need >=3 runs and within-run target variation')
    predicted = np.empty_like(y_centered)
    folds = []
    for test_run in unique:
        train = runs != test_run
        test = ~train
        # Tune the penalty only on other runs. Demeaning per run removes run-level
        # baseline shifts from training folds without reading y[test] for prediction.
        losses = []
        for alpha in alphas:
            loss, n = 0.0, 0
            for validation_run in np.unique(runs[train]):
                inner_test = train & (runs == validation_run)
                inner_train = train & ~inner_test
                pred = fit_predict(x[inner_train], y_centered[inner_train], x[inner_test], alpha)
                loss += float(np.sum((y_centered[inner_test] - pred) ** 2))
                n += int(inner_test.sum())
            losses.append(loss / n)
        best_alpha = float(alphas[int(np.argmin(losses))])
        predicted[test] = fit_predict(x[train], y_centered[train], x[test], best_alpha)
        sse = float(np.sum((y_centered[test] - predicted[test]) ** 2))
        sst = float(np.sum(y_centered[test] ** 2))
        folds.append(dict(test_run=str(test_run), n_train=int(train.sum()), n_test=int(test.sum()),
                          alpha=best_alpha, inner_mse=min(losses), sse=sse, sst=sst,
                          r2=1 - sse / sst if sst > 1e-15 else np.nan))
    return predicted, pd.DataFrame(folds)


def summarize_samples(frame, keys, cfg):
    """Subject, not fold/trial, is the group inference unit. One BH family/table."""
    rng = np.random.default_rng(cfg['inference']['seed'])
    rows = []
    for identity, part in frame.groupby(keys, sort=True):
        if not isinstance(identity, tuple):
            identity = (identity,)
        if part.subject.duplicated().any():
            raise ValueError('Duplicate subject in inference cell')
        values = part.value.to_numpy(dtype=float)
        if len(values) < cfg['inference']['min_subjects'] or not np.isfinite(values).all():
            raise ValueError('Insufficient subjects or nonfinite subject estimates')
        sd = values.std(ddof=1)
        t, p = stats.ttest_1samp(values, 0) if sd > 0 else (0.0 if values.mean() == 0 else np.nan, 1.0 if values.mean() == 0 else np.nan)
        boot = rng.choice(values, (cfg['inference']['bootstrap_samples'], len(values)), replace=True).mean(axis=1)
        lo, hi = np.quantile(boot, [.025, .975])
        rows.append(dict(zip(keys, identity), n_subjects=len(values), mean=values.mean(), sd=sd,
                         t=t, df=len(values) - 1, p=p, ci_low=lo, ci_high=hi,
                         cohens_dz=values.mean() / sd if sd > 0 else (0.0 if values.mean() == 0 else np.nan)))
    result = pd.DataFrame(rows)
    result['p_fdr'] = fdr_bh(result.p.to_numpy())
    result['family'] = 'all_rows_in_this_table'
    return result


def encode(
    cfg,
    *,
    target_stage: str = 'trial_targets',
    expected_target_method: str | None = 'template_group_mask_LSA_PSC_v1',
    encoding_stage: str = 'encoding',
):
    meta_dir = require_stage(cfg, 'metadata')
    require_stage(cfg, 'events')
    require_stage(cfg, 'preflight')
    details = {'target_method': expected_target_method} if expected_target_method else None
    targets = require_stage(cfg, target_stage, expected_details=details)
    target_path, meta_path = targets / 'trial_betas.tsv', meta_dir / 'stimulus_metadata.tsv'
    table = read_table(target_path)
    meta = read_table(meta_path)
    if cfg['glm']['valence_quadratic']:
        meta['valence_quadratic'] = (meta.valence - np.mean(cfg['ratings']['range'])) ** 2
    data = table.merge(meta, on='video_id', how='left', validate='many_to_one', indicator=True)
    if not data['_merge'].eq('both').all():
        raise ValueError('Unmatched trial beta stimulus')
    models = model_sets(cfg)
    # Fail cohort-wide before generating a partial result.
    for (subject, roi), part in data.groupby(['subject', 'roi']):
        if part.video_id.duplicated().any() or part.run.nunique() < cfg['encoding']['min_runs']:
            raise ValueError(f'{subject}/{roi}: repeated stimulus or insufficient runs for nested CV')
    out = stage(cfg, encoding_stage)
    predictions, folds, scores, contributions = [], [], [], []
    for (subject, roi), part in data.groupby(['subject', 'roi'], sort=True):
        print(f'Nested encoding: {subject} {roi}', flush=True)
        part = part.sort_values(['run', 'video_id']).reset_index(drop=True)
        y_raw = part.beta.to_numpy(dtype=float)
        runs_arr = part.run.to_numpy()
        y = demean_by_run(y_raw, runs_arr)
        model_sse = {}
        denominator = float(np.sum(y ** 2))
        if denominator <= 1e-15:
            raise ValueError('No within-run target variation')
        for name, columns in models.items():
            pred, fold = nested_predictions(part[columns].to_numpy(), y, runs_arr, cfg['encoding']['alphas'])
            fold['subject'] = subject
            fold['roi'] = roi
            fold['model'] = name
            folds.append(fold)
            sse = float(np.sum((y - pred) ** 2))
            model_sse[name] = sse
            scores.append(dict(subject=subject, roi=roi, model=name, value=1 - sse / denominator,
                               sse=sse, sst_within_run=denominator, n_trials=len(part)))
            prediction = part[['subject', 'run', 'video_id', 'roi']].copy()
            prediction['model'] = name
            prediction['observed_raw'] = y_raw
            prediction['observed'] = y
            prediction['predicted'] = pred
            predictions.append(prediction)
        # Every increment is a refit full-vs-reduced comparison on identical folds.
        comparisons = [('emotion_given_visual', 'joint', 'visual'), ('visual_given_emotion', 'joint', 'emotion'),
                       ('joint_over_baseline', 'joint', 'baseline')]
        comparisons += [(f'{g}_given_others', 'joint', f'without_{g}') for g in cfg['features']['groups']]
        comparisons += [(f'{g}_given_others', 'joint', f'without_{g}') for g in ['valence', 'arousal']]
        if cfg['encoding'].get('individual_features', False):
            comparisons += [(f'feature_{c}_given_others', 'joint', f'without_feature_{c}') for c in visual_columns(cfg)]
        for label, full, reduced in comparisons:
            contributions.append(dict(subject=subject, roi=roi, contribution=label,
                                      value=(model_sse[reduced] - model_sse[full]) / denominator,
                                      full_model=full, reduced_model=reduced))
    save(pd.concat(predictions, ignore_index=True), out / 'oof_predictions.tsv')
    save(pd.concat(folds, ignore_index=True), out / 'fold_scores.tsv')
    score_frame, contribution_frame = pd.DataFrame(scores), pd.DataFrame(contributions)
    save(score_frame, out / 'subject_scores.tsv')
    save(contribution_frame, out / 'subject_contributions.tsv')
    # Group summary is a separate stage, allowing a one-subject pilot to finish.
    finish(cfg, out, [target_path, meta_path],
           cv='nested_leave_one_run_out',
           target_stage=target_stage,
           target_centering='within_run_demeaned',
           score='1 - summed_heldout_within_run_SSE / summed_within_run_SST',
           interpretation='Incremental prediction, not causal attribution; negative R2/delta retained; no percentages summing to 100')
    return out


def encoding_group(
    cfg,
    *,
    encoding_stage: str = 'encoding',
    group_stage: str = 'encoding_group',
):
    source = require_stage(cfg, encoding_stage)
    score_path = source / 'subject_scores.tsv'
    contribution_path = source / 'subject_contributions.tsv'
    scores = summarize_samples(read_table(score_path), ['roi', 'model'], cfg)
    contributions = summarize_samples(read_table(contribution_path), ['roi', 'contribution'], cfg)
    out = stage(cfg, group_stage)
    save(scores, out / 'prediction_summary.tsv')
    save(contributions, out / 'contribution_summary.tsv')
    finish(cfg, out, [score_path, contribution_path], unit='subject',
           source_encoding_stage=encoding_stage,
           inference_scope='subjects_conditional_on_this_stimulus_set; no stimulus-population or causal claim',
           correction='BH separately across all rows of each output table; two-sided t; percentile subject bootstrap CI')
    return out
