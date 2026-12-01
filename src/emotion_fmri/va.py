"""Auditable inputs and events for the valence/arousal visual-control study.

Input validation, run-wise scaling and provenance are shared by the model families.
"""
from __future__ import annotations

import copy
import hashlib
import json
import platform
import re
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from .roi import fdr_bh

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROTECTED_REPO_DIRS = ("src", "scripts", "config", "tests", "docs", "examples")


def _named_roots(
    cfg: Mapping[str, object] | None = None,
    extra_roots: Mapping[str, str | Path] | None = None,
) -> list[tuple[str, Path]]:
    pairs: list[tuple[str, Path]] = []
    if cfg:
        paths = cfg.get("paths")
        if isinstance(paths, Mapping):
            for key, value in paths.items():
                if value is not None:
                    resolved = Path(str(value)).resolve()
                    pairs.append((f"<paths.{key}>", resolved))
                    if key == "rois":
                        pairs.append(("<paths.rois_dir>", resolved.parent))
        overrides = cfg.get("preprocessed_subject_roots")
        if isinstance(overrides, Mapping):
            for subject, value in sorted(overrides.items()):
                if value is not None:
                    pairs.append((f"<preprocessed_subject_roots.{subject}>", Path(str(value)).resolve()))
    if extra_roots:
        for token, value in extra_roots.items():
            if value is not None:
                pairs.append((token, Path(value).resolve()))
    # Prefer the most specific root when configured directories are nested.
    return sorted(pairs, key=lambda item: (-len(item[1].parts), item[0]))


def portable_path(
    target: str | Path,
    cfg: Mapping[str, object] | None = None,
    *,
    project_root: str | Path | None = PROJECT_ROOT,
    extra_roots: Mapping[str, str | Path] | None = None,
) -> str:
    """Represent a path as a repository-relative POSIX path or a named placeholder."""

    resolved = Path(target).resolve()
    roots_to_try: list[Path] = []
    if project_root is not None:
        roots_to_try.append(Path(project_root).resolve())
    if PROJECT_ROOT not in roots_to_try:
        roots_to_try.append(PROJECT_ROOT)
    for base in roots_to_try:
        if resolved == base:
            return "."
        if resolved.is_relative_to(base):
            return resolved.relative_to(base).as_posix()
    for token, base in _named_roots(cfg, extra_roots):
        if resolved == base:
            return token
        if resolved.is_relative_to(base):
            return f"{token}/{resolved.relative_to(base).as_posix()}"
    return f"<EXTERNAL>/{resolved.name}"


def resolve_portable_path(
    recorded: str,
    cfg: Mapping[str, object] | None = None,
    *,
    project_root: str | Path | None = PROJECT_ROOT,
    extra_roots: Mapping[str, str | Path] | None = None,
) -> Path:
    """Resolve a portable relative path or placeholder back to a local Path."""

    if recorded.startswith("<"):
        head, _, tail = recorded.partition("/")
        lookup = {token: base for token, base in _named_roots(cfg, extra_roots)}
        if head in lookup:
            base = lookup[head]
            return (base / tail).resolve() if tail else base
    base_root = Path(project_root).resolve() if project_root is not None else PROJECT_ROOT
    if recorded == ".":
        return base_root
    candidate = (base_root / recorded).resolve()
    if not candidate.exists() and base_root != PROJECT_ROOT:
        fallback = (PROJECT_ROOT / recorded).resolve()
        if fallback.exists():
            return fallback
    return candidate


def sanitized_config(
    cfg: Mapping[str, object],
    *,
    project_root: str | Path = PROJECT_ROOT,
) -> dict[str, object]:
    """Return a copy of the study configuration without host-specific absolute paths."""

    cleaned = copy.deepcopy(dict(cfg))
    root = Path(project_root).resolve()
    paths = cleaned.get("paths")
    if isinstance(paths, dict):
        for key, value in list(paths.items()):
            if value is None:
                continue
            resolved = Path(str(value)).resolve()
            if resolved == root:
                paths[key] = "."
            elif resolved.is_relative_to(root):
                paths[key] = resolved.relative_to(root).as_posix()
            else:
                paths[key] = f"<paths.{key}>"
    overrides = cleaned.get("preprocessed_subject_roots")
    if isinstance(overrides, dict):
        for subject, value in list(overrides.items()):
            resolved = Path(str(value)).resolve()
            if resolved == root:
                overrides[subject] = "."
            elif resolved.is_relative_to(root):
                overrides[subject] = resolved.relative_to(root).as_posix()
            else:
                overrides[subject] = f"<preprocessed_subject_roots.{subject}>"
    return cleaned


def read_table(path):
    path = Path(path)
    return pd.read_csv(path, sep='\t' if path.suffix == '.tsv' else ',',
                       encoding='utf-8-sig', dtype={'video_id': str, 'video_no': str,
                                                  'subject': str, 'run': str, 'subject_label': str})


def load_settings(path):
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text(encoding='utf-8-sig'))
    if cfg.get('schema_version') != 1:
        raise ValueError('Expected schema_version: 1')
    root = path.parent.parent if path.parent.name == 'config' else path.parent
    for key, value in cfg['paths'].items():
        if value is not None:
            cfg['paths'][key] = str((root / value).resolve())
    if 'preprocessed_subject_roots' in cfg:
        overrides = cfg['preprocessed_subject_roots']
        if not isinstance(overrides, dict) or any(not re.fullmatch(r'sub-\d+', str(subject)) or not isinstance(path, str)
                                                   for subject, path in overrides.items()):
            raise ValueError('preprocessed_subject_roots must map BIDS subjects to directories')
        cfg['preprocessed_subject_roots'] = {subject: str((root / path).resolve())
                                             for subject, path in overrides.items()}
    output = Path(cfg['paths']['output'])
    protected = [root, *(root / n for n in PROTECTED_REPO_DIRS)]
    protected += [Path(cfg['paths'][n]) for n in ['bids', 'fmriprep', 'ratings']]
    if output == root or any(output == p or output.is_relative_to(p) or p.is_relative_to(output) for p in protected[1:]):
        raise ValueError('Output must be separate from input/source trees')
    groups = cfg['features']['groups']
    if not groups:
        raise ValueError('At least one visual feature group is required')
    columns = [c for cols in groups.values() for c in cols]
    reserved = {'video', 'valence', 'arousal', 'valence_quadratic', 'constant'}
    if len(set(columns)) != len(columns) or set(columns) & reserved:
        raise ValueError('Feature groups must be disjoint and not contain reserved predictors')
    if any(not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*', x) for x in [*groups, *columns]):
        raise ValueError('Feature/group names must be safe identifiers')
    if any(not cols for cols in groups.values()):
        raise ValueError('Empty feature group')
    if set(groups) & {'baseline', 'emotion', 'visual', 'joint', 'valence', 'arousal'}:
        raise ValueError('Feature group names collide with encoding model names')
    if cfg['ratings']['method'] not in ['mean', 'median'] or cfg['ratings']['min_valid'] < 1:
        raise ValueError('Invalid rating aggregation settings')
    if cfg['encoding']['min_runs'] < 3 or any(a <= 0 for a in cfg['encoding']['alphas']):
        raise ValueError('Nested encoding requires >=3 runs and positive ridge alphas')
    acomp = cfg.get('confounds', {}).get('acompcor', {})
    if isinstance(acomp, bool):
        acomp = {'enabled': acomp, 'mask': 'combined', 'n_components': 5, 'use_fmriprep_cosine': True}
        cfg['confounds']['acompcor'] = acomp
    if not isinstance(acomp, dict) or not isinstance(acomp.get('enabled'), bool):
        raise ValueError('confounds.acompcor must specify an explicit configuration mapping with boolean enabled')
    if acomp['enabled']:
        allowed_masks = {'combined', 'WM', 'CSF'}
        mask_spec = acomp.get('mask', 'combined')
        masks = [mask_spec] if isinstance(mask_spec, str) else list(mask_spec) if isinstance(mask_spec, list) else []
        if not masks or any(m not in allowed_masks for m in masks):
            raise ValueError(f'confounds.acompcor.mask must be chosen from {sorted(allowed_masks)}')
        n_comp = acomp.get('n_components', 5)
        if isinstance(n_comp, bool) or not isinstance(n_comp, int) or n_comp < 1:
            raise ValueError('confounds.acompcor.n_components must be a positive integer')
        if not isinstance(acomp.get('use_fmriprep_cosine', True), bool):
            raise ValueError('confounds.acompcor.use_fmriprep_cosine must be a boolean')
        if {'csf', 'white_matter'} & set(cfg['confounds'].get('base', [])):
            raise ValueError('Remove mean csf/white_matter from confounds.base when aCompCor is enabled')
    return cfg


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def signature(cfg):
    return hashlib.sha256(json.dumps(sanitized_config(cfg), sort_keys=True).encode()).hexdigest()


def stage(cfg, name):
    root = Path(cfg['paths']['output'])
    out = root / name
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Refusing to overwrite {out}; choose a new output root or stage')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'effective_config.yaml').write_text(
        yaml.safe_dump(sanitized_config(cfg), sort_keys=False),
        encoding='utf-8',
    )
    return out


def finish(cfg, out, inputs=(), **details):
    files = []
    for value in dict.fromkeys(str(Path(p).resolve()) for p in inputs):
        p = Path(value)
        item = {
            'path': portable_path(p, cfg),
            'size': p.stat().st_size,
            'mtime_ns': p.stat().st_mtime_ns,
        }
        # Hash tables/configuration; large BOLD files are fingerprinted by size/mtime.
        if p.suffix in {'.tsv', '.csv', '.json', '.yaml', '.yml'}:
            item['sha256'] = digest(p)
        files.append(item)
    dependencies = {
        'events': ['metadata'],
        'preflight': ['events'],
        'first_level': ['preflight'],
        'group': ['first_level'],
        'roi': ['first_level'],
        'trial_targets': ['preflight'],
        'encoding': ['trial_targets', 'metadata'],
        'encoding_group': ['encoding'],
        'anatomical_trial_targets': ['preflight', 'first_level'],
        'anatomical_encoding': ['anatomical_trial_targets', 'metadata'],
        'anatomical_encoding_group': ['anatomical_encoding'],
    }.get(Path(out).name, [])
    output_tables = {p.relative_to(out).as_posix(): digest(p) for p in Path(out).rglob('*')
                     if p.is_file() and p.suffix in {'.tsv', '.csv', '.yaml'}}
    code = {p.name: digest(p) for p in Path(__file__).parent.glob('va*.py')}
    payload = dict(status='complete', utc=datetime.now(timezone.utc).isoformat(),
                   config_sha256=signature(cfg), inputs=files, python=platform.python_version(),
                   dependencies=dependencies, output_tables_sha256=output_tables, code_sha256=code,
                   packages={p: version(p) for p in ['numpy', 'pandas', 'scipy', 'nilearn', 'nibabel', 'scikit-learn']},
                   **details)
    (out / 'manifest.json').write_text(json.dumps(payload, indent=2, allow_nan=False), encoding='utf-8')


def require_stage(cfg, name, *, expected_details: Mapping[str, object] | None = None):
    out = Path(cfg['paths']['output']) / name
    manifest = out / 'manifest.json'
    if not manifest.exists():
        raise FileNotFoundError(f'Complete stage {name} first: {manifest}')
    meta = json.loads(manifest.read_text(encoding='utf-8'))
    if meta['status'] != 'complete' or meta['config_sha256'] != signature(cfg):
        raise ValueError(f'Stage {name} is incomplete or used different settings; start a new output root')
    if expected_details:
        for key, expected_value in expected_details.items():
            if meta.get(key) != expected_value:
                raise ValueError(
                    f"Stage {name} provenance mismatch for '{key}': expected {expected_value!r}, found {meta.get(key)!r}"
                )
    for dependency in meta.get('dependencies', []):
        require_stage(cfg, dependency)
    for filename, expected in meta.get('output_tables_sha256', {}).items():
        path = out / filename
        if not path.exists() or digest(path) != expected:
            raise ValueError(f'Stage output table changed: {path}')
    for item in meta['inputs']:
        p = resolve_portable_path(item['path'], cfg)
        if not p.exists() or p.stat().st_size != item['size'] or p.stat().st_mtime_ns != item['mtime_ns']:
            raise ValueError(f'Input changed since {name}: {p}')
        if 'sha256' in item and digest(p) != item['sha256']:
            raise ValueError(f'Input content changed: {p}')
    return out


def save(frame, path, index=False):
    frame.to_csv(path, sep='\t', index=index, encoding='utf-8', lineterminator='\n')


def visual_columns(cfg):
    return [c for cols in cfg['features']['groups'].values() for c in cols]


def aggregate_ratings(frames, settings):
    data = pd.concat(frames, ignore_index=True)
    required = {'subject_label', 'video_no', 'valence_rating', 'arousal_rating'}
    if not required.issubset(data):
        raise ValueError(f'Missing rating columns: {required - set(data)}')
    data = data[~data.subject_label.isin(settings['exclude_subjects'])].copy()
    if data.empty or data[['subject_label', 'video_no']].isna().any().any():
        raise ValueError('Missing rating identifiers or no retained raters')
    if data.duplicated(['subject_label', 'video_no']).any():
        raise ValueError('Duplicate rater/video observations')
    result = []
    for video, part in data.groupby('video_no', sort=True):
        row = {'video_id': str(video), 'n_raters_total': len(part)}
        for target in ['valence', 'arousal']:
            raw = part[f'{target}_rating']
            values = pd.to_numeric(raw, errors='coerce')
            if (raw.notna() & values.isna()).any():
                raise ValueError(f'Non-numeric rating for {video}: {target}')
            values = values.dropna()
            if not np.isfinite(values).all() or not values.between(*settings['range']).all():
                raise ValueError(f'Out-of-range rating for {video}: {target}')
            if len(values) < settings['min_valid']:
                raise ValueError(f'{video}: {target} has only {len(values)} valid ratings')
            row[target] = getattr(values, settings['method'])()
            row[f'{target}_n'] = len(values)
            row[f'{target}_sd'] = values.std(ddof=1)
        result.append(row)
    return pd.DataFrame(result)


def validate_metadata(frame, cfg):
    required = ['video_id', 'valence', 'arousal', *visual_columns(cfg)]
    if not set(required).issubset(frame):
        raise ValueError(f'Missing metadata columns: {set(required) - set(frame)}')
    if frame.empty or frame.video_id.isna().any() or frame.video_id.astype(str).str.strip().eq('').any():
        raise ValueError('Empty metadata or blank video IDs')
    if frame.video_id.duplicated().any():
        raise ValueError('Metadata video_id must be unique')
    for col in required[1:]:
        frame[col] = pd.to_numeric(frame[col], errors='raise')
        if not np.isfinite(frame[col]).all() or frame[col].std(ddof=0) <= 1e-12:
            raise ValueError(f'Nonfinite or constant predictor: {col}')
    for col in ['valence', 'arousal']:
        if not frame[col].between(*cfg['ratings']['range']).all():
            raise ValueError(f'{col} outside configured rating scale')
    return frame


def prepare_metadata(cfg):
    inputs = []
    if cfg['paths']['metadata']:
        inputs.append(Path(cfg['paths']['metadata']))
        meta = read_table(inputs[0])
    else:
        inputs = sorted(Path(cfg['paths']['ratings']).glob('*_ratings_clean.csv'))
        if not inputs:
            raise FileNotFoundError('No rating CSV files')
        meta = aggregate_ratings([read_table(p) for p in inputs], cfg['ratings'])
    features = read_table(cfg['paths']['features'])
    inputs.append(Path(cfg['paths']['features']))
    if features.video_id.isna().any() or features.video_id.duplicated().any():
        raise ValueError('Feature video IDs missing or duplicated')
    cols = visual_columns(cfg)
    if set(cols) & set(meta.columns):
        raise ValueError('Metadata should contain ratings only; visual predictors come from the feature file')
    meta = meta.merge(features[['video_id', *cols]], on='video_id', how='left', validate='one_to_one')
    meta = validate_metadata(meta, cfg)
    out = stage(cfg, 'metadata')
    save(meta, out / 'stimulus_metadata.tsv')
    numeric = ['valence', 'arousal', *cols]
    save(meta[numeric].corr(), out / 'predictor_correlations.tsv', index=True)
    rows = []
    for target in ['valence', 'arousal']:
        for col in cols:
            for method in ['pearson', 'spearman']:
                r, p = (stats.pearsonr if method == 'pearson' else stats.spearmanr)(meta[target], meta[col])
                rows.append(dict(emotion=target, feature=col, method=method, r=r, p=p, n=len(meta)))
    report = pd.DataFrame(rows)
    report['p_fdr'] = fdr_bh(report.p.to_numpy())
    report['family'] = 'all_emotion_feature_pairs_both_correlation_methods'
    save(report, out / 'emotion_visual_correlations.tsv')
    finish(cfg, out, inputs, n_stimuli=len(meta), ratings_origin='external_stimulus_ratings')
    return out


def cohort(cfg):
    data = read_table(cfg['paths']['cohort'])
    if not {'subject', 'run', 'include', 'reason'}.issubset(data):
        raise ValueError('Cohort requires subject/run/include/reason columns')
    if data.empty:
        raise ValueError('Cohort is empty. Run inventory and explicitly select subjects/runs.')
    data['include'] = pd.to_numeric(data['include'], errors='raise')
    if not data.include.isin([0, 1]).all():
        raise ValueError('include must be 0 or 1')
    data['subject'] = data.subject.map(lambda x: x if str(x).startswith('sub-') else f'sub-{x}')
    if not data.subject.str.fullmatch(r'sub-[A-Za-z0-9]+').all() or not data.run.str.fullmatch(r'\d+').all():
        raise ValueError('Invalid subject/run identifier')
    data['run'] = data.run.map(lambda x: str(int(x)).zfill(2))
    if data.duplicated(['subject', 'run']).any():
        raise ValueError('Duplicate cohort run')
    if data.loc[data.include == 0, 'reason'].fillna('').str.strip().eq('').any():
        raise ValueError('Every excluded run needs a reason')
    selected = data[data.include == 1].copy()
    if selected.empty:
        raise ValueError('No included runs in cohort')
    return selected.sort_values(['subject', 'run']).reset_index(drop=True)


def merge_trials(events, metadata, expected):
    required = {'video_id', 'onset', 'duration'}
    if not required.issubset(events) or len(events) != expected:
        raise ValueError('Unexpected trial count or missing event columns')
    if events.video_id.isna().any() or events.video_id.duplicated().any():
        raise ValueError('Trial IDs must be nonmissing and unique within run')
    # Always take predictors from the one frozen metadata table.
    trials = events[['video_id', 'onset', 'duration']].merge(metadata, on='video_id', how='left', validate='many_to_one', indicator=True)
    if not trials['_merge'].eq('both').all():
        raise ValueError('Events contain IDs absent from metadata')
    trials = trials.drop(columns='_merge')
    for col in ['onset', 'duration']:
        trials[col] = pd.to_numeric(trials[col], errors='raise')
    if not np.isfinite(trials[['onset', 'duration']]).all().all() or (trials.onset < 0).any() or (trials.duration <= 0).any():
        raise ValueError('Invalid event timing')
    if (np.diff(trials.onset) <= 0).any() or (trials.onset.to_numpy()[:-1] + trials.duration.to_numpy()[:-1] > trials.onset.to_numpy()[1:] + 1e-6).any():
        raise ValueError('Unordered or overlapping trials')
    return trials


def model_events(trials, cfg, controlled):
    # Repeat the same onsets and durations for each predictor. Its run-wise z-score
    # modulates the height of the event boxcar before convolution with the HRF.
    columns = ['valence', 'arousal', *visual_columns(cfg)]
    scaled = {}
    scaling = []
    for col in columns:
        x = trials[col].to_numpy(dtype=float)
        mean, sd = x.mean(), x.std(ddof=0)
        if not np.isfinite(x).all() or sd <= 1e-12:
            raise ValueError(f'Cannot standardize {col} in this run')
        scaled[col] = (x - mean) / sd
        scaling.append(dict(predictor=col, mean=mean, sd=sd, ddof=0))
    if cfg['glm']['valence_quadratic']:
        # U-shape about the fixed rating-scale midpoint, not about each run mean.
        x = (trials.valence.to_numpy() - np.mean(cfg['ratings']['range'])) ** 2
        sd = x.std(ddof=0)
        if sd <= 1e-12:
            raise ValueError('Constant quadratic valence predictor')
        scaled['valence_quadratic'] = (x - x.mean()) / sd
        scaling.append(dict(predictor='valence_quadratic', mean=x.mean(), sd=sd, ddof=0))
    selected = ['valence', 'arousal'] + (['valence_quadratic'] if cfg['glm']['valence_quadratic'] else [])
    if controlled:
        selected += visual_columns(cfg)
    blocks = []
    for name in ['video', *selected]:
        frame = trials[['onset', 'duration']].copy()
        frame['trial_type'] = name
        frame['modulation'] = 1.0 if name == 'video' else scaled[name]
        blocks.append(frame)
    return pd.concat(blocks, ignore_index=True), pd.DataFrame(scaling)
