"""Split-drive import, preprocessing validation and bounded cache cleanup.

Raw data are read-only. Scientific inclusion and visual QC remain separate from
technical completion. Deletion is restricted to a named descendant of ROOT/work.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import threading
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

from .events import events_sidecar, prepare_bids_events
from .va import portable_path

ROOT = Path(__file__).resolve().parents[2]
BIDS_WRITE_LOCK = threading.Lock()
DEFAULT_SUBJECT_PATTERNS: tuple[str, ...] = (r'sub-?(\d+)(?:_\d{8})?',)
_DATE_TOKEN_RE = re.compile(r'(?<!\d)(?:19|20)\d{6}(?!\d)')


def redact_date_tokens(value: str) -> str:
    """Replace eight-digit calendar dates in folder or file labels with <DATE>."""

    return _DATE_TOKEN_RE.sub('<DATE>', str(value))


def sanitize_storage_path(
    path: str | Path,
    *,
    root: str | Path | None = None,
    placeholder: str = '<STORAGE_ROOT>',
) -> str:
    """Format a storage path relative to a named root and redact embedded scan dates."""

    resolved = Path(path).resolve()
    if root is not None:
        base = Path(root).resolve()
        if resolved == base:
            return placeholder
        if resolved.is_relative_to(base):
            return redact_date_tokens(f"{placeholder}/{resolved.relative_to(base).as_posix()}")
    return redact_date_tokens(portable_path(resolved))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def utc():
    return datetime.now(timezone.utc).isoformat()


def subject_id(name: str, patterns: Sequence[str] = DEFAULT_SUBJECT_PATTERNS) -> str:
    """Extract a canonical numeric BIDS subject ID using configurable folder regexes."""

    if not patterns:
        raise ValueError('At least one subject folder regex pattern is required')
    for pattern in patterns:
        match = re.fullmatch(pattern, name, re.I)
        if match is not None:
            if match.lastindex != 1:
                raise ValueError(f'Subject folder regex must define exactly one capture group: {pattern}')
            return f'sub-{int(match.group(1))}'
    raise ValueError(f'Unknown raw folder naming scheme: {redact_date_tokens(name)}')


def scan_raw(raw, events, *, subject_patterns: Sequence[str] = DEFAULT_SUBJECT_PATTERNS):
    raw, events = Path(raw).resolve(), Path(events).resolve()
    if not raw.is_dir():
        raise FileNotFoundError(raw)
    scans = {}
    for folder in sorted(raw.iterdir()):
        if not folder.is_dir():
            continue
        subject = subject_id(folder.name, patterns=subject_patterns)
        if subject in scans:
            raise ValueError(f'Duplicate raw subject: {subject}')
        exams = [p for p in folder.iterdir() if p.is_dir()]
        if len(exams) != 1:
            raise ValueError(f'{subject}: expected one exam, got {len(exams)}')
        series = []
        for directory in sorted(p for p in exams[0].iterdir() if p.is_dir()):
            count = size = 0
            with os.scandir(directory) as entries:
                for entry in entries:
                    if entry.is_file(follow_symlinks=False) and Path(entry.name).suffix.lower() in {'.ima', '.dcm'}:
                        count += 1
                        size += entry.stat(follow_symlinks=False).st_size
            series.append(dict(name=directory.name, path=str(directory),
                               n_dicom=count, bytes=size))
        roles = {'T1w': [], 'T2w': [], **{f'run-{i:02d}': [] for i in range(1, 5)}}
        for item in series:
            name = re.sub(r'_\d+$', '', item['name']).upper()
            if re.fullmatch(r'T1_MPRAGE_SAG_ISO_1MM', name):
                roles['T1w'].append(item)
            elif re.fullmatch(r'T2_SPACE_SAG_1MM', name):
                roles['T2w'].append(item)
            else:
                match = re.fullmatch(r'EP2D_BOLD_TASK_BLOCK([1-4])(?:_(?:MAKEUP|REPEAT|RERUN))?', name)
                if match:
                    roles[f'run-{int(match[1]):02d}'].append(item)
        problems = [f'{role}: found {len(items)} source series' for role, items in roles.items()
                    if role != 'T2w' and len(items) != 1]
        if len(roles['T2w']) > 1:
            problems.append('T2w: multiple source series')
        problems += [f'{role}: empty source series' for role, items in roles.items()
                     if len(items) == 1 and items[0]['n_dicom'] == 0]
        label = subject.removeprefix('sub-')
        runs = []
        for i in range(1, 5):
            trial = events / f'{label}-Equipment2-Block{i}.csv'
            marker = events / f'{label}-Equipment2-Block{i}Mark.csv'
            runs.append(dict(run=f'{i:02d}', trial_log=str(trial), marker_log=str(marker),
                             logs_present=trial.is_file() and marker.is_file()))
        scans[subject] = dict(subject=subject, raw_folder=str(folder), exam=str(exams[0]),
                              series=series, roles=roles, runs=runs, problems=problems,
                              n_dicom=sum(x['n_dicom'] for x in series),
                              bytes=sum(x['bytes'] for x in series))
    return scans


def _sanitize_scan_entry(scan: dict, raw_root: Path, event_root: Path) -> dict:
    def _clean_item(item: dict) -> dict:
        return {
            **item,
            'name': redact_date_tokens(item['name']),
            'path': sanitize_storage_path(item['path'], root=raw_root, placeholder='<RAW_ROOT>'),
        }

    return dict(
        subject=scan['subject'],
        raw_folder=sanitize_storage_path(scan['raw_folder'], root=raw_root, placeholder='<RAW_ROOT>'),
        exam=sanitize_storage_path(scan['exam'], root=raw_root, placeholder='<RAW_ROOT>'),
        series=[_clean_item(item) for item in scan['series']],
        roles={role: [_clean_item(item) for item in items] for role, items in scan['roles'].items()},
        runs=[
            dict(
                run=run['run'],
                trial_log=sanitize_storage_path(run['trial_log'], root=event_root, placeholder='<EVENT_ROOT>'),
                marker_log=sanitize_storage_path(run['marker_log'], root=event_root, placeholder='<EVENT_ROOT>'),
                logs_present=run['logs_present'],
            )
            for run in scan['runs']
        ],
        problems=list(scan['problems']),
        n_dicom=scan['n_dicom'],
        bytes=scan['bytes'],
    )


def inventory_report(scans, events, dest):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    event_root = Path(events).resolve()
    raw_roots = {Path(scan['raw_folder']).resolve().parent for scan in scans.values()}
    raw_root = next(iter(raw_roots)) if len(raw_roots) == 1 else None
    sanitized_scans = {
        subject: _sanitize_scan_entry(
            scan,
            raw_root or Path(scan['raw_folder']).resolve().parent,
            event_root,
        )
        for subject, scan in scans.items()
    }
    write_json(dest / 'raw_inventory.json', dict(utc=utc(), raw_subjects=list(scans), scans=sanitized_scans))
    with (dest / 'series_candidates.tsv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['subject', 'role', 'series_name', 'n_dicom', 'bytes', 'ambiguous', 'reason'], delimiter='\t')
        writer.writeheader()
        for subject, scan in scans.items():
            for role, sources in scan['roles'].items():
                for source in sources:
                    writer.writerow(dict(subject=subject, role=role, series_name=redact_date_tokens(source['name']), n_dicom=source['n_dicom'],
                        bytes=source['bytes'], ambiguous=len(sources) > 1, reason='pending_review' if len(sources) > 1 else 'unique_series'))
    logs = {}
    for path in Path(events).glob('*-Equipment2-Block*.csv'):
        match = re.fullmatch(r'(\d+)-Equipment2-Block(\d+)', path.stem)
        if match:
            logs.setdefault(f'sub-{int(match[1])}', set()).add(f'{int(match[2]):02d}')
    with (dest / 'run_availability.tsv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['subject', 'run', 'raw_present', 'trial_log_present',
                'marker_log_present', 'series_present', 'n_series_candidates', 'n_dicom', 'include', 'reason'], delimiter='\t')
        writer.writeheader()
        for subject in sorted(set(scans) | set(logs), key=lambda s: int(s[4:])):
            scan = scans.get(subject)
            for run in sorted(set(['01', '02', '03', '04']) | logs.get(subject, set())):
                label = subject[4:]
                block = int(run)
                sources = scan['roles'].get(f'run-{run}', []) if scan else []
                writer.writerow(dict(subject=subject, run=run, raw_present=bool(scan),
                    trial_log_present=(Path(events) / f'{label}-Equipment2-Block{block}.csv').is_file(),
                    marker_log_present=(Path(events) / f'{label}-Equipment2-Block{block}Mark.csv').is_file(),
                    series_present=len(sources) == 1, n_series_candidates=len(sources), n_dicom=sources[0]['n_dicom'] if len(sources) == 1 else 0,
                    include=0, reason='pending_research_cohort_review'))


def nonoverlap(paths):
    resolved = [Path(p).resolve() for p in paths]
    for i, left in enumerate(resolved):
        for right in resolved[i + 1:]:
            if left == right or left.is_relative_to(right) or right.is_relative_to(left):
                raise ValueError(f'Overlapping storage paths: {left}, {right}')


def validate_work_path(work, protected=(), project=ROOT):
    # Check the unresolved path too: resolution must not hide a junction.
    original = Path(os.path.abspath(work))
    for item in [original, *original.parents]:
        if item.exists() and (item.is_symlink() or getattr(item.lstat(), 'st_file_attributes', 0) & 0x400):
            raise ValueError(f'Reparse point in cache path: {item}')
    work = original.resolve()
    boundary = Path(project).resolve() / 'work'
    if work == boundary or not work.is_relative_to(boundary):
        raise ValueError(f'Cleanup restricted to a named descendant of {boundary}: {work}')
    for value in protected:
        value = Path(value).resolve()
        if work == value or work.is_relative_to(value) or value.is_relative_to(work):
            raise ValueError(f'Cache overlaps retained inputs/results: {value}')
    if work.exists():
        for directory, dirs, files in os.walk(work, followlinks=False):
            for name in dirs + files:
                item = Path(directory) / name
                attributes = item.lstat()
                if stat.S_ISLNK(attributes.st_mode) or getattr(attributes, 'st_file_attributes', 0) & 0x400:
                    raise ValueError(f'Reparse point inside cache: {item}')
    return work


def host_path(value):
    value = str(value).replace('\\', '/')
    value = re.sub(r'^/(?:run/desktop/mnt/host|host_mnt|mnt)/([A-Za-z])/',
                   lambda m: m[1] + ':/', value)
    # Docker Desktop can report the same drive path in Windows or Linux form.
    # Preserve case for native POSIX paths (two mount points can differ by case).
    value = value.rstrip('/')
    return value.lower() if re.match(r'^[A-Za-z]:/', value) else value


def assert_no_container_using(work, docker):
    listed = subprocess.run([str(docker), 'ps', '-q'], capture_output=True, text=True, check=True)
    ids = listed.stdout.split()
    if not ids:
        return
    inspected = subprocess.run([str(docker), 'inspect', *ids], capture_output=True, text=True, check=True)
    target = host_path(work)
    for container in json.loads(inspected.stdout):
        for mount in container.get('Mounts', []):
            source = host_path(mount.get('Source', ''))
            if source and (source == target or source.startswith(target + '/') or target.startswith(source + '/')):
                raise ValueError(f'Running container uses cache: {container.get("Name")}')


def launch_mount(record, destination):
    cmd = record['command']
    for i, value in enumerate(cmd[:-1]):
        if value == '-v' and cmd[i + 1].endswith(':' + destination + (':ro' if destination == '/data' else '')):
            return cmd[i + 1].split(':' + destination)[0]
    raise ValueError(f'Launch record has no {destination} mount')


def verify_launch(record_path, cfg, work=None):
    record_path = Path(record_path).resolve()
    record = json.loads(record_path.read_text(encoding='utf-8'))
    if record.get('status') != 'complete' or record.get('exit_code') != 0:
        raise ValueError('Only a successful fMRIPrep launch permits cleanup')
    for name, mount in [('bids', '/data'), ('fmriprep', '/out')]:
        if host_path(cfg['paths'][name]) != host_path(launch_mount(record, mount)):
            raise ValueError(f'Launch record {name} differs from requested configuration')
    if work is not None and host_path(work) != host_path(launch_mount(record, '/work')):
        raise ValueError('Launch record does not belong to this work directory')
    if record_path.parent != Path(cfg['paths']['fmriprep']).resolve():
        raise ValueError('Launch record must be inside the retained preprocessing output root')
    return record


def validate_gzip(path):
    """Read through the trailer: NIfTI header loading alone misses CRC errors."""
    try:
        with gzip.open(path, 'rb') as stream:
            while stream.read(8 * 1024 * 1024):
                pass
    except (OSError, EOFError) as error:
        raise ValueError(f'Compressed image integrity check failed: {path}: {error}') from error


def validate_bold_signal(image, mask):
    """Gross engineering guard, not an inclusion rule or complete imaging QC."""
    import numpy as np
    data = image.get_fdata(dtype=np.float32, caching='unchanged')
    if not np.isfinite(data).all():
        raise ValueError('Nonfinite BOLD signal; retain cache for investigation')
    means = data.mean(axis=3, dtype=np.float64)[mask]
    del data
    fraction = float((means <= 0).mean())
    if fraction > .01:
        raise ValueError(f'Gross BOLD signal QC failure: {fraction:.2%} masked temporal means are nonpositive; retain cache for review')
    return dict(nonpositive_mean_fraction=fraction, median_temporal_mean=float(np.median(means)),
                signal_guard='passed; nonpositive masked temporal means <=1%; not full quality certification')


def validate_preprocessing(cfg, record_path):
    import nibabel as nib
    import numpy as np
    import pandas as pd
    from .va_imaging import discover, run_timing_config
    record = verify_launch(record_path, cfg)
    runs = discover(cfg)
    selected = sorted({x['subject'] for x in runs})
    if not set(selected).issubset(record['subjects']):
        raise ValueError('Selected subject absent from successful launch record')
    pre = Path(cfg['paths']['fmriprep'])
    description = json.loads((pre / 'dataset_description.json').read_text(encoding='utf-8-sig'))
    for subject in selected:
        if not (pre / f'{subject}.html').is_file():
            raise FileNotFoundError(f'Missing fMRIPrep HTML: {subject}')
    rows = []
    for run in runs:
        validate_gzip(run['bold'])
        raw = nib.load(run['raw'])
        bold = nib.load(run['bold'])
        mask = nib.load(run['mask'])
        if len(bold.shape) != 4 or bold.shape[3] != raw.shape[3] or bold.shape[:3] != mask.shape:
            raise ValueError(f'Invalid temporal/spatial dimensions: {run["bold"]}')
        tr = float(bold.header.get_zooms()[3])
        if not np.isclose(tr, raw.header.get_zooms()[3]) or not np.allclose(bold.affine, mask.affine):
            raise ValueError('BOLD grid/TR mismatch')
        values = mask.get_fdata()
        if not np.isfinite(values).all() or not (values > 0).any():
            raise ValueError('Invalid or empty brain mask')
        signal = validate_bold_signal(bold, values > 0)
        conf = pd.read_csv(run['confounds'], sep='\t')
        if len(conf) != bold.shape[3] or not {'framewise_displacement', 'std_dvars'}.issubset(conf):
            raise ValueError('Missing/misaligned confounds')
        for column in ['framewise_displacement', 'std_dvars']:
            v = conf[column].to_numpy(dtype=float)
            if not np.isfinite(v[1:]).all() or (not np.isfinite(v[0]) and not np.isnan(v[0])):
                raise ValueError(f'Invalid {column}')
        ev = pd.read_csv(run['events'], sep='\t')
        if len(ev) != cfg['dataset']['expected_trials'] or not np.isfinite(ev[['onset', 'duration']]).all().all():
            raise ValueError('Invalid trial timing/count')
        if (ev.onset < 0).any() or not np.allclose(ev.duration, 8.0) or (ev.onset + ev.duration).max() > tr * bold.shape[3]:
            raise ValueError('Events do not match the 8-second-video protocol')
        sidecar = Path(str(run['bold']).removesuffix('.nii.gz') + '.json')
        metadata = json.loads(sidecar.read_text(encoding='utf-8'))
        start = metadata.get('StartTime')
        # StartTime is in seconds. The statistical model stores the equivalent
        # reference as a fraction of TR; use its loader for both timing modes.
        timing = run_timing_config(cfg, run['bold'], tr)
        reference_s = timing['glm']['slice_time_ref'] * tr
        rows.append(dict(subject=run['subject'], run=run['run'], n_scans=bold.shape[3], tr=tr,
            gzip_integrity='passed', **signal, mean_fd=float(conf.framewise_displacement.mean()), max_fd=float(conf.framewise_displacement.max()),
            fd_gt_0p5=int((conf.framewise_displacement > .5).sum()),
            slice_start_time=start, configured_glm_reference_s=reference_s,
            timing_difference_s=None if start is None else reference_s - float(start)))
    return dict(status='technical_outputs_valid', utc=utc(), launch_record=portable_path(record_path, cfg),
                subjects=selected, runs=rows, dataset_description=description,
                limitation='Checks full BOLD gzip integrity, gross signal anomalies, headers, masks, events and confounds; does not replace complete signal QC or visual registration review.')


def archive_and_clean(cfg, work, record_path, records, docker, execute=False):
    protected = [cfg['paths'][k] for k in ['bids', 'fmriprep', 'output', 'ratings']]
    work = validate_work_path(work, protected)
    launch = verify_launch(record_path, cfg, work)
    # Guard against clearing a four-run job after checking only a one-run subset.
    cmd = launch['command']
    if launch.get('space') != cfg['dataset']['space'] or str(launch.get('resolution')) != str(cfg['dataset']['resolution']):
        raise ValueError('Launch space/resolution differs from current checks')
    if '--task-id' not in cmd or cmd[cmd.index('--task-id') + 1] != cfg['dataset']['task']:
        raise ValueError('Launch task differs from current checks')
    from .va import cohort
    selected = set(cohort(cfg).subject)
    if selected != set(launch['subjects']):
        raise ValueError('Cleanup config must check all launched subjects')
    from .bids import parse_bids_entities
    listed = {(row.subject, row.run) for row in cohort(cfg).itertuples()}
    task_runs = set()
    for subject in selected:
        for path in (Path(cfg['paths']['bids']) / subject / 'func').glob(f'*_task-{cfg["dataset"]["task"]}_*_bold.nii.gz'):
            entity = parse_bids_entities(path)
            if 'run' in entity:
                task_runs.add((subject, str(int(entity['run'])).zfill(2)))
    if listed != task_runs:
        raise ValueError('Cleanup config must check every task run present for the launched subjects')
    qc = validate_preprocessing(cfg, record_path)
    assert_no_container_using(work, docker)
    sizes = [p.stat().st_size for p in work.rglob('*') if p.is_file()] if work.exists() else []
    result = dict(status='preview', work=portable_path(work, cfg), bytes=sum(sizes), files=len(sizes),
                  launch_record=portable_path(record_path, cfg), qc=qc)
    if not execute:
        return result
    dest = Path(records).resolve() / ('cleanup_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    if dest == work or dest.is_relative_to(work):
        raise ValueError('Cleanup record must be retained outside work')
    dest.mkdir(parents=True)
    shutil.copy2(record_path, dest / 'launch.json')
    write_json(dest / 'output_checks.json', qc)
    # Preserve small diagnostic files; never copy large images into the log archive.
    if work.exists():
        for path in work.rglob('*'):
            if path.is_file() and path.suffix.lower() in {'.log', '.txt', '.json', '.pklz'} and path.stat().st_size <= 10 * 1024 * 1024:
                target = dest / 'work_logs' / path.relative_to(work)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
        result['status'] = 'deleting'
        write_json(dest / 'cleanup.json', result)
        # Recheck the resolved boundary and links immediately before removal.
        shutil.rmtree(validate_work_path(work, protected))
    result.update(status='cleaned', utc=utc(), archive=portable_path(dest, cfg, extra_roots={'<RECORDS>': records}))
    write_json(dest / 'cleanup.json', result)
    return result


def read_series_selection(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream, delimiter='\t')
        if not {'subject', 'role', 'series_name', 'reason'}.issubset(reader.fieldnames or []):
            raise ValueError('Series selection requires subject, role, series_name, reason')
        result = {}
        for row in reader:
            if not all(str(row.get(k) or '').strip() for k in ['subject', 'role', 'series_name', 'reason']):
                raise ValueError('Every series selection needs a recorded reason')
            key = row['subject'], row['role']
            if key in result:
                raise ValueError(f'Duplicate series selection: {key}')
            result[key] = row
    return result


def choose_sources(scan, runs, selections=None):
    selections = selections or {}
    requested = [f'{int(r):02d}' for r in runs]
    if not requested or len(set(requested)) != len(requested) or not set(requested).issubset({'01', '02', '03', '04'}):
        raise ValueError('Choose unique runs from 01, 02, 03, 04')
    result = []
    for role in ['T1w', 'T2w', *[f'run-{r}' for r in requested]]:
        candidates = scan['roles'][role]
        decision = selections.get((scan['subject'], role))
        keep_all_t1 = bool(decision and role == 'T1w' and decision['series_name'] == 'ALL')
        if decision and not keep_all_t1:
            candidates = [c for c in candidates if c['name'] == decision['series_name']]
        elif role == 'T2w' and not candidates:
            continue
        if (not keep_all_t1 and len(candidates) != 1) or not candidates or any(c['n_dicom'] == 0 for c in candidates):
            raise ValueError(f'{scan["subject"]} {role}: {len(candidates)} series; review series_candidates.tsv and va_series_selection.tsv')
        for candidate in candidates:
            source = dict(candidate)
            if decision:
                source['selection_reason'] = decision['reason']
            suffix = role
            if keep_all_t1:
                number = re.search(r'_(\d+)$', source['name'])
                if not number:
                    raise ValueError('Multi-T1 preservation requires distinct series-number labels')
                suffix = f'acq-series{number[1]}_T1w'
            result.append((role, suffix, source))
    return result


def convert_subject(scan, bids, records, dcm2niix, events, runs=('01', '02', '03', '04'), task='emotion', selections=None, gzip_level=6, *, expected_trials):
    """Convert explicit series and validated events; never overwrite raw or BIDS."""
    import nibabel as nib

    chosen = choose_sources(scan, runs, selections)
    if not 1 <= gzip_level <= 9:
        raise ValueError('gzip level must be 1..9')
    requested = [f'{int(r):02d}' for r in runs]
    available = {r['run']: r for r in scan['runs']}
    if any(not available[r]['logs_present'] for r in requested):
        raise ValueError(f'{scan["subject"]}: trial/marker logs missing for selected runs')
    bids, records = Path(bids).resolve(), Path(records).resolve()
    nonoverlap([scan['raw_folder'], bids, records])
    if not Path(dcm2niix).is_file():
        raise FileNotFoundError(dcm2niix)
    subject = scan['subject']
    target = bids / subject
    manifest = records / 'conversion' / f'{subject}.json'
    raw_root = Path(scan['raw_folder']).resolve().parent
    sources = [('func' if role.startswith('run-') else 'anat',
                f'task-{task}_{role}_bold' if role.startswith('run-') else suffix, source)
               for role, suffix, source in chosen]
    sanitized_sources = [
        (
            modality,
            suffix,
            {
                **source,
                'name': redact_date_tokens(source['name']),
                'path': sanitize_storage_path(source['path'], root=raw_root, placeholder='<RAW_ROOT>'),
            },
        )
        for modality, suffix, source in sources
    ]
    fingerprint = hashlib.sha256(
        json.dumps(dict(sources=sanitized_sources, runs=requested, task=task, expected_trials=expected_trials), sort_keys=True).encode()
    ).hexdigest()
    if target.exists():
        prior = json.loads(manifest.read_text(encoding='utf-8')) if manifest.exists() else {}
        if prior.get('status') != 'complete' or prior.get('source_fingerprint') != fingerprint:
            raise FileExistsError(f'Existing BIDS subject is not a matching completed import: {target}')
        for item in prior['outputs']:
            path = bids / item['path']
            if not path.is_file() or path.stat().st_size != item['size'] or path.stat().st_mtime_ns != item['mtime_ns']:
                raise ValueError(f'Converted input changed: {path}')
            if 'sha256' in item and hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
                raise ValueError(f'Converted table/sidecar changed: {path}')
        return prior
    bids.mkdir(parents=True, exist_ok=True)
    # Certain dcm2niix builds exit 3 for the informational -v command.
    version = subprocess.run([str(dcm2niix), '-v'], capture_output=True, text=True, check=False)
    version_text = version.stdout + version.stderr
    if version.returncode not in {0, 3} or not re.search(r'v1\.0\.\d+', version_text):
        raise ValueError('Cannot obtain dcm2niix version')
    description = bids / 'dataset_description.json'
    with BIDS_WRITE_LOCK:
        if not description.exists():
            write_json(description, dict(Name='Emotion MRI split-drive import', BIDSVersion='1.10.0', DatasetType='raw',
                            GeneratedBy=[dict(Name='dcm2niix', Version=(version.stdout + version.stderr).strip())]))
        elif json.loads(description.read_text(encoding='utf-8')).get('DatasetType') != 'raw':
            raise ValueError('Import target must be a raw BIDS dataset')
    stage = bids / '.conversion_staging' / subject
    if stage.exists():
        raise FileExistsError(f'Incomplete conversion staging retained for inspection: {stage}')
    stage.mkdir(parents=True)
    target.mkdir()
    log_path = records / 'conversion' / f'{subject}.log'
    log_path.parent.mkdir(parents=True, exist_ok=True)
    chosen_names = {s[2]['name'] for s in sources}
    payload = dict(
        status='running',
        utc=utc(),
        subject=subject,
        raw_folder=sanitize_storage_path(scan['raw_folder'], root=raw_root, placeholder='<RAW_ROOT>'),
        gzip_level=gzip_level,
        source_fingerprint=fingerprint,
        sources=sanitized_sources,
        selected_runs=requested,
        excluded_series=[redact_date_tokens(x['name']) for x in scan['series'] if x['name'] not in chosen_names],
        note='Task-only import: scout/Moco/rest and incomplete GRE omitted; SyN SDC requested later.',
    )
    write_json(manifest, payload)
    try:
        with log_path.open('w', encoding='utf-8') as log:
            for modality, suffix, source in sources:
                converted = stage / suffix
                converted.mkdir()
                command = [str(dcm2niix), '-b', 'y', '-ba', 'y', '-z', 'y', f'-{gzip_level}', '-i', 'n', '-m', 'y', '-o', str(converted), source['path']]
                logged_command = [
                    '<DCM2NIIX>', '-b', 'y', '-ba', 'y', '-z', 'y', f'-{gzip_level}', '-i', 'n', '-m', 'y',
                    '-o', f'<BIDS_STAGING>/{subject}/{suffix}',
                    sanitize_storage_path(source['path'], root=raw_root, placeholder='<RAW_ROOT>'),
                ]
                log.write(json.dumps(logged_command) + '\n')
                log.flush()
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
                images = list(converted.glob('*.nii.gz'))
                if len(images) != 1:
                    raise ValueError(f'{subject} {suffix}: expected one converted NIfTI, found {len(images)}')
                image = images[0]
                sidecar = image.with_name(image.name[:-7] + '.json')
                metadata = json.loads(sidecar.read_text(encoding='utf-8-sig'))
                shape = nib.load(image).shape
                if modality == 'func':
                    if len(shape) != 4 or shape[3] < 1 or float(metadata.get('RepetitionTime', 0)) <= 0:
                        raise ValueError(f'Invalid converted BOLD shape/TR: {shape}')
                    metadata['TaskName'] = task
                elif len(shape) != 3:
                    raise ValueError(f'Invalid anatomical image shape: {shape}')
                folder = target / modality
                folder.mkdir(exist_ok=True)
                shutil.move(str(image), folder / f'{subject}_{suffix}.nii.gz')
                write_json(folder / f'{subject}_{suffix}.json', metadata)
        prepared = prepare_bids_events(
            events,
            bids,
            task=task,
            duration=8.0,
            trigger_code=12,
            equipment=2,
            expected_trials=expected_trials,
            participant_label=[subject],
        )
        # Shared task sidecar is immutable and verified; individual events are new.
        shared = bids / f'task-{task}_events.json'
        expected_sidecar = events_sidecar(task, 8.0, 12)
        with BIDS_WRITE_LOCK:
            if shared.exists() and json.loads(shared.read_text(encoding='utf-8')) != expected_sidecar:
                raise ValueError('Existing events sidecar differs from current confirmed protocol')
            if not shared.exists():
                write_json(shared, expected_sidecar)
        if any(item.destination.exists() for item in prepared):
            raise FileExistsError('Refusing to overwrite event files')
        for item in prepared:
            item.events.to_csv(item.destination, sep='\t', index=False, encoding='utf-8', lineterminator='\n', float_format='%.3f')
        with BIDS_WRITE_LOCK:
            labels = sorted(p.name for p in bids.glob('sub-*') if p.is_dir())
            temporary = bids / 'participants.tsv.tmp'
            temporary.write_text('participant_id\n' + '\n'.join(labels) + '\n', encoding='utf-8')
            temporary.replace(bids / 'participants.tsv')
        outputs = []
        for path in sorted(target.rglob('*')):
            if path.is_file():
                item = dict(path=path.relative_to(bids).as_posix(), size=path.stat().st_size, mtime_ns=path.stat().st_mtime_ns)
                if path.suffix in {'.json', '.tsv'}:
                    item['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
                outputs.append(item)
        payload.update(status='complete', utc=utc(), outputs=outputs, n_trials=sum(len(item.events) for item in prepared))
        write_json(manifest, payload)
        # Only conversion staging, never raw or BIDS participant data, is disposable.
        boundary = (bids / '.conversion_staging').resolve()
        if stage.resolve().parent != boundary or stage.resolve().name != subject:
            raise ValueError('Unexpected conversion staging location')
        if boundary.parent != bids or stage.is_symlink():
            raise ValueError('Staging must remain inside the managed BIDS directory')
        shutil.rmtree(stage)
        return payload
    except Exception as error:
        payload.update(status='failed', utc=utc(), error=redact_date_tokens(str(error)))
        write_json(manifest, payload)
        raise
