#!/usr/bin/env python3
"""Pinned Docker fMRIPrep runner. Preview by default; execution requires --execute."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from emotion_fmri.va import cohort, load_settings
from emotion_fmri.bids import parse_bids_entities


def disjoint_directories(paths):
    resolved = [Path(p).resolve() for p in paths]
    for i, left in enumerate(resolved):
        for right in resolved[i+1:]:
            if left == right or left.is_relative_to(right) or right.is_relative_to(left):
                raise ValueError(f'BIDS/output/work directories must not overlap: {left}, {right}')


def build_command(cfg, args):
    from emotion_fmri.va_imaging import discover
    # Do not launch a smaller/different task cohort because requested runs are absent.
    selected_runs = discover(cfg, preprocessed=False)
    subjects = sorted(cohort(cfg).subject.unique())
    bids = Path(cfg['paths']['bids'])
    output = Path(cfg['paths']['fmriprep'])
    work = args.work_dir.resolve()
    disjoint_directories([bids, output, work])
    protected_dirs = [*(ROOT / name for name in ('src', 'scripts', 'config', 'tests', 'docs', 'examples'))]
    if cfg['paths'].get('ratings'):
        protected_dirs.append(Path(cfg['paths']['ratings']).resolve())
    for path in [output, work]:
        for protected in protected_dirs:
            if path == ROOT or path == protected or path.is_relative_to(protected):
                raise ValueError(f'Unsafe preprocessing output/work path: {path}')
    if args.nthreads < 1 or not 1 <= args.omp_nthreads <= args.nthreads or args.mem_mb < 1024:
        raise ValueError('Invalid threads/memory settings')
    if not (bids / 'dataset_description.json').is_file():
        raise FileNotFoundError('BIDS dataset_description.json is missing')
    for subject in subjects:
        if not (bids / subject / 'anat').is_dir() or not list((bids / subject / 'anat').glob('*_T1w.nii.gz')):
            raise FileNotFoundError(f'{subject}: missing T1w')
        # Docker receives a participant and task filter, not a per-run filter.
        # Refuse a mismatch instead of processing runs that the user excluded.
        requested = {r['raw'].resolve() for r in selected_runs if r['subject'] == subject}
        actual = {p.resolve() for p in (bids / subject).rglob('*_bold.nii*')
                  if p.name.endswith(('.nii', '.nii.gz'))
                  and parse_bids_entities(p).get('task') == cfg['dataset']['task']}
        if actual != requested:
            raise ValueError(f'{subject}: preprocessing cohort must list all task runs in this BIDS input')
    license_file = Path(args.license).resolve() if args.license else None
    license_mount = str(license_file) if license_file else '<FREESURFER_LICENSE>'
    cmd = [str(getattr(args, 'docker_executable', 'docker')), 'run', '--rm', '-v', f'{bids}:/data:ro', '-v', f'{output}:/out',
           '-v', f'{work}:/work', '-v', f'{license_mount}:/license.txt:ro', args.image,
           '/data', '/out', 'participant', '--participant-label', *[s.removeprefix('sub-') for s in subjects],
           '--task-id', cfg['dataset']['task'], '--output-spaces',
           f'{cfg["dataset"]["space"]}:res-{cfg["dataset"]["resolution"]}',
           '--fs-license-file', '/license.txt',
           '--nthreads', str(args.nthreads), '--omp-nthreads', str(args.omp_nthreads),
           '--mem-mb', str(args.mem_mb), '--notrack', '--stop-on-first-crash', '-w', '/work']
    if getattr(args, 'quick_smoke', False):
        cmd += ['--fs-no-reconall', '--sloppy']
    else:
        cmd += ['--use-syn-sdc', 'error']
    return cmd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=ROOT / 'config/study.yaml')
    p.add_argument('--license', '--license-file', default=os.environ.get('FS_LICENSE'))
    p.add_argument('--docker-executable', default='docker', help='docker.exe path when Docker is not on PATH')
    p.add_argument('--image', default='nipreps/fmriprep:25.2.1')
    p.add_argument('--work-dir', type=Path, default=ROOT / 'work/fmriprep_va')
    p.add_argument('--nthreads', type=int, default=8)
    p.add_argument('--omp-nthreads', type=int, default=8)
    p.add_argument('--mem-mb', type=int, default=12000)
    p.add_argument('--quick-smoke', action='store_true',
                   help='Testing only: skip FreeSurfer surface reconstruction and SyN SDC; use sloppy mode')
    p.add_argument('--execute', action='store_true')
    args = p.parse_args(); cfg = load_settings(args.config)
    cmd = build_command(cfg, args)
    # Keep the license host path out of the display and retained provenance.
    recorded = ['<FS_LICENSE>:/license.txt:ro' if x.endswith(':/license.txt:ro') else x for x in cmd]
    print('Docker argument array (license host path omitted):')
    print(json.dumps(recorded, indent=2))
    if args.quick_smoke:
        print('QUICK SMOKE ONLY: outputs are not valid for scientific inference or the final cohort.')
    bids = Path(cfg['paths']['bids'])
    bom = [str(x) for x in bids.rglob('*') if x.is_file() and x.suffix in {'.json', '.tsv'} and x.read_bytes().startswith(b'\xef\xbb\xbf')]
    if bom:
        print(f'BIDS BOM files: {len(bom)}. Use prepare_bids_copy.py to normalize a separate copy before execution.')
    if not args.execute:
        print('Preview only. No Docker, downloads, preprocessing or source modifications performed.')
        return 0
    if bom:
        raise ValueError('BIDS text files contain BOM; normalize a copy and configure paths.bids to that copy')
    if not args.license or not Path(args.license).is_file():
        raise FileNotFoundError('Provide a FreeSurfer license with --license or FS_LICENSE')
    if not shutil.which(args.docker_executable):
        raise FileNotFoundError(f'Docker executable not found: {args.docker_executable}')
    subprocess.run([str(args.docker_executable), 'info'], check=True, stdout=subprocess.DEVNULL)
    output, work = Path(cfg['paths']['fmriprep']), args.work_dir.resolve()
    for path in [output, work]:
        if path.exists() and any(path.iterdir()):
            raise FileExistsError(f'Select empty work and output directories for a new job: {path}')
    output.mkdir(parents=True, exist_ok=True); work.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    record = output / f'launch_{stamp}.json'
    payload = dict(command=recorded, status='running', subjects=sorted(cohort(cfg).subject.unique()),
                   fmriprep_image=args.image, space=cfg['dataset']['space'], resolution=cfg['dataset']['resolution'],
                   quick_smoke=args.quick_smoke,
                   note=('Testing only; do not use these outputs for scientific inference.' if args.quick_smoke else
                         'BIDS validation is enabled. Review fMRIPrep HTML before statistical analysis.'))
    record.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    result = subprocess.run(cmd, check=False)
    payload.update(status='complete' if result.returncode == 0 else 'failed', exit_code=result.returncode)
    inspect = subprocess.run([str(args.docker_executable), 'image', 'inspect', args.image, '--format', '{{json .RepoDigests}}'],
                             capture_output=True, text=True, check=False)
    payload['image_repo_digests'] = inspect.stdout.strip()
    record.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    return result.returncode


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        print(f'BLOCKED: {error}', file=sys.stderr)
        raise SystemExit(2)
