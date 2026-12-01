"""Convert one participant from the study scanner layout to a managed raw BIDS dataset."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from emotion_fmri.storage import (
    DEFAULT_SUBJECT_PATTERNS,
    choose_sources,
    convert_subject,
    nonoverlap,
    read_series_selection,
    scan_raw,
)


def _root_digest(path: Path) -> str:
    return hashlib.sha256(str(path.resolve()).encode('utf-8')).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir', type=Path, required=True)
    parser.add_argument('--event-dir', type=Path, required=True)
    parser.add_argument('--bids-dir', type=Path, required=True)
    parser.add_argument('--records', type=Path, required=True, help='Private directory for import audit records')
    parser.add_argument('--subject', required=True, help='Numeric scanner participant ID, with optional sub-')
    parser.add_argument('--runs', nargs='+', required=True, help='Explicit run numbers from 01 through 04')
    parser.add_argument('--expected-trials', type=int, required=True, help='Trial count from your acquisition protocol')
    parser.add_argument(
        '--subject-pattern',
        nargs='+',
        default=list(DEFAULT_SUBJECT_PATTERNS),
        help='Regular expression(s) with one capture group extracting the numeric subject ID from raw exam folders',
    )
    parser.add_argument('--selection', type=Path, help='Reviewed TSV resolving ambiguous series')
    parser.add_argument('--dcm2niix', default='dcm2niix')
    parser.add_argument('--execute', action='store_true', help='Perform a validated conversion; default is preview')
    args = parser.parse_args()
    if not re.fullmatch(r'(?:sub-)?[0-9]+', args.subject):
        parser.error('--subject must be a numeric participant label')
    if args.expected_trials < 1:
        parser.error('Expected trials must be positive')
    subject = f'sub-{int(args.subject.removeprefix("sub-"))}'
    raw, events, bids, records = (p.resolve() for p in (args.raw_dir, args.event_dir, args.bids_dir, args.records))
    # Permit a separate volume for every retained input or output. Disjoint roots
    # keep the importer from interpreting its own converted products as new scans.
    nonoverlap([raw, events, bids, records])
    scans = scan_raw(raw, events, subject_patterns=tuple(args.subject_pattern))
    if subject not in scans:
        parser.error('No matching participant in the supported scanner layout')
    scan = scans[subject]
    runs = [f'{int(run):02d}' for run in args.runs]
    selections = read_series_selection(args.selection) if args.selection else {}
    series = choose_sources(scan, runs, selections)
    if any(not run['logs_present'] for run in scan['runs'] if run['run'] in runs):
        parser.error('A selected run is missing its trial or marker log')
    print(f'{subject}: {len(series)} image series, {len(runs)} task runs')
    if not args.execute:
        print('Preview only. Pass --execute to convert these inputs.')
        return
    executable = shutil.which(args.dcm2niix)
    if executable is None:
        parser.error('dcm2niix was not found; install it or pass --dcm2niix')
    records.mkdir(parents=True, exist_ok=True)
    # Serialise writes to the shared participants table. Reuse only a BIDS root
    # created with these records, so an unrelated dataset's metadata stays intact.
    lock = records / 'import.lock'
    with lock.open('x', encoding='utf-8') as stream:
        stream.write(subject)
    try:
        marker = records / 'managed_import.json'
        profile = {
            'raw_sha256': _root_digest(raw),
            'events_sha256': _root_digest(events),
            'bids_sha256': _root_digest(bids),
        }
        if marker.exists():
            if json.loads(marker.read_text(encoding='utf-8')) != profile:
                raise ValueError('These records belong to other input/output roots')
        else:
            if bids.exists() and any(bids.iterdir()):
                raise ValueError('Select an empty BIDS root for the first import')
            marker.write_text(json.dumps(profile, indent=2), encoding='utf-8')
        result = convert_subject(scan, bids, records, executable, events, runs=runs, selections=selections,
                                 expected_trials=args.expected_trials)
        print(f'{subject}: {result["status"]}, {result["n_trials"]} events')
    finally:
        lock.unlink()


if __name__ == '__main__':
    main()
