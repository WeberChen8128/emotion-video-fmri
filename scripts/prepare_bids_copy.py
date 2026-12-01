#!/usr/bin/env python3
"""Copy BIDS to a new directory and strip UTF-8 BOM from JSON/TSV only.

Never changes source data; not a substitute for BIDS Validator or de-identification.
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _portable_bids_root(path: Path, placeholder: str) -> str:
    resolved = path.resolve()
    if resolved == ROOT:
        return '.'
    if resolved.is_relative_to(ROOT):
        return resolved.relative_to(ROOT).as_posix()
    return placeholder


def prepare(source, target):
    source, target = Path(source).resolve(), Path(target).resolve()
    if not (source / 'dataset_description.json').is_file():
        raise ValueError('Source must be a BIDS root')
    if target.exists() or target.is_relative_to(source) or source.is_relative_to(target):
        raise ValueError('Target must be a new directory disjoint from source')
    record = target.parent / f'{target.name}_copy_manifest.json'
    if record.exists():
        raise FileExistsError(f'Copy manifest already exists: {record}')
    if any(p.is_symlink() for p in source.rglob('*')):
        raise ValueError('Symlinks require an explicit copy policy')
    shutil.copytree(source, target)
    changed = []
    for path in sorted(target.rglob('*')):
        if path.is_file() and path.suffix in {'.json', '.tsv'}:
            data = path.read_bytes()
            if data.startswith(b'\xef\xbb\xbf'):
                path.write_bytes(data[3:])
                changed.append(dict(path=path.relative_to(target).as_posix(),
                                    original_sha256=hashlib.sha256(data).hexdigest(),
                                    normalized_sha256=hashlib.sha256(data[3:]).hexdigest()))
    # Kept outside BIDS to avoid adding non-BIDS files to validation.
    manifest = dict(
        source=_portable_bids_root(source, '<SOURCE_BIDS>'),
        target=_portable_bids_root(target, target.name),
        changes=changed,
    )
    record.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return changed


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--target', required=True, type=Path)
    args = parser.parse_args()
    print(f'Normalized {len(prepare(args.source, args.target))} BOM text files in a separate BIDS copy.')
