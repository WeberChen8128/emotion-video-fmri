"""Check completed fMRIPrep files, scanner timing, and event alignment before modelling."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from emotion_fmri.storage import validate_preprocessing
from emotion_fmri.va import load_settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'config/study.yaml')
    parser.add_argument('--launch-record', type=Path, required=True)
    parser.add_argument('--save-json', type=Path, help='Create a new private audit report at this path')
    args = parser.parse_args()
    cfg = load_settings(args.config)
    # A launch record belongs to one derivative root. For a repaired subject
    # use that root and a matching technical cohort to avoid mixing runs.
    if cfg.get('preprocessed_subject_roots'):
        parser.error('Use one derivative root and its matching launch record per QC invocation')
    result = validate_preprocessing(cfg, args.launch_record)
    if args.save_json:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        with args.save_json.open('x', encoding='utf-8') as file:
            json.dump(result, file, indent=2)
    print(f'{len(result["runs"])} runs passed engineering checks. Review participant HTML reports before inference.')


if __name__ == '__main__':
    main()
