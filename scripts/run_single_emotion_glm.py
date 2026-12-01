"""Separate V-only and A-only BOLD GLMs, each before/after visual adjustment."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Provide fallback defaults prior to NumPy import; run() applies threads_per_worker from config/CLI.
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(key, '4')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from emotion_fmri.va_single_emotion import run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'config/single_emotion.yaml')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int)
    parser.add_argument('--threads-per-worker', type=int, help='Override threads_per_worker from the YAML configuration.')
    parser.add_argument('--subjects', nargs='+', help='Pilot selected subjects only; group inference waits for the complete cohort.')
    parser.add_argument('--aggregate-only', action='store_true')
    args = parser.parse_args()
    try:
        run(
            args.config.resolve(),
            ROOT,
            args.output,
            args.workers,
            args.subjects,
            args.aggregate_only,
            threads_per_worker=args.threads_per_worker,
        )
    except Exception as error:
        import yaml
        options = yaml.safe_load(args.config.read_text(encoding='utf-8'))
        out = (ROOT / (args.output or options['output'])).resolve()
        if (out / 'analysis_plan.json').exists():
            (out / 'state.json').write_text(json.dumps(dict(status='failed', error=repr(error)), indent=2), encoding='utf-8')
        raise


if __name__ == '__main__':
    main()
