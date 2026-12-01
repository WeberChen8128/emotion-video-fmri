"""Run ROI V/A coefficient stability analysis; no BOLD refit or preprocessing."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from emotion_fmri.va_stability import run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'config/stability.yaml')
    parser.add_argument('--output', type=Path, help='Use a new output directory without changing the source data.')
    parser.add_argument('--preflight-only', action='store_true', help='Validate all inputs and save audit tables only.')
    args = parser.parse_args()
    run(args.config.resolve(), ROOT, args.output, args.preflight_only)


if __name__ == '__main__':
    main()
