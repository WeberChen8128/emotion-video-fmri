#!/usr/bin/env python3
"""Convert validated trial/marker logs into BIDS events.tsv files."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from emotion_fmri.events import PreparedEvents, prepare_bids_events, write_bids_events  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event-dir", type=Path, required=True)
    parser.add_argument("--bids-dir", type=Path, required=True)
    parser.add_argument("--task", default="emotion", help="BIDS task label to match (default: emotion).")
    parser.add_argument("--duration", type=float, default=8.0, help="Video duration in seconds (default: 8).")
    parser.add_argument("--trigger-code", type=int, default=12, help="Scanner-start marker code (default: 12).")
    parser.add_argument("--equipment", type=int, default=2, help="Equipment number encoded in source names (default: 2).")
    parser.add_argument("--expected-trials", type=int, required=True, help="Expected trials per run from the acquisition protocol.")
    parser.add_argument(
        "--participant-label",
        nargs="+",
        help="Optional BIDS participant labels, with or without the sub- prefix.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace existing event files after validation succeeds.")
    parser.add_argument("--dry-run", action="store_true", help="Validate and report without writing files.")
    return parser


def prepare(args: argparse.Namespace) -> list[PreparedEvents]:
    return prepare_bids_events(
        args.event_dir,
        args.bids_dir,
        task=args.task,
        duration=args.duration,
        trigger_code=args.trigger_code,
        equipment=args.equipment,
        expected_trials=args.expected_trials,
        participant_label=getattr(args, "participant_label", None),
    )


def write(prepared: list[PreparedEvents], args: argparse.Namespace) -> None:
    write_bids_events(
        prepared,
        args.bids_dir,
        task=args.task,
        duration=args.duration,
        trigger_code=args.trigger_code,
        overwrite=getattr(args, "overwrite", False),
    )


def main() -> int:
    args = build_parser().parse_args()
    prepared = prepare(args)
    total_trials = sum(len(item.events) for item in prepared)
    trailing = [
        item.scan_duration - float((item.events["onset"] + item.events["duration"]).max())
        for item in prepared
    ]
    print(
        f"Validated {len(prepared)} runs / {total_trials} trials; "
        f"post-event scan coverage ranges from {min(trailing):.3f}s to {max(trailing):.3f}s."
    )
    if args.dry_run:
        for item in prepared:
            print(f"DRY RUN {item.subject} run-{item.run}: {item.trial_log.name} -> {item.destination}")
        return 0
    write(prepared, args)
    print(f"Wrote {len(prepared)} BIDS events.tsv files and task-{args.task}_events.json to {args.bids_dir.resolve()}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
