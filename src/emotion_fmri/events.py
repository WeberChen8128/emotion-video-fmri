"""Trial-marker log validation and BIDS events.tsv construction."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import nibabel as nib
import numpy as np
import pandas as pd

from .bids import find_bold_files, parse_bids_entities


class EventLogConversionError(ValueError):
    """Raised when a raw trial/marker pair cannot be converted without guessing."""


RAW_TRIAL_COLUMNS = ("ID", "Block", "Equipment", "name_video", "video_type")
RAW_MARK_COLUMNS = ("mark_name", "time")
BIDS_EVENT_COLUMNS = ("onset", "duration", "trial_type", "video_id", "value")


@dataclass(frozen=True)
class PreparedEvents:
    subject: str
    run: str
    bold: Path
    trial_log: Path
    marker_log: Path
    destination: Path
    events: pd.DataFrame
    scan_duration: float


def _required_columns(frame: pd.DataFrame, required: Sequence[str], *, source: str | Path) -> None:
    missing = sorted(set(required).difference(frame.columns))
    if missing:
        raise EventLogConversionError(f"{source}: missing required columns {missing}.")


def _integer_series(values: pd.Series, *, column: str, source: str | Path) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    invalid = ~np.isfinite(numeric.to_numpy(dtype=float)) | ~np.equal(numeric, np.floor(numeric))
    if invalid.any():
        rows = list(values.index[invalid][:10])
        raise EventLogConversionError(f"{source}: column '{column}' has non-integer values at rows {rows}.")
    return numeric.astype(int)


def convert_event_log_pair(
    trials: pd.DataFrame,
    markers: pd.DataFrame,
    *,
    duration: float,
    trigger_code: int = 12,
    expected_trials: int | None = None,
    subject_id: str | int | None = None,
    block: str | int | None = None,
    equipment: str | int = 2,
    trial_source: str | Path = "trial log",
    marker_source: str | Path = "marker log",
) -> pd.DataFrame:
    """Convert one validated trial/marker pair to a BIDS events table.

    The first marker is the scanner-start trigger and defines ``onset == 0``.
    Each subsequent marker must match the corresponding trial's ``video_type``;
    no positional shift or missing marker is repaired heuristically.
    """

    trials = trials.copy()
    markers = markers.copy()
    _required_columns(trials, RAW_TRIAL_COLUMNS, source=trial_source)
    _required_columns(markers, RAW_MARK_COLUMNS, source=marker_source)
    if not np.isfinite(duration) or duration <= 0:
        raise EventLogConversionError(f"duration must be a positive finite number, got {duration!r}.")
    if expected_trials is not None and len(trials) != expected_trials:
        raise EventLogConversionError(
            f"{trial_source}: expected {expected_trials} trials, found {len(trials)}."
        )
    if len(markers) != len(trials) + 1:
        raise EventLogConversionError(
            f"{marker_source}: expected one trigger plus {len(trials)} trial markers, found {len(markers)} rows."
        )

    trial_codes = _integer_series(trials["video_type"], column="video_type", source=trial_source)
    marker_codes = _integer_series(markers["mark_name"], column="mark_name", source=marker_source)
    if int(marker_codes.iloc[0]) != int(trigger_code):
        raise EventLogConversionError(
            f"{marker_source}: first marker must be trigger code {trigger_code}, found {marker_codes.iloc[0]}."
        )
    observed_codes = marker_codes.iloc[1:].reset_index(drop=True)
    expected_codes = trial_codes.reset_index(drop=True)
    mismatch = observed_codes.ne(expected_codes)
    if mismatch.any():
        rows = list(np.flatnonzero(mismatch.to_numpy())[:10])
        details = [
            f"trial {row + 1}: expected {expected_codes.iloc[row]}, found {observed_codes.iloc[row]}"
            for row in rows
        ]
        raise EventLogConversionError(
            f"{marker_source}: marker codes do not match trial video_type order ({'; '.join(details)})."
        )

    timestamps = pd.to_datetime(
        markers["time"].astype(str).str.strip(),
        format="%Y-%m-%d %H:%M:%S.%f",
        errors="coerce",
    )
    invalid_time = timestamps.isna()
    if invalid_time.any():
        rows = list(markers.index[invalid_time][:10])
        raise EventLogConversionError(f"{marker_source}: invalid timestamps at rows {rows}.")
    intervals = timestamps.diff().dt.total_seconds().iloc[1:]
    nonpositive = intervals.le(0)
    if nonpositive.any():
        rows = [int(index) for index in intervals.index[nonpositive][:10]]
        raise EventLogConversionError(
            f"{marker_source}: timestamps must be strictly increasing; violations at rows {rows}."
        )

    if subject_id is not None:
        logged_subjects = _integer_series(trials["ID"], column="ID", source=trial_source)
        expected_subject = int(subject_id)
        if not logged_subjects.eq(expected_subject).all():
            raise EventLogConversionError(
                f"{trial_source}: ID values do not all match expected subject {expected_subject}."
            )
    if block is not None:
        logged_blocks = _integer_series(trials["Block"], column="Block", source=trial_source)
        expected_block = int(block)
        if not logged_blocks.eq(expected_block).all():
            raise EventLogConversionError(
                f"{trial_source}: Block values do not all match expected block {expected_block}."
            )
    logged_equipment = _integer_series(trials["Equipment"], column="Equipment", source=trial_source)
    if not logged_equipment.eq(int(equipment)).all():
        raise EventLogConversionError(
            f"{trial_source}: Equipment values do not all match expected equipment {int(equipment)}."
        )

    video_ids = trials["name_video"].astype(str).str.strip()
    blank_ids = video_ids.eq("") | video_ids.str.lower().isin({"nan", "none"})
    if blank_ids.any():
        rows = list(trials.index[blank_ids][:10])
        raise EventLogConversionError(f"{trial_source}: blank name_video values at rows {rows}.")
    if video_ids.duplicated().any():
        rows = list(trials.index[video_ids.duplicated(keep=False)][:10])
        raise EventLogConversionError(f"{trial_source}: duplicate name_video values at rows {rows}.")

    onsets = (timestamps.iloc[1:].reset_index(drop=True) - timestamps.iloc[0]).dt.total_seconds()
    if len(onsets) > 1:
        overlap = onsets.iloc[:-1].to_numpy(dtype=float) + float(duration) > onsets.iloc[1:].to_numpy(dtype=float)
        if overlap.any():
            rows = list(np.flatnonzero(overlap)[:10])
            raise EventLogConversionError(
                f"{marker_source}: {duration:g}-second videos overlap the next onset at trials "
                f"{[row + 1 for row in rows]}."
            )

    return pd.DataFrame(
        {
            "onset": onsets.to_numpy(dtype=float),
            "duration": np.full(len(trials), float(duration)),
            "trial_type": trial_codes.map(lambda value: f"type-{value}").to_numpy(),
            "video_id": video_ids.to_numpy(),
            "value": trial_codes.to_numpy(dtype=int),
        },
        columns=BIDS_EVENT_COLUMNS,
    )


def _event_destination(bold: Path) -> Path:
    name = re.sub(r"_bold\.nii(?:\.gz)?$", "_events.tsv", bold.name)
    if name == bold.name:
        raise EventLogConversionError(f"Cannot derive events filename from BOLD image: {bold}")
    return bold.with_name(name)


def _source_id(subject_label: str, event_dir: Path, *, equipment: int, block: int) -> str:
    candidates = [subject_label]
    if subject_label.isdigit():
        candidates.append(str(int(subject_label)))
    for candidate in dict.fromkeys(candidates):
        path = event_dir / f"{candidate}-Equipment{equipment}-Block{block}.csv"
        if path.is_file():
            return candidate
    return candidates[-1]


def _bold_scan_duration(bold: Path) -> float:
    sidecar = Path(re.sub(r"\.nii(?:\.gz)?$", ".json", str(bold)))
    if not sidecar.is_file():
        raise EventLogConversionError(f"Missing BOLD JSON sidecar: {sidecar}")
    try:
        metadata = json.loads(sidecar.read_text(encoding="utf-8-sig"))
        repetition_time = float(metadata["RepetitionTime"])
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise EventLogConversionError(f"Cannot read a valid RepetitionTime from {sidecar}: {error}") from error
    if not math.isfinite(repetition_time) or repetition_time <= 0:
        raise EventLogConversionError(f"RepetitionTime must be positive in {sidecar}.")
    try:
        shape = nib.load(str(bold)).shape
    except Exception as error:
        raise EventLogConversionError(f"Cannot read NIfTI header {bold}: {error}") from error
    if len(shape) != 4 or shape[3] < 1:
        raise EventLogConversionError(f"Task BOLD must be a non-empty 4D image, found shape {shape} in {bold}.")
    return float(shape[3]) * repetition_time


def _selected(subject: str, requested: set[str] | None) -> bool:
    if requested is None:
        return True
    plain = subject.removeprefix("sub-")
    normalized = str(int(plain)) if plain.isdigit() else plain
    return plain in requested or normalized in requested


def events_sidecar(task: str, duration: float, trigger_code: int) -> dict[str, object]:
    """Construct the shared BIDS events.json sidecar dictionary for a task."""

    levels = {
        f"type-{code}": f"Raw video_type code {code}; the semantic emotion-category codebook has not been supplied."
        for code in range(1, 6)
    }
    return {
        "onset": {
            "Description": f"Video onset relative to the scanner-start trigger marker {trigger_code}.",
            "Units": "s",
        },
        "duration": {
            "Description": f"Video presentation duration fixed by the confirmed task protocol ({duration:g} seconds).",
            "Units": "s",
        },
        "trial_type": {
            "Description": "Raw numeric video category represented without inventing semantic labels.",
            "Levels": levels,
        },
        "video_id": {"Description": "Stimulus identifier copied from name_video in the ordered trial log."},
        "value": {"Description": "Raw video_type/mark_name integer code (1-5)."},
    }


def prepare_bids_events(
    event_dir: str | Path,
    bids_dir: str | Path,
    *,
    task: str = "emotion",
    duration: float = 8.0,
    trigger_code: int = 12,
    equipment: int = 2,
    expected_trials: int,
    participant_label: Sequence[str] | None = None,
) -> list[PreparedEvents]:
    """Match BOLD runs in a BIDS dataset to raw trial/marker logs and validate timing."""

    event_root = Path(event_dir).resolve()
    bids_root = Path(bids_dir).resolve()
    if not event_root.is_dir():
        raise FileNotFoundError(f"Event-log directory does not exist: {event_root}")
    if not bids_root.is_dir():
        raise FileNotFoundError(f"BIDS directory does not exist: {bids_root}")
    if not re.fullmatch(r"[A-Za-z0-9]+", task):
        raise ValueError("Task label must contain only letters and numbers.")
    if expected_trials < 1:
        raise ValueError("expected_trials must be positive.")

    requested = None
    if participant_label:
        requested = {label.removeprefix("sub-") for label in participant_label}
        requested |= {str(int(label)) for label in requested if label.isdigit()}
    bolds = [
        path
        for path in find_bold_files(bids_root, task=task, preprocessed=False)
        if _selected(parse_bids_entities(path)["subject"], requested)
    ]
    if not bolds:
        raise FileNotFoundError(f"No task-{task} run-level BOLD images matched in {bids_root}.")

    prepared: list[PreparedEvents] = []
    destinations: set[Path] = set()
    for bold in bolds:
        entities = parse_bids_entities(bold)
        subject = entities["subject"]
        run = entities["run"]
        if not run.isdigit():
            raise EventLogConversionError(f"Run entity must be numeric for source Block mapping: {bold}")
        block = int(run)
        plain_subject = subject.removeprefix("sub-")
        source_id = _source_id(plain_subject, event_root, equipment=equipment, block=block)
        trial_log = event_root / f"{source_id}-Equipment{equipment}-Block{block}.csv"
        marker_log = event_root / f"{source_id}-Equipment{equipment}-Block{block}Mark.csv"
        if not trial_log.is_file() or not marker_log.is_file():
            missing = [str(path) for path in (trial_log, marker_log) if not path.is_file()]
            raise FileNotFoundError(f"Missing source event logs for {subject} run-{run}: {missing}")
        trials = pd.read_csv(trial_log, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        markers = pd.read_csv(marker_log, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        # Markers provide measured onset times relative to the scanner trigger;
        # presentation duration comes from the fixed task protocol.
        events = convert_event_log_pair(
            trials,
            markers,
            duration=duration,
            trigger_code=trigger_code,
            expected_trials=expected_trials,
            subject_id=source_id,
            block=block,
            equipment=equipment,
            trial_source=trial_log,
            marker_source=marker_log,
        )
        scan_duration = _bold_scan_duration(bold)
        event_end = float((events["onset"] + events["duration"]).max())
        if event_end > scan_duration + 1e-6:
            raise EventLogConversionError(
                f"{trial_log}: last event ends at {event_end:.3f}s, beyond BOLD duration {scan_duration:.3f}s."
            )
        destination = _event_destination(bold)
        if destination in destinations:
            raise EventLogConversionError(f"Multiple BOLD inputs map to the same events file: {destination}")
        destinations.add(destination)
        prepared.append(
            PreparedEvents(
                subject,
                run,
                bold,
                trial_log,
                marker_log,
                destination,
                events,
                scan_duration,
            )
        )
    return prepared


def write_bids_events(
    prepared: Sequence[PreparedEvents],
    bids_dir: str | Path,
    *,
    task: str = "emotion",
    duration: float = 8.0,
    trigger_code: int = 12,
    overwrite: bool = False,
) -> None:
    """Write validated BIDS events.tsv files and the shared task events.json sidecar."""

    bids_root = Path(bids_dir).resolve()
    sidecar_path = bids_root / f"task-{task}_events.json"
    targets = [item.destination for item in prepared]
    sidecar = events_sidecar(task, duration, trigger_code)
    same_sidecar = sidecar_path.exists() and json.loads(
        sidecar_path.read_text(encoding="utf-8-sig")
    ) == sidecar
    if sidecar_path.exists() and not same_sidecar:
        targets.append(sidecar_path)
    existing = [path for path in targets if path.exists()]
    if existing and not overwrite:
        preview = "\n".join(f"  {path}" for path in existing[:10])
        extra = f"\n  ... and {len(existing) - 10} more" if len(existing) > 10 else ""
        raise FileExistsError(f"Event outputs already exist; use --overwrite to replace them:\n{preview}{extra}")

    for item in prepared:
        item.events.to_csv(
            item.destination,
            sep="\t",
            index=False,
            encoding="utf-8",
            lineterminator="\n",
            float_format="%.3f",
        )
    if not same_sidecar:
        sidecar_path.write_text(
            json.dumps(sidecar, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
