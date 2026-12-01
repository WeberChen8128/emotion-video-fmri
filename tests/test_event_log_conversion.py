from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from emotion_fmri.events import (  # noqa: E402
    BIDS_EVENT_COLUMNS,
    EventLogConversionError,
    convert_event_log_pair,
)


def sample_logs() -> tuple[pd.DataFrame, pd.DataFrame]:
    trials = pd.DataFrame(
        {
            "ID": ["10", "10"],
            "Block": ["1", "1"],
            "Equipment": ["2", "2"],
            "name_video": ["90001", "90002"],
            "video_type": ["5", "2"],
        }
    )
    markers = pd.DataFrame(
        {
            "mark_name": ["12", "5", "2"],
            "time": [
                "2000-01-01 12:00:00.000",
                "2000-01-01 12:00:06.250",
                "2000-01-01 12:00:23.500",
            ],
        }
    )
    return trials, markers


class EventLogConversionTests(unittest.TestCase):
    def test_converts_trigger_relative_onsets_and_fixed_duration(self) -> None:
        trials, markers = sample_logs()
        events = convert_event_log_pair(
            trials,
            markers,
            duration=8.0,
            expected_trials=2,
            subject_id=10,
            block=1,
        )
        self.assertEqual(tuple(events.columns), BIDS_EVENT_COLUMNS)
        np.testing.assert_allclose(events["onset"], [6.250, 23.500])
        np.testing.assert_allclose(events["duration"], [8.0, 8.0])
        self.assertEqual(events["trial_type"].tolist(), ["type-5", "type-2"])
        self.assertEqual(events["video_id"].tolist(), ["90001", "90002"])
        self.assertEqual(events["value"].tolist(), [5, 2])

    def test_rejects_wrong_start_trigger(self) -> None:
        trials, markers = sample_logs()
        markers.loc[0, "mark_name"] = "11"
        with self.assertRaisesRegex(EventLogConversionError, "first marker"):
            convert_event_log_pair(trials, markers, duration=8.0, expected_trials=2)

    def test_rejects_marker_trial_order_mismatch(self) -> None:
        trials, markers = sample_logs()
        markers.loc[2, "mark_name"] = "1"
        with self.assertRaisesRegex(EventLogConversionError, "do not match"):
            convert_event_log_pair(trials, markers, duration=8.0, expected_trials=2)

    def test_rejects_non_increasing_timestamps(self) -> None:
        trials, markers = sample_logs()
        markers.loc[2, "time"] = markers.loc[1, "time"]
        with self.assertRaisesRegex(EventLogConversionError, "strictly increasing"):
            convert_event_log_pair(trials, markers, duration=8.0, expected_trials=2)

    def test_rejects_source_metadata_mismatch(self) -> None:
        trials, markers = sample_logs()
        trials.loc[1, "Block"] = "2"
        with self.assertRaisesRegex(EventLogConversionError, "Block values"):
            convert_event_log_pair(
                trials,
                markers,
                duration=8.0,
                expected_trials=2,
                subject_id=10,
                block=1,
            )

    def test_preserves_leading_zero_in_video_identifier(self) -> None:
        trials, markers = sample_logs()
        trials.loc[0, "name_video"] = "0123"
        events = convert_event_log_pair(trials, markers, duration=8.0, expected_trials=2)
        self.assertEqual(events.loc[0, "video_id"], "0123")

    def test_rejects_duration_that_overlaps_next_video(self) -> None:
        trials, markers = sample_logs()
        with self.assertRaisesRegex(EventLogConversionError, "overlap"):
            convert_event_log_pair(trials, markers, duration=18.0, expected_trials=2)


if __name__ == "__main__":
    unittest.main()
