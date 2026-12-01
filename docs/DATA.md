# Data and input contracts

The public example generates all predictors, events and BOLD signals from a random seed. Empirical inputs and outputs, including aggregate findings, are held privately.

| Input | Required content |
|---|---|
| BIDS task runs | Each included functional run has a BOLD file and an events TSV with `onset` and `duration` in seconds, and a string `video_id`. Preserve leading zeroes in identifiers. |
| Cohort TSV | One decision per subject and run with `subject`, `run`, `include`, `reason`. Construct this table for the analysis dataset. |
| Stimulus ratings | The reader accepts `subject_label`, `video_no`, `valence_rating`, `arousal_rating`. Each rater-video pair occurs once. Aggregate valid ratings separately per dimension, preserving the counts and SDs. A reviewed video-level table can supply `video_id`, `valence` and `arousal`. |
| Visual features | One row per string video ID, with numeric `brightness_mean`, `contrast_rms_mean`, `motion_mean` and `flicker_mean`. The input interface starts with computed features. The original frame-level extractor and stimulus movies are outside this release. |
| Imaging derivatives | Matched fMRIPrep preprocessed BOLD, mask, confounds and timing sidecar; anatomical labels and transforms for subject-specific ROI analyses. Document acquisition and preprocessing choices for each dataset. |

Set cohort decisions, timing, processing overrides and sensitivity checks in your private configuration. Source-stage manifests generated on a different machine refer to its local files; build new analysis stages under the configured output tree.

Generated run logs, input manifests, HTML reports and caches can contain absolute paths or participant information. Keep them in local output directories. The source archive supplies no code reuse license pending a decision by the rights holders. Third-party software and datasets have their own terms.
