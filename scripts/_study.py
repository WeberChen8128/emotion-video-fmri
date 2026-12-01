"""Shared command-line options and cohort checks for the study-specific drivers."""
import argparse
from pathlib import Path

from emotion_fmri.va import cohort, load_settings

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config/study.yaml"


def parser(description):
    cli = argparse.ArgumentParser(description=description)
    cli.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                     help="Study YAML; paths are relative to its project root.")
    return cli


def group_subsets(cfg, subjects):
    """Keep all available participants for the primary analysis and each declared sensitivity set."""
    selections = {"all": []}
    for name, excluded in cfg.get("secondary_exclusions", {}).items():
        if name in selections or not isinstance(excluded, list) or set(excluded) - set(subjects):
            raise ValueError(f"Invalid sensitivity specification: {name}")
        selections[name] = excluded
    for name, excluded in selections.items():
        kept = [subject for subject in subjects if subject not in excluded]
        if len(kept) < cfg["inference"]["min_subjects"]:
            raise ValueError(f"Too few participants for group inference: {name}")
        yield name, kept


def check_trial_targets(cfg, targets, rois):
    """Check every planned participant/run/ROI cell before pooling subject estimates."""
    planned = cohort(cfg)
    expected = {(row.subject, row.run, roi) for row in planned.itertuples() for roi in rois}
    cells = targets.groupby(["subject", "run", "roi"]).size()
    if set(cells.index) != expected or not cells.eq(cfg["dataset"]["expected_trials"]).all():
        raise ValueError("Trial target cells differ from the cohort and expected trials per run")
    if targets.duplicated(["subject", "run", "roi", "video_id"]).any():
        raise ValueError("Duplicate video within a participant/run/ROI cell")
    return planned.subject.nunique()
