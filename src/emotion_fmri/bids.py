"""Lightweight BIDS entity parsing and BOLD file discovery."""

from __future__ import annotations

import re
from pathlib import Path


_ENTITY_RE = re.compile(r"(?:^|_)(sub|ses|task|acq|ce|rec|dir|run|echo|part|space|res|den|desc)-([^_]+)")


def _strip_extensions(name: str) -> str:
    for suffix in (".nii.gz", ".tsv.gz", ".json", ".tsv", ".csv", ".nii"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return Path(name).stem


def parse_bids_entities(path: str | Path) -> dict[str, str]:
    """Parse common BIDS entities from a filename independently of the OS."""

    name = Path(path).name
    stem = _strip_extensions(name)
    entities = {key: value for key, value in _ENTITY_RE.findall(stem)}
    if "sub" in entities:
        entities["subject"] = f"sub-{entities['sub']}"
    suffix = stem.rsplit("_", 1)[-1]
    if "-" not in suffix:
        entities["suffix"] = suffix
    return entities


def find_bold_files(
    root: str | Path,
    *,
    task: str,
    space: str | None = None,
    preprocessed: bool = False,
) -> list[Path]:
    pattern = "sub-*/func/*desc-preproc_bold.nii.gz" if preprocessed else "sub-*/func/*_bold.nii.gz"
    out: list[Path] = []
    for path in sorted(Path(root).glob(pattern)):
        ent = parse_bids_entities(path)
        if ent.get("task") != task or "run" not in ent:
            continue
        if space is not None and ent.get("space") != space:
            continue
        out.append(path)
    return out
