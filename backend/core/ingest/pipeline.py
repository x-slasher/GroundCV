"""Ingest: safe open, clean-ups, cleaned baseline, region map (PLAN 4.2 steps 1 and 2).

The cleaned baseline (tracked changes accepted, comments stripped) is saved once into the
working folder. Every later diff compares against it (R2).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from core import tracing
from core.config import Settings
from core.docx_package import DocxPackage
from core.ingest.comments import strip_comments
from core.ingest.region_map import RegionMap, build_region_map, edit_mode, editable_ratio
from core.ingest.tracked_changes import accept_all, has_tracked_changes

BASELINE_NAME = "baseline.docx"


@dataclass
class IngestResult:
    package: DocxPackage  # opened from the cleaned baseline
    baseline: Path
    region_map: RegionMap
    had_tracked_changes: bool
    had_comments: bool
    editable_ratio: float

    @property
    def analysis_only(self) -> bool:
        return edit_mode(self.region_map.regions) == "none"

    @property
    def hidden_chars(self) -> int:
        return self.region_map.hidden_chars


@tracing.traced("ingest")
def ingest(path: Path, work_dir: Path, settings: Settings | None = None) -> IngestResult:
    work_dir = Path(work_dir)
    upload = DocxPackage.open(path, work_dir, settings)
    tracked = has_tracked_changes(upload)
    if tracked:
        accept_all(upload)
    had_comments = strip_comments(upload)
    baseline = upload.save(work_dir / BASELINE_NAME)
    package = DocxPackage.open(baseline, work_dir, settings)
    region_map = build_region_map(package)
    return IngestResult(
        package=package,
        baseline=baseline,
        region_map=region_map,
        had_tracked_changes=tracked,
        had_comments=had_comments,
        editable_ratio=editable_ratio(region_map.regions),
    )
