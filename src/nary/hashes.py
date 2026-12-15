"""Leak indexes of the test splits: splits/*_hashes.tsv, each replaced by the file of the same name
in data/splits_private/ when that exists.

The committed wild_khmer index has no text column (its labels are CC BY-NC, used with permission);
the full one stays in data/splits_private/ (git-ignored), so text leaks are still checked where it is.
"""
from __future__ import annotations

from pathlib import Path


def hash_files(splits_dir: Path) -> list[Path]:
    private = Path(splits_dir).parent / "data" / "splits_private"
    return [private / p.name if (private / p.name).exists() else p for p in sorted(Path(splits_dir).glob("*_hashes.tsv"))]
