"""On-disk results: one directory per run, written chunk by chunk so runs can be resumed.

    <out>/<model>/<preset>/run.json        what was run, and with which software
    <out>/<model>/<preset>/parts/*.csv     one row per image (see attack.COLUMNS)
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

from . import UsageError


class Run:
    def __init__(self, path: Path, manifest: dict):
        self.path = path
        self.manifest = manifest

    @classmethod
    def open(cls, path: Path) -> "Run":
        return cls(path, json.loads((path / "run.json").read_text()))

    @classmethod
    def open_or_create(cls, path: Path, config: dict) -> "Run":
        """Resume the run stored at ``path``, or start it. ``config`` must not change."""
        if (path / "run.json").exists():
            run = cls.open(path)
            old = run.manifest["config"]
            changed = [k for k in sorted(old.keys() | config.keys()) if old.get(k) != config.get(k)]
            if changed:
                raise UsageError(
                    f"{path} holds a run with different settings ({', '.join(changed)}). "
                    "Use another --out directory, or delete it to start over."
                )
            return run
        run = cls(path, {"config": config, "sessions": []})
        (path / "parts").mkdir(parents=True, exist_ok=True)
        run._save_manifest()
        return run

    def add_session(self, session: dict) -> None:
        self.manifest["sessions"].append(session)
        self._save_manifest()

    def _save_manifest(self) -> None:
        _write_atomic(self.path / "run.json", json.dumps(self.manifest, indent=2) + "\n")

    def _part(self, chunk: int) -> Path:
        return self.path / "parts" / f"{chunk:05d}.csv"

    def has_chunk(self, chunk: int) -> bool:
        return self._part(chunk).exists()

    def write_chunk(self, chunk: int, rows: pd.DataFrame) -> None:
        _write_atomic(self._part(chunk), rows.to_csv(index=False))

    def images(self) -> pd.DataFrame:
        """All rows written so far, one per image."""
        parts = sorted((self.path / "parts").glob("*.csv"))
        if not parts:
            raise UsageError(f"{self.path} has no results yet")
        # An empty broken_by means "survived everything", not a missing value.
        rows = pd.concat(
            [pd.read_csv(p, dtype={"broken_by": str}, keep_default_na=False,
                         na_values={"broken_at": [""]}) for p in parts],
            ignore_index=True,
        )
        if rows["index"].duplicated().any():
            raise UsageError(f"{self.path} contains the same image twice")
        return rows


def find_runs(out: Path) -> list[Run]:
    return [Run.open(p.parent) for p in sorted(out.glob("*/*/run.json"))]


def _write_atomic(path: Path, text: str) -> None:
    """Write through a temporary file, so that an interrupted run never leaves half a file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)
