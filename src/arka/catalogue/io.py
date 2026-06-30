"""Machine-readable catalogue output, CSV and JSON.

Each catalogue is written as both a CSV (one row per event) and a JSON array of
the same flat records, so it can be ingested alongside the archive or queried
directly.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from arka.catalogue.records import CombinedRecord, HardRecord, SoftRecord


def _write(rows: list[dict], csv_path: Path, json_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        fields = list(rows[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    else:
        csv_path.write_text("", encoding="utf-8")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=2)


def write_soft_catalogue(records: list[SoftRecord], out_dir: Path, label: str) -> tuple[Path, Path]:
    rows = [r.to_flat() for r in records]
    csv_path = out_dir / f"catalogue_soft_{label}.csv"
    json_path = out_dir / f"catalogue_soft_{label}.json"
    _write(rows, csv_path, json_path)
    return csv_path, json_path


def write_hard_catalogue(records: list[HardRecord], out_dir: Path, label: str) -> tuple[Path, Path]:
    rows = [r.to_flat() for r in records]
    csv_path = out_dir / f"catalogue_hard_{label}.csv"
    json_path = out_dir / f"catalogue_hard_{label}.json"
    _write(rows, csv_path, json_path)
    return csv_path, json_path


def write_combined_catalogue(
    records: list[CombinedRecord], out_dir: Path, label: str
) -> tuple[Path, Path]:
    rows = [r.to_flat() for r in records]
    csv_path = out_dir / f"catalogue_combined_{label}.csv"
    json_path = out_dir / f"catalogue_combined_{label}.json"
    _write(rows, csv_path, json_path)
    return csv_path, json_path
