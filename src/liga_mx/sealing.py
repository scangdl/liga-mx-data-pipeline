"""SHA-256 sealing and immutable archiving for prediction CSV files."""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def seal_predictions(
    csv_path: str | Path,
    *,
    market: str,
    model_version: str,
    model_train_cut: str,
    sealed_at: datetime | None = None,
) -> dict[str, Any]:
    """Seal the current CSV and preserve an immutable, hash-named archive copy."""
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Prediction CSV not found: {csv_path}")

    sealed_at = sealed_at or datetime.now(timezone.utc)
    if sealed_at.tzinfo is None:
        sealed_at = sealed_at.replace(tzinfo=timezone.utc)
    sealed_at = sealed_at.astimezone(timezone.utc)
    timestamp = sealed_at.strftime("%Y%m%dT%H%M%SZ")
    sha256 = _sha256(csv_path)
    rows = len(pd.read_csv(csv_path))

    archive_dir = csv_path.parent / "sealed" / market
    archive_dir.mkdir(parents=True, exist_ok=True)
    archive_csv = archive_dir / f"{timestamp}_{sha256[:16]}.csv"
    archive_manifest = archive_csv.with_suffix(".manifest.json")
    if archive_csv.exists():
        if _sha256(archive_csv) != sha256:
            raise RuntimeError(f"Hash collision or modified archive: {archive_csv}")
    else:
        shutil.copyfile(csv_path, archive_csv)

    common = {
        "schema_version": 1,
        "market": market,
        "rows": rows,
        "model_version": model_version,
        "model_train_cut": model_train_cut,
        "sealed_at": sealed_at.isoformat().replace("+00:00", "Z"),
        "sha256": sha256,
        "archive_prediction_file": archive_csv.name,
        "archive_manifest_file": archive_manifest.name,
    }
    current_manifest = csv_path.with_suffix(".manifest.json")
    _write_json(current_manifest, {**common, "prediction_file": csv_path.name})
    _write_json(archive_manifest, {**common, "prediction_file": archive_csv.name})
    return {**common, "prediction_file": csv_path.name}


def verify_prediction_seal(manifest_path: str | Path) -> bool:
    """Verify both the file hash and row count recorded in a manifest."""
    manifest_path = Path(manifest_path)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        csv_path = manifest_path.parent / manifest["prediction_file"]
        return _sha256(csv_path) == manifest["sha256"] and len(pd.read_csv(csv_path)) == int(
            manifest["rows"]
        )
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return False


__all__ = ["seal_predictions", "verify_prediction_seal"]
