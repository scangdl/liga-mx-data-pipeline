"""Prediction sealing, archiving, and tamper-detection tests."""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from liga_mx.sealing import seal_predictions, verify_prediction_seal


def test_seal_predictions_creates_verifiable_current_and_archived_files(tmp_path):
    csv_path = tmp_path / "btts_jornada.csv"
    pd.DataFrame(
        {
            "date": ["2026-12-10", "2026-12-13"],
            "home": ["Cruz Azul", "Chivas"],
            "away": ["Chivas", "Cruz Azul"],
            "p_btts": [0.63, 0.62],
        }
    ).to_csv(csv_path, index=False)

    manifest = seal_predictions(
        csv_path,
        market="btts",
        model_version="v3_test",
        model_train_cut="2026-06-01",
        sealed_at=datetime(2026, 12, 9, 12, 0, 0, tzinfo=timezone.utc),
    )

    current_manifest = tmp_path / "btts_jornada.manifest.json"
    archived_manifest = tmp_path / "sealed" / "btts" / manifest["archive_manifest_file"]
    assert current_manifest.exists()
    assert archived_manifest.exists()
    assert len(manifest["sha256"]) == 64
    assert manifest["rows"] == 2
    assert manifest["model_version"] == "v3_test"
    assert verify_prediction_seal(current_manifest)
    assert verify_prediction_seal(archived_manifest)


def test_seal_verification_detects_tampering(tmp_path):
    csv_path = tmp_path / "btts_jornada.csv"
    pd.DataFrame({"home": ["America"], "p_btts": [0.6]}).to_csv(csv_path, index=False)
    manifest = seal_predictions(
        csv_path, market="btts", model_version="v3", model_train_cut="2026-01-01"
    )
    archived_csv = tmp_path / "sealed" / "btts" / manifest["archive_prediction_file"]
    archived_manifest = tmp_path / "sealed" / "btts" / manifest["archive_manifest_file"]

    archived_csv.write_text(archived_csv.read_text() + "tampered\n")

    assert not verify_prediction_seal(archived_manifest)
