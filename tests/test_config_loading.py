"""Configuration discovery and relative-path portability tests."""

from __future__ import annotations

from pathlib import Path

import yaml

import liga_mx.config as config_module
from liga_mx.config import load_config

PROJECT_ROOT = Path(__file__).parent.parent


def test_default_config_ignores_unrelated_cwd_config(tmp_path, monkeypatch):
    (tmp_path / "config.yaml").write_text("{}", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config_module, "_config", None)
    monkeypatch.setattr(config_module, "_config_path", None, raising=False)

    cfg = load_config()

    assert cfg.paths.project_root == PROJECT_ROOT


def test_relative_project_root_resolves_from_selected_config(tmp_path, monkeypatch):
    source = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
    source["paths"]["project_root"] = "."
    selected = tmp_path / "custom" / "config.yaml"
    selected.parent.mkdir()
    selected.write_text(yaml.safe_dump(source), encoding="utf-8")
    other_cwd = tmp_path / "other"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)
    monkeypatch.setattr(config_module, "_config", None)
    monkeypatch.setattr(config_module, "_config_path", None, raising=False)

    cfg = load_config(selected)

    assert cfg.paths.project_root == selected.parent
