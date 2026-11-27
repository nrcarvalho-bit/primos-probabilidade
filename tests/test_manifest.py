"""Contratos de manifest: hash, estado do Git, montagem e gravação do manifesto."""

import hashlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
import yaml

from primos_prob.manifest import build_manifest, file_sha256, git_state, write_manifest

NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)


def _files(tmp_path: Path) -> tuple[Path, Path]:
    config = tmp_path / "config.yaml"
    config.write_text("seed: 42\n", encoding="utf-8")
    output = tmp_path / "reports" / "saida.csv"
    output.parent.mkdir(exist_ok=True)
    output.write_text("k,p\n0,0.5\n", encoding="utf-8")
    return config, output


def _manifest(tmp_path: Path, **overrides: object) -> dict:
    config, output = _files(tmp_path)
    kwargs: dict = {
        "config_path": config,
        "config_values": {"seed": 42},
        "results": {"ok": True, "p": 0.5},
        "outputs": [output],
        "root": tmp_path,
        "now": NOW,
    }
    kwargs.update(overrides)
    return build_manifest(**kwargs)


def test_sha256_matches_hashlib(tmp_path: Path) -> None:
    path = tmp_path / "a.bin"
    path.write_bytes(b"abc")
    assert file_sha256(path) == hashlib.sha256(b"abc").hexdigest()
    assert file_sha256(str(path)) == file_sha256(path)


def test_sha256_handles_files_larger_than_one_block(tmp_path: Path) -> None:
    data = b"x" * (3 * (1 << 20) + 17)
    path = tmp_path / "big.bin"
    path.write_bytes(data)
    assert file_sha256(path) == hashlib.sha256(data).hexdigest()


def test_sha256_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        file_sha256(tmp_path / "nao_existe")


def test_git_state_outside_a_repository(tmp_path: Path) -> None:
    assert git_state(tmp_path) == {"commit": None, "dirty": None}


def test_manifest_structure_and_relative_paths(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    assert manifest["manifest_version"] == 1
    assert manifest["generated_at_utc"] == "2026-01-02T03:04:05+00:00"
    assert manifest["config"]["file"] == "config.yaml"
    assert manifest["config"]["values"] == {"seed": 42}
    assert manifest["results"] == {"ok": True, "p": 0.5}
    (entry,) = manifest["outputs"]
    assert entry["path"] == "reports/saida.csv"
    assert entry["bytes"] == (tmp_path / "reports" / "saida.csv").stat().st_size
    assert entry["sha256"] == file_sha256(tmp_path / "reports" / "saida.csv")
    assert set(manifest["environment"]["libraries"]) == {"numpy", "scipy", "matplotlib", "PyYAML"}


def test_manifest_is_deterministic_for_same_inputs(tmp_path: Path) -> None:
    assert _manifest(tmp_path) == _manifest(tmp_path)


def test_manifest_converts_timezone_to_utc(tmp_path: Path) -> None:
    local = datetime(2026, 1, 2, 0, 4, 5, tzinfo=timezone(timedelta(hours=-3)))
    assert _manifest(tmp_path, now=local)["generated_at_utc"] == "2026-01-02T03:04:05+00:00"


def test_manifest_requires_timezone_aware_now(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        _manifest(tmp_path, now=datetime(2026, 1, 2))


def test_manifest_missing_output_or_config(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        _manifest(tmp_path, outputs=[tmp_path / "nao_existe.csv"])
    with pytest.raises(FileNotFoundError):
        _manifest(tmp_path, config_path=tmp_path / "nao_existe.yaml")


def test_manifest_outside_root_keeps_absolute_path(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    config, output = _files(tmp_path)
    manifest = build_manifest(
        config_path=config, config_values={}, results={}, outputs=[output], root=root, now=NOW
    )
    assert manifest["outputs"][0]["path"] == str(output.resolve())


def test_write_manifest_round_trip(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    target = write_manifest(manifest, tmp_path / "novo" / "manifest.yaml")
    assert target.exists()
    assert yaml.safe_load(target.read_text(encoding="utf-8")) == manifest


def test_write_manifest_rejects_numpy_values_without_writing(tmp_path: Path) -> None:
    target = tmp_path / "manifest.yaml"
    with pytest.raises(yaml.YAMLError):
        write_manifest({"p": np.float64(0.5)}, target)
    assert not target.exists()
