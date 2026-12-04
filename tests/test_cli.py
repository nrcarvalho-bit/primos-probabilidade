"""Testes da linha de comando mínima (``python -m primos_prob``)."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from primos_prob.cli import build_parser, main

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Copia ``config/`` para uma pasta temporária e roda a partir dela."""
    shutil.copytree(ROOT / "config", tmp_path / "config")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_default_command_is_prototype() -> None:
    assert build_parser().parse_args([]).command == "prototype"


def test_unknown_command_is_rejected() -> None:
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["inexistente"])
    assert exc.value.code == 2


def test_all_rejects_config(workdir: Path) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["all", "--config", "config/default.yaml"])
    assert exc.value.code == 2


def test_missing_config_is_reported(workdir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["counting", "--config", "nao_existe.yaml"])
    assert exc.value.code == 2
    assert "não encontrado" in capsys.readouterr().err


def test_structure_writes_outputs(workdir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (workdir / "config" / "structure.yaml").write_text(
        (ROOT / "config" / "structure.yaml").read_text().replace("10000000", "100000")
    )
    assert main(["structure", "--out", "saida"]) == 0
    assert (workdir / "saida" / "tabela_residuos.csv").is_file()
    assert (workdir / "saida" / "manifest_estrutura.yaml").is_file()
    assert "Primos:" in capsys.readouterr().out


@pytest.mark.slow
def test_module_entry_point_runs_prototype(workdir: Path) -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "primos_prob", "--out", "saida"],
        cwd=workdir,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert (workdir / "saida" / "resultados_prototipo.csv").is_file()


@pytest.mark.slow
def test_all_default_csvs_match_versioned_outputs(workdir: Path) -> None:
    assert main(["all", "--out", "saida"]) == 0
    for name in ("resultados_prototipo.csv", "tabela_contagem_primos.csv", "tabela_residuos.csv"):
        assert (workdir / "saida" / name).read_bytes() == (ROOT / "reports" / name).read_bytes()
