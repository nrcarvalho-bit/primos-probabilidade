"""Contratos de structure_experiment: configuração, execução e reprodutibilidade."""

from pathlib import Path

import pytest
import yaml

from primos_prob.manifest import file_sha256
from primos_prob.structure_experiment import (
    StructureConfig,
    load_structure_config,
    run_structure_experiment,
)

ROOT = Path(__file__).resolve().parents[1]


def _write_config(tmp_path: Path, n_max: object = 50_000, n_walk_points: object = 40) -> Path:
    path = tmp_path / "structure.yaml"
    path.write_text(yaml.safe_dump({"structure": {"n_max": n_max, "n_walk_points": n_walk_points}}))
    return path


def test_default_config_is_valid() -> None:
    config = load_structure_config(ROOT / "config" / "structure.yaml")
    assert config == StructureConfig(n_max=10_000_000, n_walk_points=400)


def test_config_extra_fields_are_ignored(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text("structure: {n_max: 20000, n_walk_points: 10, extra: 1}\nother: 2\n")
    assert load_structure_config(path) == StructureConfig(20_000, 10)


@pytest.mark.parametrize("n_max, n_walk", [(9_999, 10), (10**8 + 1, 10), (20_000, 1)])
def test_config_rejects_out_of_range(tmp_path: Path, n_max: int, n_walk: int) -> None:
    with pytest.raises(ValueError):
        load_structure_config(_write_config(tmp_path, n_max, n_walk))


@pytest.mark.parametrize("bad", [20_000.0, "20000", True, None])
def test_config_rejects_non_integers(tmp_path: Path, bad: object) -> None:
    with pytest.raises(TypeError):
        load_structure_config(_write_config(tmp_path, n_max=bad))


@pytest.mark.parametrize(
    "text", ["structure: {n_max: 20000}\n", "other: 1\n", "[1, 2]\n", "a: [\n"]
)
def test_config_rejects_missing_or_invalid_yaml(tmp_path: Path, text: str) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(text)
    with pytest.raises(ValueError):
        load_structure_config(path)


def test_config_missing_file() -> None:
    with pytest.raises(FileNotFoundError):
        load_structure_config("não_existe.yaml")


@pytest.mark.parametrize("n_max, n_walk", [(100, 10), (20_000, 1)])
def test_config_object_validates_on_creation(n_max: int, n_walk: int) -> None:
    with pytest.raises(ValueError):
        StructureConfig(n_max, n_walk)
    with pytest.raises(TypeError):
        StructureConfig(20_000.0, 10)  # type: ignore[arg-type]


def test_run_writes_outputs_and_manifest(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path)
    result = run_structure_experiment(load_structure_config(config_path), config_path,
                                      tmp_path / "out", tmp_path)
    assert result.table_path.is_file() and result.figure_path.is_file()
    manifest = yaml.safe_load(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["config"]["values"] == {"n_max": 50_000, "n_walk_points": 40}
    assert manifest["results"] == result.summary
    assert {o["path"] for o in manifest["outputs"]} == {
        "out/tabela_residuos.csv", "out/figures/estrutura_primos.png"}


def test_summary_has_known_values_and_simple_types(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path, n_max=100_000)
    s = run_structure_experiment(load_structure_config(config_path), config_path,
                                 tmp_path / "o", tmp_path).summary
    assert s["n_primes"] == 9592 and s["largest_prime"] == 99_991
    assert s["twin_prime_pairs"] == 1224 and s["first_chebyshev_reversal"] == 26_861
    assert s["max_gap"] == 72 and s["n_record_gaps"] == 14
    assert abs(s["twin_prime_relative_error"]) < 0.03
    assert all(type(v) in (int, float, bool, type(None)) for v in s.values())


def test_residue_table_has_expected_rows(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path)
    table = run_structure_experiment(load_structure_config(config_path), config_path,
                                     tmp_path / "o", tmp_path).table_path
    lines = table.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "modulus,residue_class,relative_deviation"
    assert [ln.split(",")[:2] for ln in lines[1:]][:4] == [["3", "1"], ["3", "2"], ["4", "1"],
                                                           ["4", "3"]]
    assert len(lines) == 1 + 2 + 2 + 4 + 4


def test_same_config_gives_identical_table(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path)
    config = load_structure_config(config_path)
    first = run_structure_experiment(config, config_path, tmp_path / "a", tmp_path)
    second = run_structure_experiment(config, config_path, tmp_path / "b", tmp_path)
    assert file_sha256(first.table_path) == file_sha256(second.table_path)


def test_missing_config_file_for_manifest(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        run_structure_experiment(StructureConfig(20_000, 10), tmp_path / "nao.yaml",
                                 tmp_path / "o", tmp_path)
