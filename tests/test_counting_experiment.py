"""Contratos de counting_experiment: configuração, execução e reprodutibilidade."""

from pathlib import Path

import pytest
import yaml

from primos_prob.counting_experiment import (
    CountingConfig,
    load_counting_config,
    run_counting_experiment,
)
from primos_prob.manifest import file_sha256

ROOT = Path(__file__).resolve().parents[1]


def _write_config(tmp_path: Path, n_max: object = 50_000, n_points: object = 40) -> Path:
    path = tmp_path / "counting.yaml"
    path.write_text(yaml.safe_dump({"counting": {"n_max": n_max, "n_points": n_points}}))
    return path


def test_default_config_is_valid() -> None:
    config = load_counting_config(ROOT / "config" / "counting.yaml")
    assert config == CountingConfig(n_max=10_000_000, n_points=400)


def test_config_extra_fields_are_ignored(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text("counting: {n_max: 5000, n_points: 10, extra: 1}\nother: 2\n")
    assert load_counting_config(path) == CountingConfig(5000, 10)


@pytest.mark.parametrize("n_max, n_points", [(2656, 10), (10**8 + 1, 10), (5000, 1)])
def test_config_rejects_out_of_range(tmp_path: Path, n_max: int, n_points: int) -> None:
    with pytest.raises(ValueError):
        load_counting_config(_write_config(tmp_path, n_max, n_points))


@pytest.mark.parametrize("bad", [1000.0, "1000", True, None])
def test_config_rejects_non_integers(tmp_path: Path, bad: object) -> None:
    with pytest.raises(TypeError):
        load_counting_config(_write_config(tmp_path, n_max=bad))


@pytest.mark.parametrize("text", ["counting: {n_max: 5000}\n", "other: 1\n", "[1, 2]\n", "a: [\n"])
def test_config_rejects_missing_or_invalid_yaml(tmp_path: Path, text: str) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(text)
    with pytest.raises(ValueError):
        load_counting_config(path)


def test_config_missing_file() -> None:
    with pytest.raises(FileNotFoundError):
        load_counting_config("não_existe.yaml")


def test_run_writes_outputs_and_manifest(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path)
    result = run_counting_experiment(load_counting_config(config_path), config_path,
                                     tmp_path / "out", tmp_path)
    assert result.table_path.is_file() and result.figure_path.is_file()
    assert result.manifest_path.is_file()
    manifest = yaml.safe_load(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["config"]["values"] == {"n_max": 50_000, "n_points": 40}
    assert manifest["results"] == result.summary
    paths = {o["path"] for o in manifest["outputs"]}
    assert paths == {"out/tabela_contagem_primos.csv", "out/figures/contagem_primos.png"}


def test_summary_has_exact_values_and_simple_types(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path, n_max=100_000)
    s = run_counting_experiment(load_counting_config(config_path), config_path,
                                tmp_path / "o", tmp_path).summary
    assert s["n_max"] == 100_000 and s["pi_at_n_max"] == 9592
    assert s["density_at_n_max"] == pytest.approx(0.09592)
    assert s["li_always_above_pi_from_2657"] is True
    assert s["within_schoenfeld_bound_from_2657"] is True
    assert all(type(v) in (int, float, bool) for v in s.values())


def test_table_contains_powers_of_ten_and_known_counts(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path, n_max=100_000)
    table = run_counting_experiment(load_counting_config(config_path), config_path,
                                    tmp_path / "o", tmp_path).table_path
    rows = {line.split(",")[0]: line.split(",")[1] for line in table.read_text().splitlines()[1:]}
    assert [rows[k] for k in ("10", "100", "1000", "10000", "100000")] == [
        "4", "25", "168", "1229", "9592"]


def test_same_config_gives_identical_table(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path)
    config = load_counting_config(config_path)
    first = run_counting_experiment(config, config_path, tmp_path / "a", tmp_path)
    second = run_counting_experiment(config, config_path, tmp_path / "b", tmp_path)
    assert file_sha256(first.table_path) == file_sha256(second.table_path)


def test_missing_config_file_for_manifest(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        run_counting_experiment(CountingConfig(5000, 10), tmp_path / "nao.yaml",
                                tmp_path / "o", tmp_path)


@pytest.mark.parametrize("n_max, n_points", [(100, 10), (5000, 1)])
def test_config_object_validates_on_creation(n_max: int, n_points: int) -> None:
    with pytest.raises(ValueError):
        CountingConfig(n_max, n_points)
    with pytest.raises(TypeError):
        CountingConfig(5000.0, 10)  # type: ignore[arg-type]
