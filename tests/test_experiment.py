"""Contratos de experiment: configuração, execução do protótipo e reprodutibilidade."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pytest
import yaml
from matplotlib.figure import Figure

from primos_prob.experiment import ExperimentConfig, load_config, run_experiment
from primos_prob.manifest import file_sha256

REFERENCE = Path(__file__).parent / "reference" / "prototipo_01.json"
DEFAULT = ExperimentConfig(lower=0, upper=100, n_draws=10, n_simulations=100_000, seed=42)
SMALL = ExperimentConfig(lower=0, upper=100, n_draws=10, n_simulations=2_000, seed=7)


def _write_config(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


VALID = (
    "population:\n  lower: 0\n  upper: 100\n"
    "experiment:\n  n_draws: 10\n  n_simulations: 100\n  seed: 1\n"
)


def _run(tmp_path: Path, config: ExperimentConfig = SMALL, out_name: str = "out"):
    config_path = _write_config(tmp_path, VALID)
    return run_experiment(config, config_path, tmp_path / out_name, tmp_path, n_paths=300)


# ---------- configuração ----------


def test_load_config_valid(tmp_path: Path) -> None:
    assert load_config(_write_config(tmp_path, VALID)) == ExperimentConfig(0, 100, 10, 100, 1)


def test_load_config_ignores_extra_fields(tmp_path: Path) -> None:
    assert load_config(_write_config(tmp_path, VALID + "extra: 1\n")).seed == 1


def test_load_config_of_the_repository_default() -> None:
    path = Path(__file__).resolve().parents[1] / "config" / "default.yaml"
    assert load_config(path) == DEFAULT


def test_load_config_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nao_existe.yaml")


@pytest.mark.parametrize(
    "text",
    [
        "",
        "- uma\n- lista\n",
        "population: {lower: 0, upper: 100}\n",
        "population: {lower: 0}\nexperiment: {n_draws: 1, n_simulations: 1, seed: 1}\n",
        "population: {lower: 0, upper: 100}\nexperiment: {n_draws: 1, n_simulations: 1}\n",
        "population: [1\n",
        VALID.replace("lower: 0", "lower: -1"),
        VALID.replace("upper: 100", "upper: -1"),
        VALID.replace("n_draws: 10", "n_draws: 0"),
        VALID.replace("n_draws: 10", "n_draws: 102"),
        VALID.replace("n_simulations: 100", "n_simulations: 0"),
        VALID.replace("seed: 1", "seed: -5"),
    ],
)
def test_load_config_value_errors(tmp_path: Path, text: str) -> None:
    with pytest.raises(ValueError):
        load_config(_write_config(tmp_path, text))


@pytest.mark.parametrize(
    "text",
    [
        VALID.replace("seed: 1", "seed: 1.5"),
        VALID.replace("seed: 1", "seed: true"),
        VALID.replace("n_draws: 10", "n_draws: '10'"),
        VALID.replace("upper: 100", "upper: 100.0"),
    ],
)
def test_load_config_type_errors(tmp_path: Path, text: str) -> None:
    with pytest.raises(TypeError):
        load_config(_write_config(tmp_path, text))


# ---------- execução ----------


def test_run_writes_all_outputs(tmp_path: Path) -> None:
    result = _run(tmp_path)
    assert result.table_path.name == "resultados_prototipo.csv"
    assert {p.name for p in result.figure_paths} == {
        "pmf_comparison.png",
        "conditional_dynamics.png",
        "path_summary.png",
    }
    for path in (result.manifest_path, result.table_path, *result.figure_paths):
        assert path.exists() and path.stat().st_size > 0
    assert all(p.read_bytes().startswith(b"\x89PNG") for p in result.figure_paths)


def test_manifest_lists_outputs_with_correct_hashes(tmp_path: Path) -> None:
    result = _run(tmp_path)
    manifest = yaml.safe_load(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["config"]["values"] == {
        "lower": 0,
        "upper": 100,
        "n_draws": 10,
        "n_simulations": 2000,
        "seed": 7,
    }
    listed = {entry["path"]: entry for entry in manifest["outputs"]}
    assert set(listed) == {
        "out/resultados_prototipo.csv",
        "out/figures/pmf_comparison.png",
        "out/figures/conditional_dynamics.png",
        "out/figures/path_summary.png",
    }
    for relative, entry in listed.items():
        assert entry["sha256"] == file_sha256(tmp_path / relative)


def test_summary_is_consistent_with_theory(tmp_path: Path) -> None:
    summary = _run(tmp_path).summary
    assert summary["n_total"] == 101 and summary["n_primes"] == 25
    assert summary["mean_theoretical"] == pytest.approx(10 * 25 / 101)
    assert summary["mean_simulated"] == pytest.approx(summary["mean_theoretical"], abs=0.15)
    assert 0.0 <= summary["chi_square"]["p_value"] <= 1.0
    assert summary["trajectories"]["n_rounds"] == 25
    assert summary["trajectories"]["expected_k_over_n"] == pytest.approx(25 / 101)


def test_same_config_gives_identical_table(tmp_path: Path) -> None:
    first = _run(tmp_path, out_name="a").table_path.read_bytes()
    second = _run(tmp_path, out_name="b").table_path.read_bytes()
    assert first == second


def test_different_seed_changes_table(tmp_path: Path) -> None:
    other = ExperimentConfig(0, 100, 10, 2_000, 8)
    assert (
        _run(tmp_path, SMALL, "a").table_path.read_bytes()
        != _run(tmp_path, other, "b").table_path.read_bytes()
    )


def test_default_config_reproduces_the_prototype_counts(tmp_path: Path) -> None:
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    expected = [row["simulated_count"] for row in reference["rows"]]
    config_path = _write_config(tmp_path, VALID)
    result = run_experiment(DEFAULT, config_path, tmp_path / "out", tmp_path, n_paths=50)
    lines = result.table_path.read_text(encoding="utf-8").splitlines()[1:]
    assert [int(line.split(",")[3]) for line in lines] == expected
    assert result.summary["chi_square"]["dof"] == 8
    assert result.summary["chi_square"]["p_value"] == pytest.approx(0.7902, abs=1e-4)


def test_other_population_runs(tmp_path: Path) -> None:
    config = ExperimentConfig(lower=10, upper=60, n_draws=5, n_simulations=1_000, seed=1)
    result = _run(tmp_path, config)
    assert result.summary["n_total"] == 51 and result.summary["n_primes"] == 13


@pytest.mark.parametrize("bad", [1, 0, True, 2.0])
def test_run_rejects_invalid_n_paths(tmp_path: Path, bad: object) -> None:
    config_path = _write_config(tmp_path, VALID)
    with pytest.raises((TypeError, ValueError)):
        run_experiment(SMALL, config_path, tmp_path / "out", tmp_path, n_paths=bad)  # type: ignore[arg-type]


@pytest.mark.parametrize(("lower", "upper"), [(24, 28), (2, 3)])
def test_run_rejects_population_without_both_kinds(tmp_path: Path, lower: int, upper: int) -> None:
    config = ExperimentConfig(lower, upper, 2, 100, 1)
    config_path = _write_config(tmp_path, VALID)
    with pytest.raises(ValueError):
        run_experiment(config, config_path, tmp_path / "out", tmp_path, n_paths=10)


@pytest.mark.parametrize(
    ("changes", "error", "field"),
    [
        ({"lower": -1}, ValueError, "population.lower"),
        ({"upper": -1}, ValueError, "population.upper"),
        ({"n_draws": 102}, ValueError, "experiment.n_draws"),
        ({"n_simulations": 0}, ValueError, "experiment.n_simulations"),
        ({"seed": True}, TypeError, "experiment.seed"),
    ],
)
def test_config_constructor_enforces_contract(
    changes: dict[str, int], error: type[Exception], field: str
) -> None:
    values = dict(lower=0, upper=100, n_draws=10, n_simulations=100, seed=1)
    with pytest.raises(error, match=field):
        ExperimentConfig(**(values | changes))


def test_missing_config_leaves_output_uncreated(tmp_path: Path) -> None:
    out = tmp_path / "out"
    with pytest.raises(FileNotFoundError):
        run_experiment(SMALL, tmp_path / "missing.yaml", out, tmp_path)
    assert not out.exists()


def test_experiment_closes_figure_when_saving_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_save(*args: object, **kwargs: object) -> None:
        raise OSError("falha de gravação")

    existing = set(plt.get_fignums())
    monkeypatch.setattr(Figure, "savefig", fail_save)
    with pytest.raises(OSError, match="falha de gravação"):
        _run(tmp_path)
    assert set(plt.get_fignums()) == existing


def test_experiment_accepts_two_trajectories(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path, VALID)
    result = run_experiment(SMALL, config_path, tmp_path / "out", tmp_path, n_paths=2)
    assert result.summary["trajectories"]["n_paths"] == 2
