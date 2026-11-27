"""Experimento do protótipo 01: configuração, execução e gravação de figuras, tabela e manifesto."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, NamedTuple

import matplotlib.pyplot as plt
import numpy as np
import yaml

from primos_prob._validation import require_int_in_range
from primos_prob.manifest import build_manifest, write_manifest
from primos_prob.plotting import plot_conditional_dynamics, plot_pmf_comparison
from primos_prob.plotting_paths import plot_path_summary
from primos_prob.primes import primes_up_to
from primos_prob.simulation import simulate_prime_counts
from primos_prob.stats import chi_square_gof
from primos_prob.theory import conditional_prime_probability, hypergeom_mean, hypergeom_pmf
from primos_prob.trajectories import simulate_conditional_paths

_MAX_ROUNDS = 25
_FIGURE_DPI = 150


@dataclass(frozen=True)
class ExperimentConfig:
    """Parâmetros do experimento: primos em {lower..upper}, sorteios sem reposição."""

    lower: int
    upper: int
    n_draws: int
    n_simulations: int
    seed: int


class ExperimentResult(NamedTuple):
    """Arquivos gravados e resumo numérico de uma execução."""

    manifest_path: Path
    table_path: Path
    figure_paths: tuple[Path, ...]
    summary: dict[str, Any]


def _section(data: object, name: str) -> dict[str, Any]:
    if not isinstance(data, dict) or not isinstance(data.get(name), dict):
        raise ValueError(f"configuração: seção '{name}' ausente ou inválida")
    return data[name]


def _field(section: dict[str, Any], section_name: str, key: str) -> object:
    if key not in section:
        raise ValueError(f"configuração: campo '{section_name}.{key}' ausente")
    return section[key]


def load_config(path: Path | str) -> ExperimentConfig:
    """Lê e valida a configuração YAML do experimento.

    Pré-condições:
        YAML com as seções ``population`` (lower, upper) e ``experiment`` (n_draws,
        n_simulations, seed). 0 <= lower <= upper; 1 <= n_draws <= upper - lower + 1;
        n_simulations >= 1; seed >= 0. Todos inteiros (não bool).

    Pós-condições: ``ExperimentConfig`` imutável com os mesmos valores do arquivo.

    Invariantes: o arquivo não é alterado; campos extras são ignorados.

    Erros:
        FileNotFoundError: arquivo inexistente.
        ValueError: YAML inválido, seção ou campo ausente, valor fora da faixa.
        TypeError: valor que não é inteiro.
    """
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError(f"configuração: YAML inválido ({error})") from error
    population = _section(data, "population")
    experiment = _section(data, "experiment")
    lower = require_int_in_range(
        _field(population, "population", "lower"), "population.lower", min_value=0
    )
    upper = require_int_in_range(
        _field(population, "population", "upper"), "population.upper", min_value=lower
    )
    n_draws = require_int_in_range(
        _field(experiment, "experiment", "n_draws"),
        "experiment.n_draws",
        min_value=1,
        max_value=upper - lower + 1,
    )
    n_simulations = require_int_in_range(
        _field(experiment, "experiment", "n_simulations"), "experiment.n_simulations", min_value=1
    )
    seed = require_int_in_range(
        _field(experiment, "experiment", "seed"), "experiment.seed", min_value=0
    )
    return ExperimentConfig(lower, upper, n_draws, n_simulations, seed)


def _write_table(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _save(fig: Any, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=_FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def run_experiment(
    config: ExperimentConfig,
    config_path: Path | str,
    out_dir: Path | str,
    root: Path | str,
    n_paths: int = 20_000,
) -> ExperimentResult:
    """Roda o protótipo e grava figuras, tabela (CSV) e ``manifest.yaml`` em ``out_dir``.

    Usa a simulação de referência (``simulate_prime_counts``), então, com a configuração
    padrão, as contagens coincidem com as do protótipo original. Saídas:
    ``out_dir/figures/{pmf_comparison,conditional_dynamics,path_summary}.png``,
    ``out_dir/resultados_prototipo.csv`` e ``out_dir/manifest.yaml``.

    Pré-condições:
        ``config`` válida (ver ``load_config``); a população deve ter ao menos um primo e ao
        menos um não primo (a dinâmica condicional não é definida caso contrário); n_paths >= 2.

    Pós-condições:
        Arquivos gravados e listados (com hash) no manifesto. Mesma configuração e mesmo
        ambiente geram a mesma tabela, byte a byte.

    Invariantes:
        Só escreve dentro de ``out_dir``. Toda aleatoriedade vem de geradores criados com
        ``config.seed``.

    Erros:
        ValueError: população sem primos ou só com primos; ``n_paths`` inválido.
        TypeError: ``n_paths`` não inteiro.
    """
    n_paths = require_int_in_range(n_paths, "n_paths", min_value=2)
    out = Path(out_dir)
    plt.switch_backend("Agg")

    population = np.arange(config.lower, config.upper + 1)
    primes = primes_up_to(config.upper)
    primes = primes[primes >= config.lower]
    n_total, n_primes = len(population), len(primes)
    if n_primes == 0 or n_primes == n_total:
        raise ValueError("a população precisa conter primos e não primos")

    rng = np.random.default_rng(config.seed)
    counts = simulate_prime_counts(population, primes, config.n_draws, config.n_simulations, rng)
    observed = np.bincount(counts, minlength=config.n_draws + 1)
    k_values = np.arange(config.n_draws + 1)
    theoretical = np.array(
        [hypergeom_pmf(int(k), n_total, n_primes, config.n_draws) for k in k_values]
    )
    simulated = observed / config.n_simulations
    expected = hypergeom_mean(n_total, n_primes, config.n_draws)
    chi = chi_square_gof(observed, theoretical)

    rows = [
        {
            "k": int(k),
            "theoretical_probability": float(theoretical[k]),
            "simulated_probability": float(simulated[k]),
            "simulated_count": int(observed[k]),
            "absolute_difference": float(abs(theoretical[k] - simulated[k])),
        }
        for k in k_values
    ]
    table_path = out / "resultados_prototipo.csv"
    _write_table(table_path, rows)

    figures = [
        _save(
            plot_pmf_comparison(
                k_values, theoretical, simulated, expected, config.n_simulations, config.n_draws
            )[0],
            out / "figures" / "pmf_comparison.png",
        )
    ]

    n_rounds = min(_MAX_ROUNDS, n_total, n_primes + 1, n_total - n_primes + 1)
    rounds = np.arange(1, n_rounds + 1)
    p_only_primes = np.array(
        [conditional_prime_probability(n_total, n_primes, int(r) - 1, int(r) - 1) for r in rounds]
    )
    p_only_nonprimes = np.array(
        [conditional_prime_probability(n_total, n_primes, int(r) - 1, 0) for r in rounds]
    )
    figures.append(
        _save(
            plot_conditional_dynamics(rounds, p_only_primes, p_only_nonprimes, n_primes / n_total)[
                0
            ],
            out / "figures" / "conditional_dynamics.png",
        )
    )

    paths = simulate_conditional_paths(
        population, primes, n_rounds, n_paths, np.random.default_rng(config.seed)
    )
    figures.append(
        _save(plot_path_summary(paths, n_total, n_primes)[0], out / "figures" / "path_summary.png")
    )

    summary: dict[str, Any] = {
        "n_total": int(n_total),
        "n_primes": int(n_primes),
        "mean_theoretical": float(expected),
        "mean_simulated": float(counts.mean()),
        "chi_square": {
            "statistic": float(chi.statistic),
            "dof": int(chi.dof),
            "p_value": float(chi.p_value),
        },
        "trajectories": {
            "n_paths": int(n_paths),
            "n_rounds": int(n_rounds),
            "mean_last_round": float(paths[:, -1].mean()),
            "expected_k_over_n": float(n_primes / n_total),
        },
    }
    manifest_path = out / "manifest.yaml"
    manifest = build_manifest(
        config_path=config_path,
        config_values=asdict(config),
        results=summary,
        outputs=[table_path, *figures],
        root=root,
    )
    write_manifest(manifest, manifest_path)
    return ExperimentResult(manifest_path, table_path, tuple(figures), summary)
