"""Experimento do protótipo 01: configuração, execução e gravação de figuras, tabela e manifesto."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from primos_prob._experiment_io import config_fields, read_yaml, save_figure, write_csv
from primos_prob._validation import require_int_in_range
from primos_prob.manifest import build_manifest, write_manifest
from primos_prob.path_analysis import analyze_paths
from primos_prob.plotting import plot_conditional_dynamics, plot_pmf_comparison
from primos_prob.plotting_paths import render_path_summary
from primos_prob.primes import primes_up_to
from primos_prob.simulation import simulate_prime_counts
from primos_prob.stats import chi_square_gof
from primos_prob.theory import conditional_prime_probability, hypergeom_mean, hypergeom_pmf
from primos_prob.trajectories import simulate_conditional_paths

_MAX_ROUNDS = 25


@dataclass(frozen=True)
class ExperimentConfig:
    """Configuração imutável de um sorteio sem reposição.

    Pré-condições: inteiros, 0 <= lower <= upper, 1 <= n_draws <= upper - lower + 1,
        n_simulations >= 1 e seed >= 0.
    Pós-condições: os campos mantêm seus valores como inteiros Python.
    Invariantes: a instância é imutável após a construção.
    Erros: TypeError para tipos inválidos; ValueError para faixas inválidas.
    """

    lower: int
    upper: int
    n_draws: int
    n_simulations: int
    seed: int

    def __post_init__(self) -> None:
        lower = require_int_in_range(self.lower, "population.lower", min_value=0)
        upper = require_int_in_range(self.upper, "population.upper", min_value=lower)
        n_draws = require_int_in_range(
            self.n_draws, "experiment.n_draws", min_value=1, max_value=upper - lower + 1
        )
        n_simulations = require_int_in_range(
            self.n_simulations, "experiment.n_simulations", min_value=1
        )
        seed = require_int_in_range(self.seed, "experiment.seed", min_value=0)
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)
        object.__setattr__(self, "n_draws", n_draws)
        object.__setattr__(self, "n_simulations", n_simulations)
        object.__setattr__(self, "seed", seed)


class ExperimentResult(NamedTuple):
    """Arquivos gravados e resumo numérico de uma execução."""

    manifest_path: Path
    table_path: Path
    figure_paths: tuple[Path, ...]
    summary: dict[str, Any]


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
    data = read_yaml(path)
    population = config_fields(data, "population", ("lower", "upper"))
    experiment = config_fields(data, "experiment", ("n_draws", "n_simulations", "seed"))
    return ExperimentConfig(**population, **experiment)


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
        TypeError: ``n_paths`` não inteiro. FileNotFoundError: configuração ausente.
    """
    n_paths = require_int_in_range(n_paths, "n_paths", min_value=2)
    if not Path(config_path).is_file():
        raise FileNotFoundError(f"arquivo de configuração não encontrado: {config_path}")
    out = Path(out_dir)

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

    rows = (
        (
            int(k),
            float(theoretical[k]),
            float(simulated[k]),
            int(observed[k]),
            float(abs(theoretical[k] - simulated[k])),
        )
        for k in k_values
    )
    table_path = out / "resultados_prototipo.csv"
    write_csv(
        table_path,
        (
            "k",
            "theoretical_probability",
            "simulated_probability",
            "simulated_count",
            "absolute_difference",
        ),
        rows,
        lineterminator="\r\n",
    )

    figures = [
        save_figure(
            plot_pmf_comparison(
                k_values, theoretical, simulated, expected, config.n_simulations, config.n_draws
            )[0],
            out / "figures" / "pmf_comparison.png",
            bbox_inches="tight",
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
        save_figure(
            plot_conditional_dynamics(rounds, p_only_primes, p_only_nonprimes, n_primes / n_total)[
                0
            ],
            out / "figures" / "conditional_dynamics.png",
            bbox_inches="tight",
        )
    )

    paths = simulate_conditional_paths(
        population, primes, n_rounds, n_paths, np.random.default_rng(config.seed)
    )
    path_analysis = analyze_paths(paths, n_total, n_primes, n_examples=min(n_paths, 4))
    figures.append(
        save_figure(
            render_path_summary(path_analysis)[0],
            out / "figures" / "path_summary.png",
            bbox_inches="tight",
        )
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
