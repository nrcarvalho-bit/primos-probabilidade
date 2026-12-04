"""Experimento de contagem de primos: configuração, execução e gravação dos resultados."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from primos_prob._experiment_io import config_fields, read_yaml, save_figure, write_csv
from primos_prob._validation import require_int_in_range
from primos_prob.manifest import build_manifest, write_manifest
from primos_prob.plotting_counting import plot_prime_counting
from primos_prob.prime_counting import (
    MAX_N,
    SCHOENFELD_MIN_X,
    CountingSummary,
    counting_summary,
    log_spaced_points,
    prime_counting_array,
    schoenfeld_bound,
)

_TABLE_COLUMNS = (
    "x",
    "pi",
    "density",
    "inverse_log",
    "x_over_log",
    "li",
    "rel_err_x_over_log",
    "rel_err_li",
    "li_minus_pi",
)


@dataclass(frozen=True)
class CountingConfig:
    """Parâmetros: contar primos até ``n_max`` e avaliar em ``n_points`` pontos log-espaçados.

    Pré-condições: inteiros (não bool) com 2657 <= n_max <= MAX_N (o painel (d) da figura
    precisa de x >= 2657) e n_points >= 2. Violações levantam TypeError ou ValueError ao criar.
    """

    n_max: int
    n_points: int

    def __post_init__(self) -> None:
        n_max = require_int_in_range(
            self.n_max, "n_max", min_value=SCHOENFELD_MIN_X, max_value=MAX_N
        )
        n_points = require_int_in_range(self.n_points, "n_points", min_value=2)
        object.__setattr__(self, "n_max", n_max)
        object.__setattr__(self, "n_points", n_points)


class CountingResult(NamedTuple):
    """Arquivos gravados e resumo numérico de uma execução."""

    manifest_path: Path
    table_path: Path
    figure_path: Path
    summary: dict[str, Any]


def load_counting_config(path: Path | str) -> CountingConfig:
    """Lê e valida a configuração YAML da contagem de primos.

    Pré-condições:
        YAML com a seção ``counting`` (n_max, n_points). 2657 <= n_max <= MAX_N; n_points >= 2.
        Inteiros (não bool).

    Pós-condições: ``CountingConfig`` imutável com os valores do arquivo.

    Invariantes: o arquivo não é alterado; campos extras são ignorados.

    Erros:
        FileNotFoundError: arquivo inexistente.
        ValueError: YAML inválido, seção ou campo ausente, valor fora da faixa.
        TypeError: valor que não é inteiro.
    """
    values = config_fields(read_yaml(path), "counting", ("n_max", "n_points"))
    return CountingConfig(**values)


def _checkpoints(n_max: int, n_points: int) -> np.ndarray:
    decades = [10**k for k in range(1, 10) if 10**k <= n_max]
    return np.union1d(log_spaced_points(n_max, n_points), np.array(decades, dtype=np.int64))


def _write_table(summary: CountingSummary, path: Path) -> None:
    columns = [getattr(summary, name) for name in _TABLE_COLUMNS]
    rows = (
        [int(value) if index < 2 else f"{float(value):.10g}" for index, value in enumerate(row)]
        for row in zip(*columns, strict=True)
    )
    write_csv(path, _TABLE_COLUMNS, rows)


def run_counting_experiment(
    config: CountingConfig, config_path: Path | str, out_dir: Path | str, root: Path | str
) -> CountingResult:
    """Conta primos até ``n_max``, grava figura, tabela CSV e manifest.yaml e devolve o resumo.

    Pré-condições:
        ``config`` válida (ver :func:`load_counting_config`); ``config_path`` existe;
        ``out_dir`` pode ser criado ou já existe.

    Pós-condições:
        Grava ``figures/contagem_primos.png``, ``tabela_contagem_primos.csv`` e
        ``manifest_contagem.yaml`` em ``out_dir``. ``summary`` guarda só tipos simples
        (int, float, bool). A tabela é determinística (mesma configuração, mesmo arquivo).

    Invariantes: nada fora de ``out_dir`` é alterado; nenhuma figura fica aberta.

    Erros: FileNotFoundError se ``config_path`` não existir.
    """
    if not Path(config_path).is_file():
        raise FileNotFoundError(f"arquivo de configuração não encontrado: {config_path}")
    out = Path(out_dir)
    pi = prime_counting_array(config.n_max)
    xs = _checkpoints(config.n_max, config.n_points)
    table = counting_summary(pi, xs)

    table_path = out / "tabela_contagem_primos.csv"
    _write_table(table, table_path)
    figure_path = out / "figures" / "contagem_primos.png"
    fig, _ = plot_prime_counting(table)
    save_figure(fig, figure_path, facecolor="white")

    last = -1
    big = table.x >= SCHOENFELD_MIN_X
    summary: dict[str, Any] = {
        "n_max": int(table.x[last]),
        "pi_at_n_max": int(table.pi[last]),
        "density_at_n_max": float(table.density[last]),
        "inverse_log_at_n_max": float(table.inverse_log[last]),
        "rel_err_x_over_log_at_n_max": float(table.rel_err_x_over_log[last]),
        "rel_err_li_at_n_max": float(table.rel_err_li[last]),
        "li_always_above_pi_from_2657": bool(np.all(table.li_minus_pi[big] > 0)),
        "within_schoenfeld_bound_from_2657": bool(
            np.all(np.abs(table.li_minus_pi[big]) < schoenfeld_bound(table.x[big].astype(float)))
        ),
    }
    manifest_path = write_manifest(
        build_manifest(
            config_path=config_path,
            config_values=asdict(config),
            results=summary,
            outputs=[table_path, figure_path],
            root=root,
        ),
        out / "manifest_contagem.yaml",
    )
    return CountingResult(manifest_path, table_path, figure_path, summary)
