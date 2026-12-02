"""Experimento da estrutura dos primos: configuração, execução e gravação dos resultados."""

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
from primos_prob.plotting_structure import plot_prime_structure
from primos_prob.prime_counting import MAX_N
from primos_prob.prime_structure import (
    cramer_ratio,
    first_chebyshev_reversal,
    prime_array,
    prime_gaps,
    structure_data,
    twin_prime_count,
    twin_prime_estimate,
)

_FIGURE_DPI = 150
_MIN_N_MAX = 10_000


@dataclass(frozen=True)
class StructureConfig:
    """Parâmetros: primos até ``n_max`` e ``n_walk_points`` pontos no passeio de Chebyshev.

    Pré-condições: inteiros (não bool) com 10 000 <= n_max <= MAX_N e n_walk_points >= 2.
    Violações levantam TypeError ou ValueError ao criar.
    """

    n_max: int
    n_walk_points: int

    def __post_init__(self) -> None:
        require_int_in_range(self.n_max, "n_max", min_value=_MIN_N_MAX, max_value=MAX_N)
        require_int_in_range(self.n_walk_points, "n_walk_points", min_value=2)


class StructureResult(NamedTuple):
    """Arquivos gravados e resumo numérico de uma execução."""

    manifest_path: Path
    table_path: Path
    figure_path: Path
    summary: dict[str, Any]


def load_structure_config(path: Path | str) -> StructureConfig:
    """Lê e valida a configuração YAML (seção ``structure``: n_max, n_walk_points).

    Pré-condições: YAML com a seção ``structure``; 10 000 <= n_max <= MAX_N; n_walk_points >= 2;
        inteiros (não bool). Campos extras são ignorados.
    Pós-condições: ``StructureConfig`` imutável. Invariantes: o arquivo não é alterado.
    Erros: FileNotFoundError (arquivo); ValueError (YAML, seção, campo ou faixa);
        TypeError (valor não inteiro).
    """
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError(f"configuração: YAML inválido ({error})") from error
    if not isinstance(data, dict) or not isinstance(data.get("structure"), dict):
        raise ValueError("configuração: seção 'structure' ausente ou inválida")
    section = data["structure"]
    for key in ("n_max", "n_walk_points"):
        if key not in section:
            raise ValueError(f"configuração: campo 'structure.{key}' ausente")
    return StructureConfig(n_max=section["n_max"], n_walk_points=section["n_walk_points"])


def _write_residue_table(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("modulus", "residue_class", "relative_deviation"))
        for modulus, classes, deviation in zip(
            data.moduli, data.residue_classes, data.residue_deviation, strict=True
        ):
            for a, dev in zip(classes, deviation, strict=True):
                writer.writerow((modulus, int(a), f"{float(dev):.10g}"))


def run_structure_experiment(
    config: StructureConfig, config_path: Path | str, out_dir: Path | str, root: Path | str
) -> StructureResult:
    """Calcula lacunas, resíduos e viés de Chebyshev; grava figura, tabela e manifesto.

    Pré-condições: ``config`` válida; ``config_path`` existe; ``out_dir`` pode ser criado.
    Pós-condições: grava ``figures/estrutura_primos.png``, ``tabela_residuos.csv`` e
        ``manifest_estrutura.yaml`` em ``out_dir``; ``summary`` só tem int, float, bool e None.
        A tabela é determinística (mesma configuração, mesmo arquivo).
    Invariantes: nada fora de ``out_dir`` é alterado; nenhuma figura fica aberta.
    Erros: FileNotFoundError se ``config_path`` não existir.
    """
    if not Path(config_path).is_file():
        raise FileNotFoundError(f"arquivo de configuração não encontrado: {config_path}")
    out = Path(out_dir)
    primes = prime_array(config.n_max)
    data = structure_data(primes, n_walk_points=config.n_walk_points, n_max=config.n_max)

    table_path = out / "tabela_residuos.csv"
    _write_residue_table(data, table_path)
    figure_path = out / "figures" / "estrutura_primos.png"
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig, _ = plot_prime_structure(data)
    try:
        fig.savefig(figure_path, dpi=_FIGURE_DPI, facecolor="white")
    finally:
        plt.close(fig)

    gaps = prime_gaps(primes)
    big = data.record_start >= 1000
    twins = twin_prime_count(primes)
    estimate = twin_prime_estimate(float(config.n_max))
    summary: dict[str, Any] = {
        "largest_prime": int(primes[-1]),
        "n_primes": int(primes.size),
        "mean_gap": float(gaps.mean()),
        "max_gap": int(gaps.max()),
        "n_record_gaps": int(data.record_gap.size),
        "last_record_gap": int(data.record_gap[-1]),
        "last_record_start": int(data.record_start[-1]),
        "max_cramer_ratio_from_1000": float(
            cramer_ratio(data.record_gap[big], data.record_start[big]).max()
        ),
        "mean_normalized_gap": float(data.normalized.mean()),
        "std_normalized_gap": float(data.normalized.std()),
        "twin_prime_pairs": twins,
        "twin_prime_estimate": float(estimate),
        "twin_prime_relative_error": float((estimate - twins) / twins),
        "max_abs_residue_deviation": float(
            max(np.max(np.abs(dev)) for dev in data.residue_deviation)
        ),
        "first_chebyshev_reversal": first_chebyshev_reversal(primes),
        "chebyshev_difference_at_n_max": int(data.walk_d[-1]),
    }
    manifest_path = write_manifest(
        build_manifest(
            config_path=config_path,
            config_values=asdict(config),
            results=summary,
            outputs=[table_path, figure_path],
            root=root,
        ),
        out / "manifest_estrutura.yaml",
    )
    return StructureResult(manifest_path, table_path, figure_path, summary)
