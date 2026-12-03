"""Linha de comando mínima: roda os experimentos a partir da raiz do repositório.

Uso / Usage (na raiz do repositório, onde fica ``config/``):
    python -m primos_prob                  # protótipo (igual a ``prototype``)
    python -m primos_prob counting         # contagem de primos até n_max
    python -m primos_prob structure        # lacunas, resíduos, viés de Chebyshev
    python -m primos_prob all --out reports

Cada subcomando lê ``config/<nome>.yaml`` (ou ``--config``) e grava em ``--out`` (padrão
``reports``). Os caminhos relativos valem a partir do diretório atual.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

from primos_prob.counting_experiment import load_counting_config, run_counting_experiment
from primos_prob.experiment import load_config, run_experiment
from primos_prob.structure_experiment import load_structure_config, run_structure_experiment

COMMANDS = ("prototype", "counting", "structure")
DEFAULT_CONFIG = {
    "prototype": "default.yaml",
    "counting": "counting.yaml",
    "structure": "structure.yaml",
}


def _run_prototype(config_path: Path, out: Path, root: Path) -> None:
    config = load_config(config_path)
    result = run_experiment(config, config_path, out, root)
    chi = result.summary["chi_square"]
    print(f"Protótipo: {config}")
    print(f"Qui-quadrado: {chi['statistic']:.3f} (gl = {chi['dof']}), p = {chi['p_value']:.4f}")
    for path in (result.table_path, *result.figure_paths, result.manifest_path):
        print(f"Gravado: {path}")


def _run_counting(config_path: Path, out: Path, root: Path) -> None:
    config = load_counting_config(config_path)
    result = run_counting_experiment(config, config_path, out, root)
    s = result.summary
    print(f"Contagem: {config}")
    print(f"π({s['n_max']:,}) = {s['pi_at_n_max']:,};  P_N = {100 * s['density_at_n_max']:.4f} %")
    for path in (result.table_path, result.figure_path, result.manifest_path):
        print(f"Gravado: {path}")


def _run_structure(config_path: Path, out: Path, root: Path) -> None:
    config = load_structure_config(config_path)
    result = run_structure_experiment(config, config_path, out, root)
    s = result.summary
    print(f"Estrutura: {config}")
    print(f"Primos: {s['n_primes']:,}; gêmeos: {s['twin_prime_pairs']:,}")
    for path in (result.table_path, result.figure_path, result.manifest_path):
        print(f"Gravado: {path}")


_RUNNERS: dict[str, Callable[[Path, Path, Path], None]] = {
    "prototype": _run_prototype,
    "counting": _run_counting,
    "structure": _run_structure,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m primos_prob", description="Probabilidade de números primos."
    )
    parser.add_argument(
        "command",
        nargs="?",
        default="prototype",
        choices=(*COMMANDS, "all"),
        help="experimento a rodar (padrão: prototype)",
    )
    parser.add_argument("--config", type=Path, default=None, help="YAML (não vale para 'all')")
    parser.add_argument("--out", type=Path, default=Path("reports"), help="pasta de saída")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "all" and args.config is not None:
        parser.error("--config não vale para 'all'; use um subcomando")
    root = Path.cwd()
    names = COMMANDS if args.command == "all" else (args.command,)
    for name in names:
        config_path = args.config or root / "config" / DEFAULT_CONFIG[name]
        if not config_path.is_file():
            parser.error(f"arquivo de configuração não encontrado: {config_path}")
        _RUNNERS[name](config_path, args.out, root)
    return 0
