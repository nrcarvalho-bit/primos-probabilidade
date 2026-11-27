"""Roda o protótipo 01 e grava figuras, tabela e manifest.yaml / Runs prototype 01.

Lê config/default.yaml, executa o experimento (simulação de referência, a mesma do notebook) e
grava em reports/: figures/*.png, resultados_prototipo.csv e manifest.yaml.

Uso / Usage (a partir da raiz do repositório):
    python scripts/run_prototype.py
    python scripts/run_prototype.py --config config/default.yaml --out reports
"""

from __future__ import annotations

import argparse
from pathlib import Path

from primos_prob.experiment import load_config, run_experiment

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "default.yaml")
    parser.add_argument("--out", type=Path, default=ROOT / "reports")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    result = run_experiment(config, args.config, args.out, ROOT)

    chi = result.summary["chi_square"]
    print(f"Configuração: {config}")
    print(f"Qui-quadrado: {chi['statistic']:.3f} (gl = {chi['dof']}), p = {chi['p_value']:.4f}")
    for path in (result.table_path, *result.figure_paths, result.manifest_path):
        print(f"Gravado: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
