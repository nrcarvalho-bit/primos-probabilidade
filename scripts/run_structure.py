"""Roda a análise de lacunas e resíduos dos primos / Runs the gaps and residues analysis.

Lê config/structure.yaml e grava em reports/: figures/estrutura_primos.png,
tabela_residuos.csv e manifest_estrutura.yaml.

Uso / Usage (a partir da raiz do repositório):
    python scripts/run_structure.py
    python scripts/run_structure.py --config config/structure.yaml --out reports
"""

from __future__ import annotations

import argparse
from pathlib import Path

from primos_prob.structure_experiment import load_structure_config, run_structure_experiment

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "structure.yaml")
    parser.add_argument("--out", type=Path, default=ROOT / "reports")
    args = parser.parse_args(argv)

    config = load_structure_config(args.config)
    result = run_structure_experiment(config, args.config, args.out, ROOT)

    s = result.summary
    print(f"Configuração: {config}")
    print(f"Primos: {s['n_primes']:,}; lacuna média {s['mean_gap']:.3f}; máxima {s['max_gap']}")
    print(f"Gêmeos: {s['twin_prime_pairs']:,} (Hardy-Littlewood: {s['twin_prime_estimate']:,.0f})")
    print(f"Primeira inversão de Chebyshev: p = {s['first_chebyshev_reversal']}")
    for path in (result.table_path, result.figure_path, result.manifest_path):
        print(f"Gravado: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
