"""Roda a contagem de primos e grava figura, tabela e manifesto / Runs the prime counting.

Lê config/counting.yaml, calcula pi(x), P_N = pi(N)/N, x/ln x e Li(x) e grava em reports/:
figures/contagem_primos.png, tabela_contagem_primos.csv e manifest_contagem.yaml.

Uso / Usage (a partir da raiz do repositório):
    python scripts/run_counting.py
    python scripts/run_counting.py --config config/counting.yaml --out reports
"""

from __future__ import annotations

import argparse
from pathlib import Path

from primos_prob.counting_experiment import load_counting_config, run_counting_experiment

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "counting.yaml")
    parser.add_argument("--out", type=Path, default=ROOT / "reports")
    args = parser.parse_args(argv)

    config = load_counting_config(args.config)
    result = run_counting_experiment(config, args.config, args.out, ROOT)

    s = result.summary
    print(f"Configuração: {config}")
    print(
        f"π({s['n_max']:,}) = {s['pi_at_n_max']:,};  P_N = {100 * s['density_at_n_max']:.4f} %;"
        f"  1/ln N = {100 * s['inverse_log_at_n_max']:.4f} %"
    )
    print(
        f"Erro relativo em N: x/ln x = {100 * s['rel_err_x_over_log_at_n_max']:.3f} %;"
        f"  Li = {100 * s['rel_err_li_at_n_max']:.4f} %"
    )
    for path in (result.table_path, result.figure_path, result.manifest_path):
        print(f"Gravado: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
