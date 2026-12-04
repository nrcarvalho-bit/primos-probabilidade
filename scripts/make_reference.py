"""Gera a referência numérica do protótipo 01 / Generates the numerical reference.

Ferramenta temporária de caracterização: reproduz EXATAMENTE a lógica do notebook
01_primes_probability.ipynb (mesma semente, mesmo laço) e grava
tests/reference/prototipo_01.json e prototipo_01.csv.

Só deve ser executada de propósito. Se as contagens simuladas não coincidirem com as
que o notebook original mostrou, o script para sem gravar nada.

Uso / Usage (a partir da raiz do repositório):
    python scripts/make_reference.py
"""

from __future__ import annotations

import csv
import json
import math
import platform
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "tests" / "reference"

# Parâmetros do protótipo (iguais aos do notebook)
LOWER, UPPER = 0, 100
N_DRAWS = 10
N_SIMS = 100_000
SEED = 42

# Contagens que o notebook original mostrou (frequência simulada x 100_000), k = 0..10
EXPECTED_COUNTS = [4858, 18521, 29339, 26242, 14495, 5162, 1197, 170, 16, 0, 0]


def is_prime(num: int) -> bool:
    """Teste de primalidade por divisão de tentativa (igual ao notebook)."""
    if num < 2:
        return False
    for divisor in range(2, math.isqrt(num) + 1):
        if num % divisor == 0:
            return False
    return True


def main() -> int:
    population = np.arange(LOWER, UPPER + 1)
    n_total = len(population)
    primes = np.array([x for x in population if is_prime(int(x))])
    n_primes = len(primes)

    # Simulação de Monte Carlo sem reposição (mesmo laço do notebook)
    rng = np.random.default_rng(seed=SEED)
    prime_counts = np.empty(N_SIMS, dtype=int)
    for i in range(N_SIMS):
        sample = rng.choice(population, size=N_DRAWS, replace=False)
        prime_counts[i] = np.sum(np.isin(sample, primes))

    rows = []
    for k in range(N_DRAWS + 1):
        p_theory = (
            math.comb(n_primes, k) * math.comb(n_total - n_primes, N_DRAWS - k)
        ) / math.comb(n_total, N_DRAWS)
        p_sim = float(np.mean(prime_counts == k))
        rows.append(
            {
                "k": k,
                "theoretical_probability": p_theory,
                "simulated_probability": p_sim,
                "simulated_count": int(np.sum(prime_counts == k)),
                "absolute_difference": abs(p_theory - p_sim),
            }
        )

    observed = [row["simulated_count"] for row in rows]
    print("k   contagem simulada")
    for row in rows:
        print(f"{row['k']:>2}  {row['simulated_count']:>6}")

    if observed != EXPECTED_COUNTS:
        print("\nERRO: as contagens NÃO coincidem com as do notebook original.")
        print(f"esperado: {EXPECTED_COUNTS}")
        print(f"obtido:   {observed}")
        print("Nada foi gravado. Investigue antes de continuar.")
        return 1

    print("\nOK: as contagens coincidem com as do notebook original.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    metadata = {
        "description": "Referência numérica do protótipo 01 (primos em 0..100, sem reposição).",
        "parameters": {
            "lower": LOWER,
            "upper": UPPER,
            "N": n_total,
            "K": n_primes,
            "n_draws": N_DRAWS,
            "n_simulations": N_SIMS,
            "seed": SEED,
        },
        "primes": [int(p) for p in primes],
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "rows": rows,
    }
    json_path = OUT_DIR / "prototipo_01.json"
    json_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    csv_path = OUT_DIR / "prototipo_01.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Gravado: {json_path.relative_to(ROOT)}")
    print(f"Gravado: {csv_path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
