"""Teste de regressão numérica para reprodução exata do protótipo 01."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from primos_prob.primes import primes_up_to
from primos_prob.simulation import simulate_prime_counts
from primos_prob.theory import hypergeom_pmf


def test_regression_prototype_01() -> None:
    """Verifica a reprodução exata do protótipo 01 contra o arquivo de referência."""
    root_dir = Path(__file__).resolve().parents[1]
    ref_file = root_dir / "tests" / "reference" / "prototipo_01.json"

    assert ref_file.exists(), f"Arquivo de referência não encontrado: {ref_file}"

    with ref_file.open("r", encoding="utf-8") as handle:
        reference_data = json.load(handle)

    params = reference_data["parameters"]
    lower = params["lower"]
    upper = params["upper"]
    pop_len = params["N"]
    n_draws = params["n_draws"]
    n_sims = params["n_simulations"]
    seed = params["seed"]

    # 1. População e Primos
    population = np.arange(lower, upper + 1)
    primes = primes_up_to(upper)
    expected_primes = reference_data["primes"]

    assert len(population) == pop_len
    assert primes.tolist() == expected_primes

    # 2. Simulação Monte Carlo com semente fixada
    rng = np.random.default_rng(seed=seed)
    counts = simulate_prime_counts(
        population=population,
        primes=primes,
        n_draws=n_draws,
        n_sims=n_sims,
        rng=rng,
    )

    # 3. Conferência de cada k contra a referência
    for row in reference_data["rows"]:
        k = row["k"]
        expected_sim_count = row["simulated_count"]
        expected_theo_prob = row["theoretical_probability"]

        actual_sim_count = int(np.sum(counts == k))
        assert actual_sim_count == expected_sim_count, (
            f"Divergência na contagem simulada para k={k}: "
            f"esperado {expected_sim_count}, obtido {actual_sim_count}."
        )

        actual_theo_prob = hypergeom_pmf(
            k=k, N=pop_len, K=len(primes), n=n_draws
        )
        assert actual_theo_prob == pytest.approx(expected_theo_prob, rel=1e-12), (
            f"Divergência na probabilidade teórica para k={k}: "
            f"esperado {expected_theo_prob}, obtido {actual_theo_prob}."
        )
