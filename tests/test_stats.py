"""Contratos de stats: variâncias, erro padrão, escore z e qui-quadrado."""

import json
from pathlib import Path

import numpy as np
import pytest
from scipy import stats as sp

from primos_prob.stats import (
    binomial_pmf,
    binomial_variance,
    chi_square_gof,
    finite_population_correction,
    hypergeom_variance,
    standard_error_proportion,
    z_scores,
)
from primos_prob.theory import hypergeom_pmf

N, K, N_DRAWS = 101, 25, 10
REFERENCE = Path(__file__).resolve().parent / "reference" / "prototipo_01.json"


def test_variances_known_values() -> None:
    assert hypergeom_variance(N, K, N_DRAWS) == pytest.approx(1.6949, abs=1e-4)
    assert binomial_variance(N_DRAWS, K / N) == pytest.approx(1.8626, abs=1e-4)


def test_hypergeom_variance_is_binomial_times_fpc() -> None:
    expected = binomial_variance(N_DRAWS, K / N) * finite_population_correction(N, N_DRAWS)
    assert hypergeom_variance(N, K, N_DRAWS) == pytest.approx(expected, rel=1e-12)


def test_hypergeom_variance_matches_moments_of_the_pmf() -> None:
    pmf = [hypergeom_pmf(k, N, K, N_DRAWS) for k in range(N_DRAWS + 1)]
    mean = sum(k * p for k, p in enumerate(pmf))
    var = sum(k * k * p for k, p in enumerate(pmf)) - mean**2
    assert hypergeom_variance(N, K, N_DRAWS) == pytest.approx(var, rel=1e-10)


def test_hypergeom_variance_matches_scipy() -> None:
    assert hypergeom_variance(N, K, N_DRAWS) == pytest.approx(sp.hypergeom(N, K, N_DRAWS).var())


def test_fpc_limits() -> None:
    assert finite_population_correction(101, 1) == 1.0
    assert finite_population_correction(101, 101) == 0.0
    assert hypergeom_variance(101, 25, 101) == 0.0


def test_binomial_pmf_matches_scipy_and_sums_to_one() -> None:
    values = [binomial_pmf(k, 10, 25 / 101) for k in range(11)]
    assert sum(values) == pytest.approx(1.0, abs=1e-12)
    for k, v in enumerate(values):
        assert v == pytest.approx(sp.binom.pmf(k, 10, 25 / 101), rel=1e-10)
    assert binomial_pmf(0, 5, 0.0) == 1.0
    assert binomial_pmf(5, 5, 1.0) == 1.0


def test_standard_error() -> None:
    assert standard_error_proportion(0.5, 100) == pytest.approx(0.05)
    assert standard_error_proportion(0.0, 100) == 0.0


def test_z_scores_known_values() -> None:
    z = z_scores([60, 40], [0.5, 0.5])
    assert z.tolist() == pytest.approx([2.0, -2.0])


def test_z_scores_do_not_modify_inputs() -> None:
    counts, probs = np.array([60, 40]), np.array([0.5, 0.5])
    z_scores(counts, probs)
    assert counts.tolist() == [60, 40] and probs.tolist() == [0.5, 0.5]


def test_chi_square_perfect_fit() -> None:
    result = chi_square_gof([50, 50], [0.5, 0.5])
    assert result.statistic == 0.0 and result.dof == 1 and result.p_value == 1.0


def test_chi_square_matches_scipy() -> None:
    obs, probs = [18, 22, 30, 30], [0.25, 0.25, 0.25, 0.25]
    result = chi_square_gof(obs, probs)
    reference = sp.chisquare(obs, [25, 25, 25, 25])
    assert result.statistic == pytest.approx(reference.statistic, rel=1e-12)
    assert result.p_value == pytest.approx(reference.pvalue, rel=1e-10)
    assert result.dof == 3


def test_chi_square_pools_small_expected_counts() -> None:
    probs = [hypergeom_pmf(k, N, K, N_DRAWS) for k in range(N_DRAWS + 1)]
    counts = [4858, 18521, 29339, 26242, 14495, 5162, 1197, 170, 16, 0, 0]
    result = chi_square_gof(counts, probs)
    assert result.groups == tuple((i, i + 1) for i in range(8)) + ((8, 11),)
    assert result.dof == 8


def test_chi_square_on_reference_matches_scipy_on_pooled_bins() -> None:
    rows = json.loads(REFERENCE.read_text(encoding="utf-8"))["rows"]
    counts = [r["simulated_count"] for r in rows]
    probs = [r["theoretical_probability"] for r in rows]
    result = chi_square_gof(counts, probs)
    n = sum(counts)
    obs = [sum(counts[a:b]) for a, b in result.groups]
    exp = [n * sum(probs[a:b]) for a, b in result.groups]
    reference = sp.chisquare(obs, exp)
    assert result.statistic == pytest.approx(reference.statistic, rel=1e-10)
    assert result.p_value == pytest.approx(reference.pvalue, rel=1e-8)
    assert all(e >= 5.0 for e in exp)
    assert 0.0 <= result.p_value <= 1.0


@pytest.mark.parametrize(
    "call",
    [
        lambda: hypergeom_variance(1, 0, 0),
        lambda: hypergeom_variance(101, 102, 10),
        lambda: hypergeom_variance(101, 25, 102),
        lambda: binomial_variance(-1, 0.5),
        lambda: binomial_variance(10, 1.5),
        lambda: binomial_variance(10, float("nan")),
        lambda: finite_population_correction(1, 0),
        lambda: binomial_pmf(11, 10, 0.5),
        lambda: standard_error_proportion(0.5, 0),
        lambda: standard_error_proportion(-0.1, 10),
        lambda: z_scores([], []),
        lambda: z_scores([1, 2], [0.5]),
        lambda: z_scores([1, 2], [0.0, 1.0]),
        lambda: z_scores([-1, 2], [0.5, 0.5]),
        lambda: z_scores([0, 0], [0.5, 0.5]),
        lambda: z_scores([1.5, 2.5], [0.5, 0.5]),
        lambda: chi_square_gof([10, 10], [0.5, 0.4]),
        lambda: chi_square_gof([10, 10], [0.5, 0.5], min_expected=0),
        lambda: chi_square_gof([1, 1], [0.5, 0.5]),
        lambda: chi_square_gof([10], [1.0]),
    ],
)
def test_value_errors(call) -> None:
    with pytest.raises(ValueError):
        call()


@pytest.mark.parametrize(
    "call",
    [
        lambda: hypergeom_variance(True, 5, 2),
        lambda: hypergeom_variance(101.0, 25, 10),
        lambda: binomial_variance(10, "0.5"),
        lambda: binomial_variance(10, True),
        lambda: binomial_pmf(2.0, 10, 0.5),
        lambda: standard_error_proportion(0.5, True),
    ],
)
def test_type_errors(call) -> None:
    with pytest.raises(TypeError):
        call()


def test_binomial_pmf_avoids_overflow_in_central_coefficient() -> None:
    assert binomial_pmf(1000, 2000, 0.5) == pytest.approx(sp.binom.pmf(1000, 2000, 0.5))


def test_chi_square_rejects_observations_outside_supplied_support() -> None:
    with pytest.raises(ValueError, match="suporte"):
        chi_square_gof([20, 2, 20], [0.5, 0.0, 0.5])


def test_chi_square_rejects_int64_total_overflow() -> None:
    with pytest.raises(ValueError, match="int64"):
        chi_square_gof([2**62, 2**62], [0.5, 0.5])


@pytest.mark.parametrize("bad", [["0.5", "0.5"], [True, 0.5], np.array([0.5 + 1j, 0.5])])
def test_chi_square_rejects_nonreal_probabilities(bad: object) -> None:
    with pytest.raises(TypeError, match="probabilities"):
        chi_square_gof([20, 20], bad)
