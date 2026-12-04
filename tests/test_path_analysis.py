"""Contratos de path_analysis: resumo das trajetórias e lei exata de p_r."""

import numpy as np
import pytest

from primos_prob.path_analysis import (
    conditional_probability_distribution,
    conditional_probability_variance,
    summarize_paths,
)
from primos_prob.primes import primes_up_to
from primos_prob.stats import chi_square_gof
from primos_prob.trajectories import simulate_conditional_paths

N, K = 101, 25


def _paths(n_paths: int = 5000, n_rounds: int = 25, seed: int = 1) -> np.ndarray:
    return simulate_conditional_paths(
        np.arange(0, 101), primes_up_to(100), n_rounds, n_paths, np.random.default_rng(seed)
    )


# ---------- lei exata ----------


@pytest.mark.parametrize("round_number", [1, 2, 10, 25, 60, 101])
def test_distribution_sums_to_one_and_has_mean_k_over_n(round_number: int) -> None:
    values, probs = conditional_probability_distribution(N, K, round_number)
    assert probs.sum() == pytest.approx(1.0, abs=1e-12)
    assert (values * probs).sum() == pytest.approx(K / N, abs=1e-12)  # TEOREMA


@pytest.mark.parametrize("round_number", [1, 2, 10, 25, 60, 101])
def test_distribution_variance_matches_closed_form(round_number: int) -> None:
    values, probs = conditional_probability_distribution(N, K, round_number)
    variance = (probs * (values - K / N) ** 2).sum()
    assert variance == pytest.approx(
        conditional_probability_variance(N, K, round_number), abs=1e-12
    )


def test_first_round_is_a_point_mass_at_the_density() -> None:
    values, probs = conditional_probability_distribution(N, K, 1)
    assert values.tolist() == [K / N] and probs.tolist() == [1.0]
    assert conditional_probability_variance(N, K, 1) == 0.0


def test_values_are_increasing_and_in_unit_interval() -> None:
    values, _ = conditional_probability_distribution(N, K, 25)
    assert np.all(np.diff(values) > 0) and values.min() >= 0 and values.max() <= 1


def test_last_round_is_certain_outcome_zero_or_one() -> None:
    values, probs = conditional_probability_distribution(N, K, 101)
    assert set(values.tolist()) <= {0.0, 1.0}
    assert probs.sum() == pytest.approx(1.0)


def test_support_respects_scarcity_of_nonprimes() -> None:
    # N=4, K=3: após 3 retiradas, pelo menos 2 primos já saíram (só há 1 não primo)
    values, probs = conditional_probability_distribution(4, 3, 4)
    assert probs.sum() == pytest.approx(1.0)
    assert values.tolist() == [0.0, 1.0]  # b=3 => p=0; b=2 => p=1


def test_simulated_values_follow_the_exact_law() -> None:
    values, probs = conditional_probability_distribution(N, K, 25)
    p_last = _paths(n_paths=100_000, seed=42)[:, -1]
    observed = np.array([np.isclose(p_last, v).sum() for v in values])
    assert observed.sum() == len(p_last)
    assert chi_square_gof(observed, probs).p_value > 0.001


@pytest.mark.parametrize(
    ("n_total", "n_primes", "round_number"),
    [(0, 0, 1), (101, 102, 1), (101, -1, 1), (101, 25, 0), (101, 25, 102)],
)
def test_distribution_value_errors(n_total: int, n_primes: int, round_number: int) -> None:
    with pytest.raises(ValueError):
        conditional_probability_distribution(n_total, n_primes, round_number)


@pytest.mark.parametrize("bad", [True, 10.0, "10", None])
def test_distribution_type_errors(bad: object) -> None:
    with pytest.raises(TypeError):
        conditional_probability_distribution(bad, K, 5)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        conditional_probability_distribution(N, K, bad)  # type: ignore[arg-type]


def test_variance_errors() -> None:
    with pytest.raises(ValueError):
        conditional_probability_variance(1, 0, 1)
    with pytest.raises(ValueError):
        conditional_probability_variance(N, K, 102)
    with pytest.raises(TypeError):
        conditional_probability_variance(N, K, True)  # type: ignore[arg-type]


# ---------- resumo empírico ----------


def test_summary_shapes_and_ordering() -> None:
    summary = summarize_paths(_paths())
    assert summary.mean.shape == summary.variance.shape == (25,)
    assert summary.quantiles.shape == (4, 25)
    assert np.all(np.diff(summary.quantiles, axis=0) >= 0)
    assert summary.levels == (0.05, 0.25, 0.75, 0.95)


def test_summary_first_round_has_zero_variance_and_collapsed_quantiles() -> None:
    summary = summarize_paths(_paths())
    assert summary.variance[0] == pytest.approx(0.0, abs=1e-24)
    assert np.allclose(summary.quantiles[:, 0], K / N)


def test_summary_mean_and_variance_match_theory() -> None:
    paths = _paths(n_paths=50_000, seed=3)
    summary = summarize_paths(paths)
    assert np.allclose(summary.mean, K / N, atol=0.003)
    exact = np.array([conditional_probability_variance(N, K, r) for r in range(1, 26)])
    assert np.allclose(summary.variance[1:], exact[1:], rtol=0.05)


def test_summary_does_not_modify_input() -> None:
    paths = _paths()
    before = paths.copy()
    summarize_paths(paths)
    assert np.array_equal(paths, before)


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros(5),
        np.zeros((0, 3)),
        np.zeros((3, 0)),
        np.full((3, 3), np.nan),
        np.full((3, 3), 1.5),
        np.full((3, 3), -0.1),
        np.full((3, 3), 25.0),
    ],
)
def test_summary_rejects_invalid_paths(bad: np.ndarray) -> None:
    with pytest.raises(ValueError):
        summarize_paths(bad)


def test_summary_needs_two_paths() -> None:
    with pytest.raises(ValueError):
        summarize_paths(np.full((1, 3), 0.2))


@pytest.mark.parametrize("levels", [(), (0.5, 0.5), (0.9, 0.1), (0.0, 0.5), (0.5, 1.0)])
def test_summary_rejects_invalid_levels(levels: tuple[float, ...]) -> None:
    with pytest.raises(ValueError):
        summarize_paths(_paths(n_paths=10), levels)
