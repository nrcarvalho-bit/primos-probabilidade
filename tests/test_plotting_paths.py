"""Contratos de plotting_paths.plot_path_summary."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from primos_prob.plotting_paths import plot_path_summary
from primos_prob.primes import primes_up_to
from primos_prob.trajectories import simulate_conditional_paths

N, K = 101, 25


def _paths(n_paths: int = 2000, n_rounds: int = 25, seed: int = 1) -> np.ndarray:
    return simulate_conditional_paths(
        np.arange(0, 101), primes_up_to(100), n_rounds, n_paths, np.random.default_rng(seed)
    )


def test_returns_figure_and_two_axes() -> None:
    fig, (ax_paths, ax_dist) = plot_path_summary(_paths(), N, K)
    assert fig.get_facecolor()[:3] == (1.0, 1.0, 1.0)
    assert ax_paths is not ax_dist
    assert "faixas" in ax_paths.get_title().lower()
    assert "25" in ax_dist.get_title()
    plt.close(fig)


def test_axes_are_in_percent() -> None:
    fig, (ax_paths, ax_dist) = plot_path_summary(_paths(), N, K)
    ymax = max(np.max(line.get_ydata()) for line in ax_paths.get_lines())
    assert 20 < ymax <= 100  # porcentagem (fração daria <= 1)
    assert 0 < ax_dist.get_xlim()[1] <= 100
    plt.close(fig)


def test_mean_line_sits_on_prime_density() -> None:
    fig, (ax_paths, _) = plot_path_summary(_paths(n_paths=20_000), N, K)
    mean_line = next(ln for ln in ax_paths.get_lines() if ln.get_color() == "black")
    assert np.allclose(mean_line.get_ydata(), 100 * K / N, atol=0.3)
    plt.close(fig)


def test_bars_sum_to_one() -> None:
    fig, (_, ax_dist) = plot_path_summary(_paths(), N, K)
    heights = [p.get_height() for p in ax_dist.patches]
    half = len(heights) // 2
    assert sum(heights[:half]) == pytest.approx(1.0)  # simulado
    assert sum(heights[half:]) == pytest.approx(1.0)  # teórico
    plt.close(fig)


def test_does_not_modify_input_and_accepts_zero_examples() -> None:
    paths = _paths()
    before = paths.copy()
    fig, _ = plot_path_summary(paths, N, K, n_examples=0)
    assert np.array_equal(paths, before)
    plt.close(fig)


def test_single_round_works() -> None:
    fig, _ = plot_path_summary(_paths(n_rounds=1), N, K)
    plt.close(fig)


@pytest.mark.parametrize(
    "bad",
    [np.zeros(5), np.full((5, 5), 25.0), np.full((5, 5), np.nan), np.zeros((1, 5))],
)
def test_invalid_paths_value_error(bad: np.ndarray) -> None:
    with pytest.raises(ValueError):
        plot_path_summary(bad, N, K)


def test_rounds_exceeding_population_value_error() -> None:
    with pytest.raises(ValueError):
        plot_path_summary(np.full((5, 30), 0.25), 10, 3)


def test_non_integer_counts_value_error() -> None:
    bad = np.full((5, 25), 0.2501)  # não corresponde a nenhuma contagem inteira de primos
    with pytest.raises(ValueError):
        plot_path_summary(bad, N, K)


@pytest.mark.parametrize(
    ("n_total", "n_primes", "n_examples"),
    [(1, 0, 1), (101, 102, 1), (101, 25, -1), (101, 25, 9999)],
)
def test_argument_value_errors(n_total: int, n_primes: int, n_examples: int) -> None:
    with pytest.raises(ValueError):
        plot_path_summary(_paths(n_paths=50), n_total, n_primes, n_examples)


@pytest.mark.parametrize("bad", [True, 1.5, "4", None])
def test_argument_type_errors(bad: object) -> None:
    with pytest.raises(TypeError):
        plot_path_summary(_paths(n_paths=50), N, K, bad)  # type: ignore[arg-type]


def test_rejecting_out_of_support_path_does_not_open_figure() -> None:
    existing = set(plt.get_fignums())
    paths = np.array([[0.5, 3 / 11], [0.5, 3 / 11]])
    with pytest.raises(ValueError, match="suporte"):
        plot_path_summary(paths, 12, 6, n_examples=0)
    assert set(plt.get_fignums()) == existing


def test_late_round_limits_are_probabilities() -> None:
    paths = simulate_conditional_paths(
        np.arange(6), np.array([2, 3, 5]), 6, 10, np.random.default_rng(17)
    )
    fig, (ax, _) = plot_path_summary(paths, 6, 3, n_examples=0)
    try:
        assert all(np.max(line.get_ydata()) <= 100 for line in ax.get_lines())
    finally:
        plt.close(fig)
