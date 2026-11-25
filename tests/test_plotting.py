"""Contratos de plotting: devolvem (fig, ax), validam entradas e não alteram dados."""

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure

from primos_prob.plotting import plot_conditional_dynamics, plot_pmf_comparison

K_VALUES = np.arange(11)
THEORY = np.full(11, 1 / 11)
SIMULATED = np.full(11, 1 / 11)
ROUNDS = np.arange(1, 26)
P_LOW = (25 - (ROUNDS - 1)) / (101 - (ROUNDS - 1))
P_HIGH = 25 / (101 - (ROUNDS - 1))


@pytest.fixture
def pmf_figure():
    fig, ax = plot_pmf_comparison(K_VALUES, THEORY, SIMULATED, 2.48, 100_000, 10)
    yield fig, ax
    plt.close(fig)


@pytest.fixture
def dynamics_figure():
    fig, ax = plot_conditional_dynamics(ROUNDS, P_LOW, P_HIGH, 25 / 101)
    yield fig, ax
    plt.close(fig)


def test_pmf_returns_fig_ax_with_labels(pmf_figure) -> None:
    fig, ax = pmf_figure
    assert isinstance(fig, Figure) and isinstance(ax, Axes)
    assert ax.get_title() and ax.get_xlabel() and ax.get_ylabel()
    assert ax.get_legend() is not None
    assert to_rgb(fig.get_facecolor()) == (1.0, 1.0, 1.0)


def test_pmf_draws_two_bars_per_k_in_percent(pmf_figure) -> None:
    _, ax = pmf_figure
    assert len(ax.patches) == 2 * len(K_VALUES)
    assert max(p.get_height() for p in ax.patches) == pytest.approx(100 / 11)


def test_dynamics_returns_fig_ax_with_labels(dynamics_figure) -> None:
    fig, ax = dynamics_figure
    assert isinstance(fig, Figure) and isinstance(ax, Axes)
    assert ax.get_title() and ax.get_xlabel() and ax.get_ylabel()
    assert ax.get_legend() is not None
    assert len(ax.lines) == 3
    assert to_rgb(fig.get_facecolor()) == (1.0, 1.0, 1.0)


def test_inputs_are_not_modified() -> None:
    teo, sim = THEORY.copy(), SIMULATED.copy()
    fig, _ = plot_pmf_comparison(K_VALUES, teo, sim, 2.48, 1000, 10)
    plt.close(fig)
    assert np.array_equal(teo, THEORY) and np.array_equal(sim, SIMULATED)


def test_pmf_value_errors() -> None:
    bad_cases = [
        ([], [], []),
        (K_VALUES, THEORY[:-1], SIMULATED),
        (K_VALUES, np.where(K_VALUES == 3, np.nan, THEORY), SIMULATED),
        (K_VALUES, THEORY * 100, SIMULATED),
        (K_VALUES, THEORY, -SIMULATED),
    ]
    for k, teo, sim in bad_cases:
        with pytest.raises(ValueError):
            plot_pmf_comparison(k, teo, sim, 2.48, 1000, 10)
    with pytest.raises(ValueError):
        plot_pmf_comparison(K_VALUES, THEORY, SIMULATED, float("nan"), 1000, 10)


def test_dynamics_value_errors() -> None:
    bad_cases = [
        ([], [], [], 0.25),
        (ROUNDS, P_LOW[:-1], P_HIGH, 0.25),
        (ROUNDS, P_LOW, np.where(ROUNDS == 2, np.inf, P_HIGH), 0.25),
        (ROUNDS, P_LOW * 100, P_HIGH, 0.25),
        (ROUNDS, P_LOW, P_HIGH, 24.75),
        (ROUNDS, P_LOW, P_HIGH, float("nan")),
    ]
    for rounds, low, high, rep in bad_cases:
        with pytest.raises(ValueError):
            plot_conditional_dynamics(rounds, low, high, rep)
