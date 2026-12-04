"""Contratos de plotting_counting.plot_prime_counting."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from primos_prob.plotting_counting import plot_prime_counting
from primos_prob.prime_counting import (
    CountingSummary,
    counting_summary,
    log_spaced_points,
    prime_counting_array,
)


@pytest.fixture(scope="module")
def summary() -> CountingSummary:
    return counting_summary(prime_counting_array(10**5), log_spaced_points(10**5, 60))


def test_returns_figure_and_four_distinct_axes(summary: CountingSummary) -> None:
    fig, axes = plot_prime_counting(summary)
    assert len(axes) == 4 and len(set(axes)) == 4
    assert fig.get_facecolor()[:3] == (1.0, 1.0, 1.0)
    plt.close(fig)


def test_scales_and_titles(summary: CountingSummary) -> None:
    fig, (a, b, c, d) = plot_prime_counting(summary)
    assert (a.get_xscale(), a.get_yscale()) == ("log", "log")
    assert (b.get_xscale(), b.get_yscale()) == ("log", "linear")
    assert (c.get_xscale(), c.get_yscale()) == ("log", "log")
    assert (d.get_xscale(), d.get_yscale()) == ("log", "log")
    empirical, bound = (label.get_text() for label in d.get_legend().get_texts())
    assert "Li(x) = li(x) − li(2)" in empirical
    assert "Schoenfeld para li(x) usual" in bound and "Riemann" in bound
    plt.close(fig)


def test_panel_b_is_in_percent_and_starts_at_zero(summary: CountingSummary) -> None:
    fig, (_, b, _, _) = plot_prime_counting(summary)
    exact = b.get_lines()[0].get_ydata()
    assert np.allclose(exact, 100 * summary.density)
    assert b.get_ylim()[0] == 0
    plt.close(fig)


def test_panel_d_only_uses_x_from_2657(summary: CountingSummary) -> None:
    fig, (_, _, _, d) = plot_prime_counting(summary)
    assert d.get_lines()[0].get_xdata().min() >= 2657
    plt.close(fig)


def test_does_not_modify_summary(summary: CountingSummary) -> None:
    before = [np.array(f, copy=True) for f in summary]
    fig, _ = plot_prime_counting(summary)
    assert all(np.array_equal(a, b) for a, b in zip(before, summary, strict=True))
    plt.close(fig)


def test_rejects_too_few_points_or_no_large_x() -> None:
    pi = prime_counting_array(5000)
    with pytest.raises(ValueError):
        plot_prime_counting(counting_summary(pi, np.array([10])))
    with pytest.raises(ValueError):
        plot_prime_counting(counting_summary(pi, np.array([10, 100, 1000])))
