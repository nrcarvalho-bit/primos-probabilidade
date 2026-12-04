"""Contratos de plotting_structure.plot_prime_structure."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from primos_prob.plotting_structure import plot_prime_structure
from primos_prob.prime_structure import StructureData, prime_array, structure_data


@pytest.fixture(scope="module")
def data() -> StructureData:
    return structure_data(prime_array(10**6), n_max=10**6)


def test_returns_figure_and_four_distinct_axes(data: StructureData) -> None:
    fig, axes = plot_prime_structure(data)
    assert len(axes) == 4 and len(set(axes)) == 4
    assert fig.get_facecolor()[:3] == (1.0, 1.0, 1.0)
    plt.close(fig)


def test_panels_show_the_expected_content(data: StructureData) -> None:
    fig, (a, b, c, d) = plot_prime_structure(data)
    assert "g / ln p" in a.get_title() and len(a.patches) == 29
    assert (b.get_xscale(), b.get_yscale()) == ("log", "log")
    assert d.get_xscale() == "log" and d.get_lines()[0].get_ydata()[-1] == data.walk_d[-1]
    assert [t.get_text() for t in c.get_xticklabels()] == ["m = 3", "m = 4", "m = 8", "m = 10"]
    plt.close(fig)


def test_panel_c_is_in_percent(data: StructureData) -> None:
    fig, (_, _, c, _) = plot_prime_structure(data)
    plotted = np.concatenate(
        [
            ln.get_ydata()
            for ln in c.get_lines()
            if len(ln.get_xdata()) > 1 and ln.get_marker() == "o"
        ]
    )
    expected = 100 * np.concatenate(data.residue_deviation)
    assert np.allclose(np.sort(plotted), np.sort(expected))
    plt.close(fig)


def test_does_not_modify_data(data: StructureData) -> None:
    before = [np.array(f, copy=True) for f in (data.normalized, data.record_gap, data.walk_d)]
    fig, _ = plot_prime_structure(data)
    after = (data.normalized, data.record_gap, data.walk_d)
    assert all(np.array_equal(a, b) for a, b in zip(before, after, strict=True))
    plt.close(fig)


def test_rejects_empty_or_inconsistent_data(data: StructureData) -> None:
    with pytest.raises(ValueError):
        plot_prime_structure(data._replace(normalized=np.array([])))
    with pytest.raises(ValueError):
        plot_prime_structure(data._replace(moduli=(3, 4)))


def test_chebyshev_panel_marks_first_reversal(data: StructureData) -> None:
    fig, (_, _, _, axis) = plot_prime_structure(data)
    try:
        walk = axis.get_lines()[0]
        assert (26_861, -1) in zip(walk.get_xdata(), walk.get_ydata(), strict=True)
        assert any(
            line.get_marker() == "o"
            and list(zip(line.get_xdata(), line.get_ydata(), strict=True)) == [(26_861, -1)]
            for line in axis.get_lines()
        )
        assert any(
            label.get_text() == "primeira inversão: D(26.861) = -1" and label.xy == (26_861, -1)
            for label in axis.texts
        )
    finally:
        plt.close(fig)


def test_histogram_legend_discloses_cutoff_and_full_statistics(data: StructureData) -> None:
    normalized = np.r_[np.full(2998, 2.0), 9.0, 10.0]
    fig, (axis, _, _, _) = plot_prime_structure(data._replace(normalized=normalized))
    try:
        label = " ".join(axis.get_legend().get_texts()[0].get_text().splitlines())
        assert axis.get_xlim() == (0, 2)
        assert "corte em g/ln p ≤ 2" in label
        assert "2 observações (0,067%) fora do eixo" in label
        assert "média e desvio-padrão calculados sobre o conjunto completo" in label
    finally:
        plt.close(fig)
