"""Gráfico de pi(x): contagem, proporção P_N, erros relativos e cota de Schoenfeld."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from primos_prob._plotting_style import BLACK, BLUE, GRAY, ORANGE
from primos_prob.prime_counting import SCHOENFELD_MIN_X, CountingSummary, schoenfeld_bound


def plot_prime_counting(summary: CountingSummary) -> tuple[Figure, tuple[Axes, Axes, Axes, Axes]]:
    """Quatro painéis: (a) pi(x) e aproximações, (b) P_N, (c) erro relativo, (d) |pi - Li|.

    Pré-condições:
        summary: :class:`CountingSummary` com pelo menos 2 pontos, x >= 2 e todos os valores
        finitos. O painel (d) só é desenhado a partir de x = 2657 e exige ao menos um ponto
        nessa faixa.

    Pós-condições:
        Devolve ``(fig, (ax_a, ax_b, ax_c, ax_d))``; nada é exibido nem salvo. Eixos em escala
        logarítmica em x; a proporção do painel (b) é exibida em %.

    A curva de Schoenfeld refere-se a li(x) usual. A comparação com Li(x),
    integral deslocada, é uma OBSERVAÇÃO EMPÍRICA nos pontos do gráfico.

    Invariantes: ``summary`` não é alterado; fundo da figura branco.

    Erros: ValueError se houver menos de 2 pontos ou nenhum x >= 2657.
    """
    x = np.asarray(summary.x, dtype=float)
    if x.size < 2:
        raise ValueError("summary deve ter pelo menos 2 pontos")
    big = x >= SCHOENFELD_MIN_X
    if not np.any(big):
        raise ValueError(f"summary deve ter algum ponto com x >= {SCHOENFELD_MIN_X}")

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), facecolor="white")
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    ax_a.loglog(x, summary.pi, color=BLACK, lw=2.2, label="π(x) (exato)")
    ax_a.loglog(x, summary.x_over_log, color=ORANGE, ls="--", label="x / ln x")
    ax_a.loglog(x, summary.li, color=BLUE, ls="-.", label="Li(x)")
    ax_a.set(title="(a) Quantos primos há até x", xlabel="x", ylabel="número de primos")
    ax_a.legend()

    ax_b.semilogx(x, 100 * summary.density, color=BLACK, lw=2.2, label="P_N = π(N)/N")
    ax_b.semilogx(x, 100 * summary.inverse_log, color=ORANGE, ls="--", label="1 / ln N")
    ax_b.semilogx(x, 100 * summary.li / x, color=BLUE, ls="-.", label="Li(N) / N")
    ax_b.set(title="(b) Proporção de primos em {1, …, N}", xlabel="N", ylabel="proporção (%)")
    ax_b.set_ylim(bottom=0)
    ax_b.legend()

    ax_c.loglog(
        x, np.abs(summary.rel_err_x_over_log) * 100, color=ORANGE, ls="--", label="|x/ln x − π| / π"
    )
    ax_c.loglog(x, np.abs(summary.rel_err_li) * 100, color=BLUE, ls="-.", label="|Li − π| / π")
    ax_c.set(title="(c) Erro relativo das aproximações", xlabel="x", ylabel="erro relativo (%)")
    ax_c.legend()

    xb = x[big]
    ax_d.loglog(
        xb,
        np.abs(summary.li_minus_pi[big]),
        color=BLUE,
        lw=2,
        label="Erro empírico |Li(x) − π(x)|\nLi(x) = li(x) − li(2)",
    )
    ax_d.loglog(
        xb,
        schoenfeld_bound(xb),
        color=GRAY,
        ls=":",
        lw=2,
        label="Cota de Schoenfeld para li(x) usual\n(sob a hipótese de Riemann)",
    )
    ax_d.set(title="(d) Erro absoluto de Li(x)", xlabel="x", ylabel="erro absoluto")
    ax_d.legend()

    for ax in (ax_a, ax_b, ax_c, ax_d):
        ax.grid(True, which="major", alpha=0.3)
    fig.suptitle("Primos até x: contagem, proporção e aproximações", fontsize=14)
    fig.tight_layout()
    return fig, (ax_a, ax_b, ax_c, ax_d)
