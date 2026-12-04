"""Gráfico-resumo das trajetórias da probabilidade condicional."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from primos_prob.path_analysis import PathAnalysis, analyze_paths

_BLUE = "#1f77b4"
_RED = "#d62728"


def plot_path_summary(
    paths: np.ndarray, n_total: int, n_primes: int, n_examples: int = 4
) -> tuple[Figure, tuple[Axes, Axes]]:
    """Resume trajetórias de P(próximo ser primo | passado) em dois painéis.

    Esquerda: faixas de 5%-95% e 25%-75% das trajetórias, média, K/N, algumas trajetórias de
    exemplo e os limites possíveis (só primos / só não primos). Direita: distribuição de p na
    última rodada, simulada contra a lei exata (hipergeométrica).

    Pré-condições:
        paths: matriz 2D (n_paths >= 2, n_rounds >= 1) em [0, 1] (FRAÇÃO), com
            n_rounds <= n_total, gerada por ``simulate_conditional_paths``.
        n_total (int) >= 2; 0 <= n_primes <= n_total.
        n_examples (int): 0 <= n_examples <= n_paths.

    Pós-condições:
        Devolve ``(fig, (ax_faixas, ax_distribuicao))``; nada é exibido nem salvo. Valores
        em porcentagem nos eixos.

    Invariantes:
        ``paths`` não é alterado; fundo da figura branco.

    Erros:
        TypeError: inteiros inválidos. ValueError: ``paths`` inválido, ``n_rounds > n_total`` ou
            valores da última rodada incompatíveis com contagens inteiras de primos.
    """
    return render_path_summary(analyze_paths(paths, n_total, n_primes, n_examples))


def render_path_summary(analysis: PathAnalysis) -> tuple[Figure, tuple[Axes, Axes]]:
    """Desenha um resumo preparado por analyze_paths e retorna figura e eixos."""
    rounds = analysis.rounds
    n_rounds = rounds.size
    n_paths = analysis.n_paths
    q05, q25, q75, q95 = (100 * q for q in analysis.summary.quantiles)

    fig, (ax, ax_dist) = plt.subplots(
        1, 2, figsize=(12, 4.8), dpi=120, gridspec_kw={"width_ratios": [1.5, 1]}
    )
    fig.patch.set_facecolor("white")

    ax.plot(
        rounds,
        100 * analysis.upper,
        color="0.45",
        linestyle=":",
        linewidth=1.3,
        label="Limites possíveis (só não primos / só primos)",
    )
    ax.plot(rounds, 100 * analysis.lower, color="0.45", linestyle=":", linewidth=1.3)
    ax.fill_between(
        rounds, q05, q95, color=_BLUE, alpha=0.15, linewidth=0, label="Faixa 5%-95% das trajetórias"
    )
    ax.fill_between(
        rounds,
        q25,
        q75,
        color=_BLUE,
        alpha=0.30,
        linewidth=0,
        label="Faixa 25%-75% das trajetórias",
    )
    for path in analysis.examples:
        ax.plot(rounds, 100 * path, color=_BLUE, linewidth=0.9, alpha=0.8)
    ax.plot(
        rounds,
        100 * analysis.summary.mean,
        color="black",
        linewidth=2,
        label=f"Média de {n_paths:,} trajetórias".replace(",", " "),
    )
    ax.axhline(
        100 * analysis.initial_probability,
        color=_RED,
        linestyle="--",
        linewidth=1.3,
        label=f"K/N = {100 * analysis.initial_probability:.2f}%",
    )
    ax.set_title("Trajetórias: faixas de variação", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Número da retirada (r)", fontsize=10)
    ax.set_ylabel("P(próximo ser primo | passado) (%)", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(frameon=True, fontsize=8, loc="lower left")

    values = analysis.support
    step = 100 * analysis.support_step
    ax_dist.bar(
        100 * values - 0.2 * step,
        analysis.simulated,
        width=0.4 * step,
        color=_BLUE,
        alpha=0.85,
        label="Simulado",
    )
    ax_dist.bar(
        100 * values + 0.2 * step,
        analysis.theoretical,
        width=0.4 * step,
        color=_RED,
        alpha=0.85,
        label="Teórico (hipergeométrica)",
    )
    ax_dist.set_title(
        f"Distribuição de p na rodada {n_rounds}", fontsize=12, fontweight="bold", pad=10
    )
    ax_dist.set_xlabel(f"p na rodada {n_rounds} (%)", fontsize=10)
    ax_dist.set_ylabel("Probabilidade", fontsize=10)
    ax_dist.set_xlim(100 * values.min() - 2 * step, 100 * values.max() + 2 * step)
    ax_dist.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax_dist.legend(frameon=True, fontsize=8, loc="upper left")
    fig.tight_layout()
    return fig, (ax, ax_dist)
