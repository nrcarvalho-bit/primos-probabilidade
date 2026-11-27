"""Gráfico-resumo das trajetórias da probabilidade condicional."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from primos_prob._validation import require_int_in_range
from primos_prob.path_analysis import (
    conditional_probability_distribution,
    require_paths,
    summarize_paths,
)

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
    arr = require_paths(paths)
    n_total = require_int_in_range(n_total, "n_total", min_value=2)
    n_primes = require_int_in_range(n_primes, "n_primes", min_value=0, max_value=n_total)
    n_paths, n_rounds = arr.shape
    if n_paths < 2:
        raise ValueError("são necessárias ao menos 2 trajetórias")
    if n_rounds > n_total:
        raise ValueError("n_rounds não pode exceder n_total")
    n_examples = require_int_in_range(n_examples, "n_examples", min_value=0, max_value=n_paths)

    rounds = np.arange(1, n_rounds + 1)
    remaining = n_total - (rounds - 1)
    only_primes = (n_primes - (rounds - 1)).clip(min=0) / remaining
    only_nonprimes = n_primes / remaining
    summary = summarize_paths(arr)
    q05, q25, q75, q95 = (100 * q for q in summary.quantiles)

    # Contagem b de primos já sorteados antes da última rodada, recuperada de p.
    last_remaining = n_total - (n_rounds - 1)
    b_float = n_primes - arr[:, -1] * last_remaining
    b_obs = np.rint(b_float).astype(int)
    if not np.allclose(b_float, b_obs, atol=1e-6) or b_obs.min() < 0:
        raise ValueError("a última rodada não é compatível com contagens inteiras de primos")

    fig, (ax, ax_dist) = plt.subplots(
        1, 2, figsize=(12, 4.8), dpi=120, gridspec_kw={"width_ratios": [1.5, 1]}
    )
    fig.patch.set_facecolor("white")

    ax.plot(rounds, 100 * only_nonprimes, color="0.45", linestyle=":", linewidth=1.3,
            label="Limites possíveis (só não primos / só primos)")
    ax.plot(rounds, 100 * only_primes, color="0.45", linestyle=":", linewidth=1.3)
    ax.fill_between(rounds, q05, q95, color=_BLUE, alpha=0.15, linewidth=0,
                    label="Faixa 5%-95% das trajetórias")
    ax.fill_between(rounds, q25, q75, color=_BLUE, alpha=0.30, linewidth=0,
                    label="Faixa 25%-75% das trajetórias")
    for i in range(n_examples):
        ax.plot(rounds, 100 * arr[i], color=_BLUE, linewidth=0.9, alpha=0.8)
    ax.plot(rounds, 100 * summary.mean, color="black", linewidth=2,
            label=f"Média de {n_paths:,} trajetórias".replace(",", " "))
    ax.axhline(100 * n_primes / n_total, color=_RED, linestyle="--", linewidth=1.3,
               label=f"K/N = {100 * n_primes / n_total:.2f}%")
    ax.set_title("Trajetórias: faixas de variação", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Número da retirada (r)", fontsize=10)
    ax.set_ylabel("P(próximo ser primo | passado) (%)", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(frameon=True, fontsize=8, loc="lower left")

    values, probs = conditional_probability_distribution(n_total, n_primes, n_rounds)
    b_support = np.rint(n_primes - values * last_remaining).astype(int)
    observed = np.bincount(b_obs, minlength=int(b_support.max()) + 1)
    if observed[: int(b_support.min())].any() or len(observed) > int(b_support.max()) + 1:
        raise ValueError("a última rodada contém valores fora do suporte teórico")
    freq = observed[b_support] / n_paths
    step = 100 / last_remaining  # distância (em %) entre valores vizinhos de p
    ax_dist.bar(100 * values - 0.2 * step, freq, width=0.4 * step, color=_BLUE, alpha=0.85,
                label="Simulado")
    ax_dist.bar(100 * values + 0.2 * step, probs, width=0.4 * step, color=_RED, alpha=0.85,
                label="Teórico (hipergeométrica)")
    ax_dist.set_title(f"Distribuição de p na rodada {n_rounds}", fontsize=12,
                      fontweight="bold", pad=10)
    ax_dist.set_xlabel(f"p na rodada {n_rounds} (%)", fontsize=10)
    ax_dist.set_ylabel("Probabilidade", fontsize=10)
    ax_dist.set_xlim(100 * values.min() - 2 * step, 100 * values.max() + 2 * step)
    ax_dist.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax_dist.legend(frameon=True, fontsize=8, loc="upper left")
    fig.tight_layout()
    return fig, (ax, ax_dist)
