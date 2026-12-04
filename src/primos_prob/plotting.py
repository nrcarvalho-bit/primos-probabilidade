"""Gráficos: funções de visualização que recebem dados prontos e retornam (fig, ax)."""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from primos_prob._validation import require_int_in_range, require_real, require_real_array


def _validate_1d_array(data: Sequence[float | int] | np.ndarray, name: str) -> np.ndarray:
    """Valida se uma sequência/array é 1D, não vazia e contém apenas valores finitos."""
    arr = require_real_array(data, name)
    if arr.ndim != 1:
        raise ValueError(f"O parâmetro '{name}' deve ser um array 1D.")
    if arr.size == 0:
        raise ValueError(f"O parâmetro '{name}' não pode ser vazio.")
    return arr


def _require_probabilities(arr: np.ndarray, name: str) -> None:
    """Exige valores em [0, 1] (fração); a conversão para % é sempre feita no gráfico."""
    if np.any(arr < 0.0) or np.any(arr > 1.0):
        raise ValueError(f"{name} deve conter probabilidades em [0, 1] (fração, não %).")


def plot_pmf_comparison(
    k_values: Sequence[int] | np.ndarray,
    theoretical: Sequence[float] | np.ndarray,
    simulated: Sequence[float] | np.ndarray,
    expected_value: float,
    n_sims: int,
    n_draws: int,
) -> tuple[Figure, Axes]:
    """Plota a comparação de probabilidades (Teórica vs Simulada) da contagem de primos.

    Pré-condições:
        k_values, theoretical, simulated: Sequências não vazias, finitas e de mesmo
            comprimento.
        theoretical, simulated: Probabilidades em FRAÇÃO, valores em [0, 1]
            (o gráfico converte para % internamente; valores em % levantam ValueError).
        expected_value (float): Média esperada E[X]; deve ser finita.
        n_sims (int): Número de simulações realizadas.
        n_draws (int): Número de sorteios por simulação.

    Pós-condições:
        Retorna uma tupla (fig, ax) do Matplotlib com o gráfico gerado.
        Não chama plt.show() nem savefig.

    Erros:
        ValueError: Se k_values, theoretical ou simulated forem vazios, não finitos,
            ou tiverem tamanhos incompatíveis.
    """
    k_arr = _validate_1d_array(k_values, "k_values")
    teo_arr = _validate_1d_array(theoretical, "theoretical")
    sim_arr = _validate_1d_array(simulated, "simulated")

    if not (len(k_arr) == len(teo_arr) == len(sim_arr)):
        raise ValueError(
            f"Tamanhos incompatíveis: len(k_values)={len(k_arr)}, "
            f"len(theoretical)={len(teo_arr)}, len(simulated)={len(sim_arr)}."
        )

    expected_value = require_real(expected_value, "expected_value")
    n_sims = require_int_in_range(n_sims, "n_sims", min_value=1)
    n_draws = require_int_in_range(n_draws, "n_draws", min_value=1)
    _require_probabilities(teo_arr, "theoretical")
    _require_probabilities(sim_arr, "simulated")
    prob_teo = teo_arr * 100.0
    prob_sim = sim_arr * 100.0

    fig, ax = plt.subplots(figsize=(7.5, 5.5), dpi=120)
    fig.patch.set_facecolor("white")

    largura = 0.38
    ax.bar(
        k_arr - largura / 2,
        prob_teo,
        width=largura,
        label="Teórica (Hipergeométrica)",
        color="#1f77b4",
        edgecolor="black",
        linewidth=0.6,
    )
    ax.bar(
        k_arr + largura / 2,
        prob_sim,
        width=largura,
        label=f"Simulada ({n_sims:,} iterações)",
        color="#ff7f0e",
        alpha=0.88,
        edgecolor="black",
        linewidth=0.6,
    )

    ax.axvline(
        expected_value,
        color="#d62728",
        linestyle="--",
        linewidth=1.4,
        label=f"Média Esperada E[X] = {expected_value:.2f}",
    )

    ax.set_title(
        f"Distribuição de Primos em {n_draws} Sorteios sem Reposição",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Quantidade de Números Primos Sorteados (k)", fontsize=10)
    ax.set_ylabel("Probabilidade (%)", fontsize=10)
    ax.set_xticks(k_arr)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(frameon=True, fontsize=9)

    return fig, ax


def plot_conditional_dynamics(
    rounds: Sequence[int] | np.ndarray,
    p_only_primes: Sequence[float] | np.ndarray,
    p_only_nonprimes: Sequence[float] | np.ndarray,
    p_with_replacement: float,
) -> tuple[Figure, Axes]:
    """Plota a dinâmica condicional da probabilidade ao longo das retiradas sem reposição.

    Pré-condições:
        rounds, p_only_primes, p_only_nonprimes: Sequências não vazias, finitas
            e de mesmo comprimento.
        p_only_primes, p_only_nonprimes: Probabilidades em FRAÇÃO, valores em [0, 1]
            (o gráfico converte para % internamente).
        p_with_replacement (float): Probabilidade constante com reposição, em fração
            [0, 1] e finita.

    Pós-condições:
        Retorna uma tupla (fig, ax) do Matplotlib com o gráfico gerado.
        Não chama plt.show() nem savefig.

    Erros:
        ValueError: Se rounds, p_only_primes ou p_only_nonprimes forem vazios, não finitos,
            ou tiverem tamanhos incompatíveis.
    """
    r_arr = _validate_1d_array(rounds, "rounds")
    p_primes_arr = _validate_1d_array(p_only_primes, "p_only_primes")
    p_nonprimes_arr = _validate_1d_array(p_only_nonprimes, "p_only_nonprimes")

    if not (len(r_arr) == len(p_primes_arr) == len(p_nonprimes_arr)):
        raise ValueError(
            f"Tamanhos incompatíveis: len(rounds)={len(r_arr)}, "
            f"len(p_only_primes)={len(p_primes_arr)}, len(p_only_nonprimes)={len(p_nonprimes_arr)}."
        )

    p_with_replacement = require_real(p_with_replacement, "p_with_replacement")

    _require_probabilities(p_primes_arr, "p_only_primes")
    _require_probabilities(p_nonprimes_arr, "p_only_nonprimes")
    _require_probabilities(np.asarray([p_with_replacement]), "p_with_replacement")
    p_primes = p_primes_arr * 100.0
    p_nonprimes = p_nonprimes_arr * 100.0
    p_rep = float(p_with_replacement) * 100.0

    fig, ax = plt.subplots(figsize=(7.5, 5.5), dpi=120)
    fig.patch.set_facecolor("white")

    ax.plot(
        r_arr,
        p_nonprimes,
        marker="o",
        markersize=4,
        color="#2ca02c",
        linewidth=2,
        label="Se só saírem NÃO-primos (máx. possível)",
    )
    ax.axhline(
        p_rep,
        color="#7f7f7f",
        linestyle="--",
        linewidth=1.5,
        label=f"Com reposição (constante: {p_rep:.2f}%)",
    )
    ax.plot(
        r_arr,
        p_primes,
        marker="s",
        markersize=4,
        color="#d62728",
        linewidth=2,
        label="Se só saírem PRIMOS (mín. possível)",
    )

    ax.fill_between(
        r_arr,
        p_primes,
        p_nonprimes,
        color="#1f77b4",
        alpha=0.10,
        label="Faixa de variação possível",
    )
    ax.set_title(
        f"Dinâmica Condicional ao Longo de {len(r_arr)} Retiradas",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Número da Retirada (r)", fontsize=10)
    ax.set_ylabel("Probabilidade do Próximo Ser Primo (%)", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(frameon=True, fontsize=8.5, loc="upper left")

    return fig, ax
