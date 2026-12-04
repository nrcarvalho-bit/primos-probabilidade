"""Gráfico da estrutura dos primos: lacunas, lacunas recordes, resíduos e viés de Chebyshev."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from primos_prob._plotting_style import BLACK, BLUE, GRAY, ORANGE
from primos_prob.prime_structure import StructureData


def plot_prime_structure(data: StructureData) -> tuple[Figure, tuple[Axes, Axes, Axes, Axes]]:
    """Quatro painéis: (a) lacunas normalizadas, (b) lacunas recordes, (c) resíduos, (d) Chebyshev.

    Pré-condições:
        data: :class:`StructureData` de :func:`primos_prob.prime_structure.structure_data`
        (vetores não vazios e coerentes entre si).

    Pós-condições:
        Devolve ``(fig, (ax_a, ax_b, ax_c, ax_d))``; nada é exibido nem salvo. (c) mostra
        o desvio relativo de cada classe coprima em %, um grupo por módulo.

    Invariantes: ``data`` não é alterado; fundo da figura branco.

    Erros: ValueError se algum vetor estiver vazio ou os de resíduos tiverem tamanhos diferentes.
    """
    if data.normalized.size == 0 or data.record_gap.size == 0 or data.walk_x.size == 0:
        raise ValueError("data tem vetores vazios")
    if not (len(data.moduli) == len(data.residue_classes) == len(data.residue_deviation)):
        raise ValueError("moduli, classes e desvios devem ter o mesmo tamanho")

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), facecolor="white")
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    top = float(np.ceil(np.percentile(data.normalized, 99.9)))
    excluded = np.count_nonzero(data.normalized > top)
    excluded_count = f"{excluded:,}".replace(",", ".")
    excluded_percentage = f"{100 * excluded / data.normalized.size:.3f}".replace(".", ",")
    observations = "observação" if excluded == 1 else "observações"
    ax_a.hist(
        data.normalized,
        bins=np.linspace(0, top, 30),
        density=True,
        color=BLUE,
        alpha=0.6,
        label=(
            f"lacunas normalizadas (p ≥ 1000)\ncorte em g/ln p ≤ {top:g}\n"
            f"{excluded_count} {observations} ({excluded_percentage}%) fora do eixo\n"
            "média e desvio-padrão calculados\nsobre o conjunto completo"
        ),
    )
    t = np.linspace(0, top, 300)
    ax_a.plot(t, np.exp(-t), color=ORANGE, ls="--", lw=2, label="exp(−t): heurística de Cramér")
    ax_a.set(title="(a) Lacunas g / ln p", xlabel="g / ln p", ylabel="densidade")
    ax_a.set_xlim(0, top)
    ax_a.legend()

    gap, start = data.record_gap, data.record_start
    ax_b.loglog(start, gap, "o", color=BLACK, label="lacunas recordes")
    p_grid = np.logspace(np.log10(max(start.min(), 2)), np.log10(data.n_max), 200)
    ax_b.loglog(p_grid, np.log(p_grid), color=BLUE, ls="-.", label="ln p (lacuna média)")
    ax_b.loglog(
        p_grid, np.log(p_grid) ** 2, color=ORANGE, ls="--", label="(ln p)² (CONJECTURA de Cramér)"
    )
    ax_b.set(title="(b) Lacunas recordes", xlabel="p (início da lacuna)", ylabel="lacuna")
    ax_b.legend()

    for k, (classes, deviation) in enumerate(
        zip(data.residue_classes, data.residue_deviation, strict=True)
    ):
        offsets = np.linspace(-0.25, 0.25, len(classes)) if len(classes) > 1 else np.zeros(1)
        ax_c.plot(k + offsets, 100 * deviation, "o", color=BLUE)
        for off, a, dev in zip(offsets, classes, deviation, strict=True):
            ax_c.annotate(
                str(a),
                (k + off, 100 * dev),
                textcoords="offset points",
                xytext=(0, 6),
                ha="center",
                fontsize=8,
            )
    ax_c.axhline(0, color=GRAY, lw=1)
    ax_c.set_xticks(range(len(data.moduli)), [f"m = {m}" for m in data.moduli])
    ax_c.set(
        title=f"(c) Primos por classe de resíduo (até {data.n_max:,})".replace(",", " "),
        ylabel="desvio da média por classe (%)",
    )

    ax_d.semilogx(data.walk_x, data.walk_d, color=BLACK, lw=1.6)
    ax_d.axhline(0, color=ORANGE, ls="--", lw=1.5, label="empate entre as classes 1 e 3 (mod 4)")
    negative = data.walk_d < 0
    if negative.any():
        index = np.argmax(negative)
        x, difference = data.walk_x[index], data.walk_d[index]
        ax_d.plot(x, difference, marker="o", color=BLUE, zorder=4)
        formatted_x = f"{x:,}".replace(",", ".")
        ax_d.annotate(
            f"primeira inversão: D({formatted_x}) = {difference}",
            xy=(x, difference),
            xytext=(0.04, 0.24),
            textcoords="axes fraction",
            color=BLUE,
            fontsize=9,
            arrowprops={"arrowstyle": "->", "color": BLUE},
        )
    ax_d.set(title="(d) Viés de Chebyshev", xlabel="x", ylabel="π(x; 4, 3) − π(x; 4, 1)")
    ax_d.legend()

    for ax in (ax_a, ax_b, ax_c, ax_d):
        ax.grid(True, which="major", alpha=0.3)
    fig.suptitle("Estrutura dos primos: lacunas e classes de resíduos", fontsize=14)
    fig.tight_layout()
    return fig, (ax_a, ax_b, ax_c, ax_d)
