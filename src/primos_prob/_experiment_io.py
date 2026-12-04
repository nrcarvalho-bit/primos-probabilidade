"""Operações de entrada e saída comuns aos três experimentos."""

from __future__ import annotations

import csv
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import yaml
from matplotlib.figure import Figure


def read_yaml(path: Path | str) -> object:
    """Lê YAML UTF-8 sem alterar o arquivo; sintaxe inválida causa ValueError."""
    try:
        return yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError(f"configuração: YAML inválido ({error})") from error


def config_fields(data: object, section: str, fields: Sequence[str]) -> dict[str, Any]:
    """Obtém campos de uma seção YAML; chaves obrigatórias ausentes causam ValueError."""
    if not isinstance(data, dict) or not isinstance(data.get(section), dict):
        raise ValueError(f"configuração: seção '{section}' ausente ou inválida")
    values = data[section]
    for field in fields:
        if field not in values:
            raise ValueError(f"configuração: campo '{section}.{field}' ausente")
    return {field: values[field] for field in fields}


def write_csv(
    path: Path,
    columns: Sequence[str],
    rows: Iterable[Sequence[object]],
    *,
    lineterminator: str = "\n",
) -> None:
    """Grava linhas já formatadas com cabeçalho e codificação UTF-8."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator=lineterminator)
        writer.writerow(columns)
        writer.writerows(rows)


def save_figure(figure: Figure, path: Path, **options: Any) -> Path:
    """Grava uma figura a 150 dpi e a fecha, mesmo se criar a pasta ou gravar falhar."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=150, **options)
    finally:
        plt.close(figure)
    return path
