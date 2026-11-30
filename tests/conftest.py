"""Configuração comum dos testes: backend gráfico sem janela."""

import matplotlib
import pytest

matplotlib.use("Agg")

# Testes de vários segundos (100 000 simulações ou geração de figuras): veja `pytest --durations=8`.
SLOW_TESTS = {
    "test_default_config_reproduces_the_prototype_counts",
    "test_regression_prototype_01",
    "test_same_config_gives_identical_table",
}


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Acrescenta o marcador ``slow``; use ``pytest -m "not slow"`` para a rotina diária."""
    for item in items:
        if getattr(item, "originalname", item.name) in SLOW_TESTS:
            item.add_marker(pytest.mark.slow)
