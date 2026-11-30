"""Módulo privado de validação de argumentos para o pacote primos_prob."""

from __future__ import annotations

from numbers import Integral


def require_int(value: object, name: str) -> int:
    """Valida se um valor é um inteiro e o devolve como ``int`` do Python.

    São aceitos ``int`` e inteiros do NumPy (por exemplo, ``numpy.int64``). São recusados ``bool``
    (e ``numpy.bool_``), ``float``, ``str``, ``None`` e qualquer outro valor que não seja inteiro.

    Pré-condições:
        value (object): O valor a ser validado.
        name (str): O nome do parâmetro para inclusão em mensagens de erro.

    Pós-condições:
        Retorna o valor como ``int`` do Python (mesmo valor numérico da entrada).

    Invariantes:
        Função pura, sem efeitos colaterais.

    Erros:
        TypeError: Se ``value`` não for inteiro (``int`` ou inteiro do NumPy) ou for ``bool``.
    """
    if isinstance(value, bool) or not isinstance(value, Integral):
        msg = (
            f"O parâmetro '{name}' deve ser um inteiro (int ou inteiro do NumPy), "
            f"recebido {type(value).__name__}."
        )
        raise TypeError(msg)
    return int(value)


def require_int_in_range(
    value: object,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    """Valida se um valor é um inteiro e está dentro do intervalo [min_value, max_value].

    Pré-condições:
        value (object): O valor a ser validado (``int`` ou inteiro do NumPy).
        name (str): O nome do parâmetro.
        min_value (int | None): Limite inferior inclusivo (se fornecido).
        max_value (int | None): Limite superior inclusivo (se fornecido).

    Pós-condições:
        Retorna o valor verificado como ``int`` do Python.

    Invariantes:
        Função pura, sem efeitos colaterais.

    Erros:
        TypeError: Se ``value`` não for inteiro (``int`` ou inteiro do NumPy) ou for ``bool``.
        ValueError: Se ``value`` for menor que ``min_value`` ou maior que ``max_value``.
    """
    val = require_int(value, name)
    if min_value is not None and val < min_value:
        raise ValueError(
            f"O parâmetro '{name}' deve ser maior ou igual a {min_value}, recebido {val}."
        )
    if max_value is not None and val > max_value:
        raise ValueError(
            f"O parâmetro '{name}' deve ser menor ou igual a {max_value}, recebido {val}."
        )
    return val
