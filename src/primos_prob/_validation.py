"""Módulo privado de validação de argumentos para o pacote primos_prob."""

from __future__ import annotations


def require_int(value: object, name: str) -> int:
    """Valida se um valor é um inteiro (int) e não um booleano (bool).

    Pré-condições:
        value (object): O valor a ser validado.
        name (str): O nome do parâmetro para inclusão em mensagens de erro.

    Pós-condições:
        Retorna o valor como `int`.

    Invariantes:
        Função pura, sem efeitos colaterais.

    Erros:
        TypeError: Se `value` não for `int` ou for do tipo `bool`.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        msg = f"O parâmetro '{name}' deve ser um inteiro (int), recebido {type(value).__name__}."
        raise TypeError(msg)
    return value


def require_int_in_range(
    value: object,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    """Valida se um valor é um inteiro e está dentro do intervalo [min_value, max_value].

    Pré-condições:
        value (object): O valor a ser validado.
        name (str): O nome do parâmetro.
        min_value (int | None): Limite inferior inclusivo (se fornecido).
        max_value (int | None): Limite superior inclusivo (se fornecido).

    Pós-condições:
        Retorna o valor verificado como `int`.

    Invariantes:
        Função pura, sem efeitos colaterais.

    Erros:
        TypeError: Se `value` não for `int` ou for `bool`.
        ValueError: Se `value` for menor que `min_value` ou maior que `max_value`.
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
