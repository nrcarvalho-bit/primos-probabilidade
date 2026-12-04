"""Módulo privado de validação de argumentos para o pacote primos_prob."""

from __future__ import annotations

from numbers import Integral, Real

import numpy as np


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


def require_real_array(values: object, name: str) -> np.ndarray:
    """Valida escalares ou arranjos reais finitos e retorna um array float64 de mesma forma.

    A forma pode ser escalar. Argumentos booleanos, textuais ou complexos causam TypeError.
    Valores não finitos, não representáveis em float64 ou de forma irregular causam ValueError.
    As entradas não são modificadas. A conversão final pode arredondar valores reais.
    """
    array = values if isinstance(values, np.ndarray) else np.asarray(values, dtype=object)
    if array.dtype.kind == "O":
        if any(isinstance(value, bool) or not isinstance(value, Real) for value in array.flat):
            raise TypeError(f"{name} deve conter apenas números reais")
    elif array.dtype.kind not in "iuf":
        raise TypeError(f"{name} deve conter apenas números reais")
    try:
        with np.errstate(over="ignore"):
            result = array.astype(np.float64, copy=False)
    except OverflowError as error:
        raise ValueError(f"{name} excede o intervalo de float64") from error
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} deve conter apenas valores finitos em float64")
    return result


def require_integer_vector(values: object, name: str) -> np.ndarray:
    """Retorna vetor 1D de inteiros exatos, sem normalizar por ponto flutuante.

    Aceita vetores vazios. Formas diferentes de 1D causam ValueError e elementos que
    não sejam inteiros causam TypeError. O argumento original não é alterado.
    """
    array = values if isinstance(values, np.ndarray) else np.asarray(values, dtype=object)
    if array.ndim != 1:
        raise ValueError(f"{name} deve ser um vetor 1D")
    if not array.size:
        return np.empty(0, dtype=np.int64)
    if array.dtype.kind in "iu":
        return array
    if array.dtype.kind == "O":
        return np.array([require_int(value, name) for value in array], dtype=object)
    raise TypeError(f"{name} deve conter apenas inteiros")


def require_generator(rng: object) -> None:
    """Exige um Generator NumPy sem modificá-lo."""
    if not isinstance(rng, np.random.Generator):
        raise TypeError(f"rng deve ser numpy.random.Generator, recebido {type(rng).__name__}")


def require_real(value: object, name: str) -> float:
    """Retorna um escalar real finito em float64, com o arredondamento dessa precisão."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} deve ser um número real, recebido {type(value).__name__}")
    return float(require_real_array(value, name))
