"""Contratos de _validation: inteiros do Python e do NumPy, recusa de bool e não inteiros."""

from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

from primos_prob._validation import require_int, require_int_in_range


@pytest.mark.parametrize(
    "value",
    [7, 0, -3, 10**30, np.int64(7), np.int32(7), np.int8(7), np.uint8(7), np.uint64(7)],
)
def test_integers_are_accepted_and_returned_as_python_int(value: object) -> None:
    result = require_int(value, "x")
    assert type(result) is int
    assert result == int(value)  # type: ignore[call-overload]


@pytest.mark.parametrize(
    "value",
    [
        True,
        False,
        np.True_,
        1.0,
        np.float64(1.0),
        np.float32(1.0),
        "7",
        None,
        1 + 0j,
        Fraction(3, 1),
        Decimal(3),
        [1],
        (1,),
    ],
)
def test_non_integers_and_booleans_are_rejected(value: object) -> None:
    with pytest.raises(TypeError, match="'x'"):
        require_int(value, "x")


def test_error_message_names_the_parameter_and_the_received_type() -> None:
    with pytest.raises(TypeError, match=r"'n_draws'.*float"):
        require_int(2.5, "n_draws")


def test_numpy_integers_work_in_range_checks() -> None:
    assert require_int_in_range(np.int64(5), "x", min_value=1, max_value=5) == 5
    assert type(require_int_in_range(np.int64(5), "x")) is int
    with pytest.raises(ValueError):
        require_int_in_range(np.int64(6), "x", max_value=5)
    with pytest.raises(ValueError):
        require_int_in_range(np.int64(0), "x", min_value=1)


def test_range_bounds_are_inclusive() -> None:
    assert require_int_in_range(1, "x", min_value=1, max_value=3) == 1
    assert require_int_in_range(3, "x", min_value=1, max_value=3) == 3


def test_range_checks_still_reject_booleans_and_floats() -> None:
    with pytest.raises(TypeError):
        require_int_in_range(True, "x", min_value=0)
    with pytest.raises(TypeError):
        require_int_in_range(np.bool_(True), "x", min_value=0)
    with pytest.raises(TypeError):
        require_int_in_range(3.0, "x", min_value=0)
