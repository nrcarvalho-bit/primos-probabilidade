"""Contratos de prime_counting: crivo, pi(x), Li(x), x/ln x, cotas e resumo."""

import math

import numpy as np
import pytest
from scipy.integrate import quad

from primos_prob.prime_counting import (
    MAX_N,
    CountingSummary,
    counting_summary,
    inverse_log,
    log_integral,
    log_spaced_points,
    prime_counting_array,
    prime_sieve,
    schoenfeld_bound,
    x_over_log,
)
from primos_prob.primes import is_prime, primes_up_to

# Valores clássicos de pi(10^k), k = 1..7 (tabelas publicadas de contagem de primos).
KNOWN_PI = {10: 4, 10**2: 25, 10**3: 168, 10**4: 1229, 10**5: 9592, 10**6: 78498, 10**7: 664579}


@pytest.fixture(scope="module")
def pi_1e7() -> np.ndarray:
    return prime_counting_array(10**7)


# ---------- crivo e contagem ----------


def test_sieve_small_cases() -> None:
    assert prime_sieve(0).tolist() == [False]
    assert prime_sieve(1).tolist() == [False, False]
    assert prime_sieve(2).tolist() == [False, False, True]
    assert np.flatnonzero(prime_sieve(30)).tolist() == [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]


def test_sieve_agrees_with_trial_division() -> None:
    flags = prime_sieve(2000)
    assert [bool(f) for f in flags] == [is_prime(n) for n in range(2001)]
    assert np.array_equal(np.flatnonzero(prime_sieve(100)), primes_up_to(100))


@pytest.mark.parametrize("bad", [-1, MAX_N + 1])
def test_sieve_rejects_out_of_range(bad: int) -> None:
    with pytest.raises(ValueError):
        prime_sieve(bad)


@pytest.mark.parametrize("bad", [10.0, "10", None, True])
def test_sieve_rejects_non_integers(bad: object) -> None:
    with pytest.raises(TypeError):
        prime_sieve(bad)  # type: ignore[arg-type]


def test_sieve_accepts_numpy_integers() -> None:
    assert prime_sieve(np.int64(30)).sum() == 10


def test_counting_array_matches_known_values(pi_1e7: np.ndarray) -> None:
    assert pi_1e7.dtype == np.int64 and pi_1e7.size == 10**7 + 1
    for x, expected in KNOWN_PI.items():
        assert pi_1e7[x] == expected


def test_counting_array_is_a_valid_counting_function() -> None:
    pi = prime_counting_array(5000)
    assert pi[0] == 0 and pi[1] == 0 and pi[2] == 1
    assert set(np.diff(pi).tolist()) <= {0, 1}
    assert pi[100] == 25  # o K do protótipo 01 (primos em {0..100})


# ---------- Li(x), x/ln x, 1/ln x ----------


def test_li_at_two_is_zero_and_scalar_is_float() -> None:
    assert log_integral(2) == pytest.approx(0.0, abs=1e-12)
    assert isinstance(log_integral(10.0), float)


@pytest.mark.parametrize("x", [2.5, 10.0, 100.0, 1e4, 1e6, 1e7])
def test_li_matches_numerical_integration(x: float) -> None:
    reference, _ = quad(lambda t: 1.0 / math.log(t), 2.0, x, epsabs=0, epsrel=1e-12, limit=500)
    assert log_integral(x) == pytest.approx(reference, rel=1e-9)


def test_li_is_vectorized_and_strictly_increasing() -> None:
    xs = np.array([2.0, 3.0, 10.0, 1e3, 1e6])
    values = log_integral(xs)
    assert values.shape == xs.shape
    assert np.all(np.diff(values) > 0)


@pytest.mark.parametrize("func", [log_integral, x_over_log, inverse_log])
@pytest.mark.parametrize("bad", [1.99, 0.0, -5.0, float("nan"), float("inf")])
def test_approximations_reject_invalid_x(func, bad: float) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError):
        func(bad)


def test_x_over_log_and_inverse_log_values() -> None:
    assert x_over_log(math.e**5) == pytest.approx(math.e**5 / 5)
    assert inverse_log(math.e**5) == pytest.approx(0.2)
    assert np.allclose(
        x_over_log(np.array([1e3, 1e6])) / np.array([1e3, 1e6]), inverse_log(np.array([1e3, 1e6]))
    )


def test_li_is_a_better_approximation_than_x_over_log(pi_1e7: np.ndarray) -> None:
    for x in (10**3, 10**4, 10**5, 10**6, 10**7):
        li_error = abs(log_integral(x) - pi_1e7[x])
        assert li_error < abs(x_over_log(x) - pi_1e7[x]) / 2
    for x in (10**5, 10**6, 10**7):  # a vantagem de Li cresce com x
        assert abs(log_integral(x) - pi_1e7[x]) < abs(x_over_log(x) - pi_1e7[x]) / 20


# ---------- PNT: observações numéricas ----------


def test_pnt_ratio_decreases_towards_one(pi_1e7: np.ndarray) -> None:
    ratios = [pi_1e7[x] / x_over_log(x) for x in (10**3, 10**4, 10**5, 10**6, 10**7)]
    assert all(r > 1 for r in ratios)
    assert ratios == sorted(ratios, reverse=True)
    assert ratios[-1] == pytest.approx(1.0711, abs=1e-3)


def test_density_decays_like_inverse_log(pi_1e7: np.ndarray) -> None:
    for x in (10**4, 10**6, 10**7):
        assert pi_1e7[x] / x == pytest.approx(inverse_log(x), rel=0.15)
    assert pi_1e7[10**7] / 10**7 < pi_1e7[10**3] / 10**3 / 2


def test_empirical_li_above_pi_and_inside_schoenfeld_bound(pi_1e7: np.ndarray) -> None:
    """OBSERVAÇÃO EMPÍRICA para 2657 <= x <= 10^7 (a cota geral depende da hipótese de Riemann)."""
    x = np.arange(2657, 10**7 + 1, 997)
    diff = log_integral(x.astype(float)) - pi_1e7[x]
    assert np.all(diff > 0)
    assert np.all(diff < schoenfeld_bound(x.astype(float)))


def test_schoenfeld_bound_value_and_domain() -> None:
    assert schoenfeld_bound(1e6) == pytest.approx(1000 * math.log(1e6) / (8 * math.pi))
    with pytest.raises(ValueError):
        schoenfeld_bound(2656.9)


# ---------- pontos e resumo ----------


def test_log_spaced_points_contract() -> None:
    pts = log_spaced_points(10**6, 50)
    assert pts.dtype == np.int64 and pts[0] == 10 and pts[-1] == 10**6
    assert np.all(np.diff(pts) > 0) and pts.size <= 50
    assert log_spaced_points(10, 5).tolist() == [10]


def test_log_spaced_points_rejects_bad_arguments() -> None:
    with pytest.raises(ValueError):
        log_spaced_points(9)
    with pytest.raises(ValueError):
        log_spaced_points(100, 1)
    with pytest.raises(TypeError):
        log_spaced_points(100.0)  # type: ignore[arg-type]


def test_summary_fields_are_consistent() -> None:
    pi = prime_counting_array(10**5)
    xs = np.array([2, 10, 100, 10**4, 10**5])
    s = counting_summary(pi, xs)
    assert isinstance(s, CountingSummary)
    assert s.pi.tolist() == [1, 4, 25, 1229, 9592]
    assert np.allclose(s.density, s.pi / s.x)
    assert np.allclose(s.rel_err_li, s.li_minus_pi / s.pi)
    assert np.allclose(s.x_over_log, xs / np.log(xs))
    assert np.allclose(s.li, log_integral(xs.astype(float)))
    assert all(len(f) == len(xs) for f in s)


def test_summary_does_not_modify_inputs() -> None:
    pi, xs = prime_counting_array(1000), np.array([10, 100, 1000])
    pi0, xs0 = pi.copy(), xs.copy()
    counting_summary(pi, xs)
    assert np.array_equal(pi, pi0) and np.array_equal(xs, xs0)


@pytest.mark.parametrize(
    "pi",
    [
        np.array([0, 0, 2, 3]),
        np.array([0, 1, 1, 2]),
        np.array([0, 0, 1, 0]),
        np.array([0, 0]),
        np.array([0.0, 0.0, 1.0, 2.0]),
        np.zeros((3, 3), dtype=int),
    ],
)
def test_summary_rejects_invalid_counting_functions(pi: np.ndarray) -> None:
    with pytest.raises(ValueError):
        counting_summary(pi, np.array([2]))


@pytest.mark.parametrize("xs", [np.array([1]), np.array([1001]), np.array([], dtype=int)])
def test_summary_rejects_out_of_range_xs(xs: np.ndarray) -> None:
    with pytest.raises(ValueError):
        counting_summary(prime_counting_array(1000), xs)


def test_summary_rejects_non_integer_xs() -> None:
    with pytest.raises(TypeError):
        counting_summary(prime_counting_array(1000), np.array([10.0, 20.0]))


@pytest.mark.parametrize("bad", ["10", ["10"], [True, 10], np.array([10 + 2j])])
def test_approximation_rejects_implicit_cast(bad: object) -> None:
    with pytest.raises(TypeError, match="x"):
        x_over_log(bad)  # type: ignore[arg-type]


def test_inverse_log_domain_includes_values_above_one() -> None:
    assert inverse_log(2) == pytest.approx(1 / np.log(2))
    assert inverse_log(2) > 1
