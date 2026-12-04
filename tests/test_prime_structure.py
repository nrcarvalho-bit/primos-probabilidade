"""Contratos de prime_structure: lacunas, primos gêmeos, resíduos e viés de Chebyshev."""

import numpy as np
import pytest

from primos_prob.prime_structure import (
    StructureData,
    chebyshev_walk,
    class_relative_deviation,
    coprime_residues,
    cramer_ratio,
    first_chebyshev_reversal,
    normalized_gaps,
    prime_array,
    prime_gaps,
    record_gaps,
    residue_class_counts,
    structure_data,
    twin_prime_count,
    twin_prime_estimate,
)

# Lacunas recordes até 10^7 (OEIS A005250) e primos onde começam (OEIS A002386).
RECORD_GAPS = [
    1,
    2,
    4,
    6,
    8,
    14,
    18,
    20,
    22,
    34,
    36,
    44,
    52,
    72,
    86,
    96,
    112,
    114,
    118,
    132,
    148,
    154,
]
RECORD_STARTS = [
    2,
    3,
    7,
    23,
    89,
    113,
    523,
    887,
    1129,
    1327,
    9551,
    15683,
    19609,
    31397,
    155921,
    360653,
    370261,
    492113,
    1349533,
    1357201,
    2010733,
    4652353,
]
# Pares de primos gêmeos até 10^k (OEIS A007508).
TWIN_PAIRS = {10**3: 35, 10**4: 205, 10**5: 1224, 10**6: 8169, 10**7: 58980}


@pytest.fixture(scope="module")
def primes_1e7() -> np.ndarray:
    return prime_array(10**7)


# ---------- prime_array e lacunas ----------


def test_prime_array_small_and_last_prime(primes_1e7: np.ndarray) -> None:
    assert prime_array(30).tolist() == [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]
    assert prime_array(2).tolist() == [2]
    assert primes_1e7.dtype == np.int64 and primes_1e7.size == 664579
    assert primes_1e7[-1] == 9_999_991


@pytest.mark.parametrize("bad", [1, 0, -5, 10**8 + 1])
def test_prime_array_rejects_out_of_range(bad: int) -> None:
    with pytest.raises(ValueError):
        prime_array(bad)


@pytest.mark.parametrize("bad", [10.0, "10", None, True])
def test_prime_array_rejects_non_integers(bad: object) -> None:
    with pytest.raises(TypeError):
        prime_array(bad)  # type: ignore[arg-type]


def test_prime_gaps_small_case() -> None:
    assert prime_gaps(prime_array(30)).tolist() == [1, 2, 2, 4, 2, 4, 2, 4, 6]


def test_gaps_are_even_after_the_first_and_obey_bertrand(primes_1e7: np.ndarray) -> None:
    gaps = prime_gaps(primes_1e7)
    assert gaps[0] == 1 and np.all(gaps[1:] % 2 == 0)
    assert np.all(primes_1e7[1:] < 2 * primes_1e7[:-1])  # TEOREMA (Bertrand)
    assert gaps.sum() == primes_1e7[-1] - 2


@pytest.mark.parametrize(
    "bad",
    [
        np.array([2]),
        np.array([3, 3, 5]),
        np.array([5, 3]),
        np.array([1, 2, 3]),
        np.array([2.0, 3.0]),
        np.zeros((2, 2), dtype=int),
    ],
)
def test_prime_functions_reject_invalid_primes(bad: np.ndarray) -> None:
    with pytest.raises(ValueError):
        prime_gaps(bad)


def test_prime_gaps_does_not_modify_input() -> None:
    p = prime_array(100)
    before = p.copy()
    prime_gaps(p)
    assert np.array_equal(p, before)


# ---------- lacunas normalizadas, recordes e Cramér ----------


def test_normalized_gaps_values_and_mean(primes_1e7: np.ndarray) -> None:
    p = prime_array(2000)
    values = normalized_gaps(p, min_prime=1000)
    base = p[:-1][p[:-1] >= 1000]
    assert np.allclose(values, np.diff(p)[p[:-1] >= 1000] / np.log(base))
    assert abs(normalized_gaps(primes_1e7).mean() - 1.0) < 0.01  # OBSERVAÇÃO EMPÍRICA


def test_normalized_gaps_dispersion_is_below_exponential(primes_1e7: np.ndarray) -> None:
    """OBSERVAÇÃO EMPÍRICA: desvio-padrão 0,83 < 1 (o da exponencial de média 1)."""
    assert 0.7 < normalized_gaps(primes_1e7).std() < 0.95


def test_normalized_gaps_rejects_bad_arguments() -> None:
    p = prime_array(100)
    with pytest.raises(ValueError):
        normalized_gaps(p, min_prime=1)
    with pytest.raises(ValueError):
        normalized_gaps(p, min_prime=1000)
    with pytest.raises(TypeError):
        normalized_gaps(p, min_prime=10.0)  # type: ignore[arg-type]


def test_record_gaps_match_the_classical_list(primes_1e7: np.ndarray) -> None:
    gaps, starts = record_gaps(primes_1e7)
    assert gaps.tolist() == RECORD_GAPS
    assert starts.tolist() == RECORD_STARTS


def test_record_gaps_are_strict_records_and_start_at_two() -> None:
    p = prime_array(10_000)
    gaps, starts = record_gaps(p)
    assert (gaps[0], starts[0]) == (1, 2)
    assert np.all(np.diff(gaps) > 0)
    all_gaps = prime_gaps(p)
    for g, s in zip(gaps, starts, strict=True):
        i = int(np.searchsorted(p, s))
        assert all_gaps[i] == g and (all_gaps[:i] < g).all()


def test_cramer_ratio_below_one_for_observed_records(primes_1e7: np.ndarray) -> None:
    """OBSERVAÇÃO EMPÍRICA: razões g / (ln p)^2 abaixo de 1 para p >= 1000."""
    gaps, starts = record_gaps(primes_1e7)
    ratios = cramer_ratio(gaps[starts >= 1000], starts[starts >= 1000])
    assert ratios.max() < 1.0 and ratios.max() == pytest.approx(0.7026, abs=1e-3)


@pytest.mark.parametrize(
    "gap, start",
    [
        (np.array([0]), np.array([5])),
        (np.array([3]), np.array([1])),
        (np.array([3, 4]), np.array([5])),
        (np.array([]), np.array([])),
    ],
)
def test_cramer_ratio_rejects_invalid_input(gap: np.ndarray, start: np.ndarray) -> None:
    with pytest.raises(ValueError):
        cramer_ratio(gap, start)


# ---------- primos gêmeos ----------


@pytest.mark.parametrize("limit, expected", sorted(TWIN_PAIRS.items()))
def test_twin_prime_counts_match_known_values(limit: int, expected: int) -> None:
    assert twin_prime_count(prime_array(limit)) == expected


def test_twin_prime_estimate_is_close_but_not_exact(primes_1e7: np.ndarray) -> None:
    """CONJECTURA de Hardy-Littlewood; OBSERVAÇÃO: erro de -0,4 % em 10^7."""
    estimate = twin_prime_estimate(1e7)
    assert estimate == pytest.approx(58754, abs=1)
    assert abs(estimate - twin_prime_count(primes_1e7)) / 58980 < 0.01
    assert twin_prime_estimate(1e5) < twin_prime_estimate(1e6) < estimate


@pytest.mark.parametrize("bad", [1.99, float("nan"), float("inf"), -3.0])
def test_twin_prime_estimate_rejects_invalid_x(bad: float) -> None:
    with pytest.raises(ValueError):
        twin_prime_estimate(bad)


# ---------- resíduos ----------


def test_coprime_residues() -> None:
    assert coprime_residues(10).tolist() == [1, 3, 7, 9]
    assert coprime_residues(12).tolist() == [1, 5, 7, 11]
    assert coprime_residues(2).tolist() == [1]
    assert coprime_residues(13).tolist() == list(range(1, 13))


@pytest.mark.parametrize("bad", [1, 0, -4])
def test_coprime_residues_rejects_small_moduli(bad: int) -> None:
    with pytest.raises(ValueError):
        coprime_residues(bad)
    with pytest.raises(TypeError):
        coprime_residues(4.0)  # type: ignore[arg-type]


def test_residue_counts_mod_4_match_known_values() -> None:
    classes, counts = residue_class_counts(prime_array(10**6), 4)
    assert classes.tolist() == [1, 3] and counts.tolist() == [39175, 39322]


def test_residue_counts_exclude_primes_dividing_the_modulus() -> None:
    p = prime_array(10**5)
    assert residue_class_counts(p, 10)[1].sum() == p.size - 2  # fora: 2 e 5
    assert residue_class_counts(p, 3)[1].sum() == p.size - 1  # fora: 3
    assert residue_class_counts(p, 4)[1].sum() == p.size - 1  # fora: 2


def test_dirichlet_classes_are_balanced_up_to_1e7(primes_1e7: np.ndarray) -> None:
    """TEOREMA (Dirichlet) e OBSERVAÇÃO: desvio por classe < 0,11 % para m = 3, 4, 8, 10."""
    for modulus in (3, 4, 8, 10):
        _, counts = residue_class_counts(primes_1e7, modulus)
        assert np.abs(class_relative_deviation(counts)).max() < 0.0011


def test_class_relative_deviation_properties() -> None:
    dev = class_relative_deviation(np.array([90, 100, 110]))
    assert dev == pytest.approx([-0.1, 0.0, 0.1])
    assert dev.mean() == pytest.approx(0.0, abs=1e-15)


@pytest.mark.parametrize(
    "bad", [np.array([]), np.array([0, 0]), np.array([-1, 5]), np.ones((2, 2))]
)
def test_class_relative_deviation_rejects_invalid_counts(bad: np.ndarray) -> None:
    with pytest.raises(ValueError):
        class_relative_deviation(bad)


# ---------- viés de Chebyshev ----------


def test_chebyshev_walk_small_case_and_totals() -> None:
    odd, diff = chebyshev_walk(prime_array(30))
    assert odd.tolist() == [3, 5, 7, 11, 13, 17, 19, 23, 29]
    assert diff.tolist() == [1, 0, 1, 2, 1, 0, 1, 2, 1]
    _, counts = residue_class_counts(prime_array(10**6), 4)
    assert chebyshev_walk(prime_array(10**6))[1][-1] == counts[1] - counts[0]


def test_first_reversal_is_26861() -> None:
    """Leech (1957): primeiro p com pi(p;4,1) > pi(p;4,3)."""
    assert first_chebyshev_reversal(prime_array(26860)) is None
    assert first_chebyshev_reversal(prime_array(26861)) == 26861
    assert first_chebyshev_reversal(prime_array(10**6)) == 26861


def test_chebyshev_bias_is_observed_for_almost_all_primes(primes_1e7: np.ndarray) -> None:
    _, diff = chebyshev_walk(primes_1e7)
    assert (diff > 0).mean() > 0.99
    assert diff[-1] == 218


def test_chebyshev_walk_needs_an_odd_prime() -> None:
    with pytest.raises(ValueError):
        chebyshev_walk(np.array([2, 3])[:1])


# ---------- structure_data ----------


def test_structure_data_is_coherent(primes_1e7: np.ndarray) -> None:
    data = structure_data(primes_1e7, n_max=10**7)
    assert isinstance(data, StructureData)
    assert data.n_max == 10**7 and data.moduli == (3, 4, 8, 10)
    assert data.record_gap.tolist() == RECORD_GAPS
    assert data.walk_x[0] == 10 and data.walk_x[-1] == 10**7
    assert data.walk_d[-1] == 218 and data.walk_d.size == data.walk_x.size
    assert len(data.residue_classes) == len(data.residue_deviation) == 4
    assert [c.size for c in data.residue_classes] == [2, 2, 4, 4]


def test_structure_data_defaults_and_errors() -> None:
    p = prime_array(5000)
    assert structure_data(p).n_max == 4999
    with pytest.raises(ValueError):
        structure_data(prime_array(2000))
    with pytest.raises(ValueError):
        structure_data(p, moduli=())
    with pytest.raises(ValueError):
        structure_data(p, n_max=100)


def test_prime_gaps_rejects_unsigned_values_outside_int64() -> None:
    with pytest.raises(ValueError, match="int64"):
        prime_gaps(np.array([2, 2**63 + 1], dtype=np.uint64))


def test_prime_gaps_rejects_decreasing_unsigned_values() -> None:
    with pytest.raises(ValueError, match="crescente"):
        prime_gaps(np.array([5, 3], dtype=np.uint64))
