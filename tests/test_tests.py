import random

import pytest

from permtests import (
    correlation_permutation_test,
    paired_permutation_test,
    permutation_test,
    two_sample_permutation_test,
)


def test_clear_difference_is_significant():
    rng = random.Random(0)
    first = [rng.gauss(5, 1) for _ in range(20)]
    second = [rng.gauss(2, 1) for _ in range(20)]
    result = two_sample_permutation_test(first, second, permutations=2000, seed=1)
    assert result["statistic"] > 2
    assert result["p_value"] < 0.01


def test_identical_samples_are_not_significant():
    rng = random.Random(2)
    values = [rng.gauss(0, 1) for _ in range(30)]
    result = two_sample_permutation_test(values[:15], values[15:], permutations=2000, seed=3)
    assert result["p_value"] > 0.05


def test_p_value_has_the_right_floor():
    first = [10.0, 11.0, 12.0]
    second = [1.0, 2.0, 3.0]
    result = two_sample_permutation_test(first, second, permutations=100, seed=0)
    assert result["p_value"] >= 1 / 101


def test_paired_test_uses_the_differences():
    before = [10.0, 12.0, 9.0, 11.0, 13.0, 10.0]
    after = [9.0, 11.0, 8.0, 10.0, 12.0, 9.0]
    result = paired_permutation_test(before, after, permutations=2000, seed=0)
    assert result["statistic"] == pytest.approx(1.0)
    assert result["p_value"] < 0.05


def test_correlation_test_detects_a_relationship():
    rng = random.Random(4)
    x = [rng.gauss(0, 1) for _ in range(40)]
    y = [value * 2 + rng.gauss(0, 0.3) for value in x]
    result = correlation_permutation_test(x, y, permutations=1000, seed=0)
    assert result["statistic"] > 0.8
    assert result["p_value"] < 0.01


def test_custom_statistic():
    result = permutation_test([1, 2, 3], [4, 5, 6], statistic=lambda a, b: max(a) - max(b), permutations=500, seed=0)
    assert result["statistic"] == pytest.approx(-3.0)
    assert result["p_value"] < 0.1


def test_deterministic_with_a_seed():
    first = [1.0, 2.0, 3.0, 4.0]
    second = [2.0, 3.0, 4.0, 5.0]
    one = two_sample_permutation_test(first, second, permutations=200, seed=7)
    two = two_sample_permutation_test(first, second, permutations=200, seed=7)
    assert one == two


def test_validation():
    with pytest.raises(ValueError):
        permutation_test([], [1.0])
    with pytest.raises(ValueError):
        permutation_test([1.0], [2.0], permutations=0)
    with pytest.raises(ValueError):
        paired_permutation_test([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        paired_permutation_test([], [])
    with pytest.raises(ValueError):
        correlation_permutation_test([1.0, 2.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        correlation_permutation_test([1.0, 2.0, 3.0], [1.0, 2.0])
