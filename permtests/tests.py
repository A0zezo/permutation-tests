"""Permutation tests: build the null distribution by shuffling instead of assuming its shape.

A permutation test answers "how often would a difference this large appear if the labels meant nothing?"
by relabelling the data many times and recomputing the statistic. Nothing is assumed about the
distribution, which is what makes it the right tool for small samples, heavy tails, or a statistic with no
known standard error. The price is that the p-value resolution is 1 / (permutations + 1), so a test with
1000 shuffles cannot report anything below 0.001.
"""
from __future__ import annotations

import math
import random


def _check_permutations(permutations: int) -> None:
    if permutations < 1:
        raise ValueError("permutations must be at least 1")


def _p_value(observed: float, null_values, two_sided: bool) -> float:
    if two_sided:
        threshold = abs(observed)
        extreme = sum(1 for value in null_values if abs(value) >= threshold - 1e-12)
    else:
        extreme = sum(1 for value in null_values if value >= observed - 1e-12)
    return (extreme + 1) / (len(null_values) + 1)


def permutation_test(first, second, statistic=None, permutations: int = 2000, seed: int = 0, two_sided: bool = True):
    """Compare two samples by relabelling the pooled values."""
    _check_permutations(permutations)
    left = [float(value) for value in first]
    right = [float(value) for value in second]
    if not left or not right:
        raise ValueError("both samples must be non-empty")
    pooled = left + right
    size = len(left)
    if statistic is None:
        def statistic(sample_left, sample_right):
            return sum(sample_left) / len(sample_left) - sum(sample_right) / len(sample_right)
    observed = statistic(left, right)
    rng = random.Random(seed)
    null = []
    for _ in range(permutations):
        rng.shuffle(pooled)
        null.append(statistic(pooled[:size], pooled[size:]))
    return {"statistic": observed, "p_value": _p_value(observed, null, two_sided), "permutations": permutations}


def two_sample_permutation_test(first, second, permutations: int = 2000, seed: int = 0):
    return permutation_test(first, second, permutations=permutations, seed=seed)


def paired_permutation_test(before, after, permutations: int = 2000, seed: int = 0, two_sided: bool = True):
    """Flip the sign of each paired difference: the null is that the difference has no direction."""
    _check_permutations(permutations)
    left = [float(value) for value in before]
    right = [float(value) for value in after]
    if len(left) != len(right):
        raise ValueError("paired samples must be the same length")
    if not left:
        raise ValueError("no pairs")
    differences = [b - a for b, a in zip(left, right)]
    observed = sum(differences) / len(differences)
    rng = random.Random(seed)
    null = []
    for _ in range(permutations):
        total = sum(difference if rng.random() < 0.5 else -difference for difference in differences)
        null.append(total / len(differences))
    return {"statistic": observed, "p_value": _p_value(observed, null, two_sided), "permutations": permutations}


def correlation_permutation_test(x, y, permutations: int = 2000, seed: int = 0):
    _check_permutations(permutations)
    left = [float(value) for value in x]
    right = [float(value) for value in y]
    if len(left) != len(right):
        raise ValueError("x and y must be the same length")
    if len(left) < 3:
        raise ValueError("need at least three points")

    def correlation(first, second):
        mean_first = sum(first) / len(first)
        mean_second = sum(second) / len(second)
        numerator = sum((a - mean_first) * (b - mean_second) for a, b in zip(first, second))
        denominator = math.sqrt(sum((a - mean_first) ** 2 for a in first) * sum((b - mean_second) ** 2 for b in second))
        return numerator / denominator if denominator else 0.0

    observed = correlation(left, right)
    rng = random.Random(seed)
    shuffled = list(right)
    null = []
    for _ in range(permutations):
        rng.shuffle(shuffled)
        null.append(correlation(left, shuffled))
    return {"statistic": observed, "p_value": _p_value(observed, null, True), "permutations": permutations}
