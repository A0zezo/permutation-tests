"""A small-sample comparison where the t-test's assumptions are shaky, and a paired before/after."""
import math
import random
import time

from permtests import correlation_permutation_test, paired_permutation_test, two_sample_permutation_test

rng = random.Random(0)
# heavy-tailed, unequal sizes: exactly the case where a permutation test is comfortable
control = [rng.lognormvariate(0, 1.2) for _ in range(12)]
treatment = [rng.lognormvariate(0.6, 1.2) for _ in range(9)]
print(f"control n={len(control)}, mean {sum(control) / len(control):.2f}")
print(f"treatment n={len(treatment)}, mean {sum(treatment) / len(treatment):.2f}")

start = time.perf_counter()
result = two_sample_permutation_test(control, treatment, permutations=10000, seed=1)
seconds = time.perf_counter() - start
print(f"  difference of means {result['statistic']:.2f}, permutation p {result['p_value']:.4f} from {result['permutations']} shuffles in {seconds:.2f} s")

before = [7.1, 7.8, 6.9, 8.2, 7.5, 7.0, 8.0, 7.3]
after = [6.8, 7.4, 6.6, 7.9, 7.1, 6.7, 7.6, 7.0]
paired = paired_permutation_test(before, after, permutations=5000, seed=2)
print()
print(f"paired before/after: mean difference {paired['statistic']:.2f}, p {paired['p_value']:.4f}")

x = [rng.gauss(0, 1) for _ in range(25)]
y = [value * 0.6 + rng.gauss(0, 0.8) for value in x]
correlation = correlation_permutation_test(x, y, permutations=5000, seed=3)
print()
print(f"correlation {correlation['statistic']:.2f}, permutation p {correlation['p_value']:.4f} on 25 points")

print()
print("resolution: the smallest p-value a test can report is 1 / (permutations + 1)")
for permutations in (100, 1000, 10000):
    print(f"  {permutations:>6} shuffles -> floor {1 / (permutations + 1):.4f}")
