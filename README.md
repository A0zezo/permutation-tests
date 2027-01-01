# permutation-tests

Permutation tests: build the null distribution by relabelling the data instead of assuming its shape. A
permutation test answers "how often would a difference this large appear if the labels meant nothing?" by
shuffling many times and recomputing the statistic. Nothing is assumed about the distribution, which is
what makes it the right tool for small samples, heavy tails, or a statistic with no known standard error.
The price is resolution: with n shuffles the smallest reportable p-value is 1 / (n + 1).

## Layout

```
permtests/tests.py     permutation_test, two_sample, paired (sign-flipping), correlation, custom statistic
tests/test_tests.py    clear and null differences, the p-value floor, paired and correlation cases, errors
demo.py                a heavy-tailed two-sample comparison, a paired before/after, and a correlation
```

## Run it

```
python3 -m pytest -q
python3 demo.py
```

## Real output

```
control n=12, mean 1.23
treatment n=9, mean 3.72
  difference of means -2.50, permutation p 0.0462 from 10000 shuffles in 0.04 s

paired before/after: mean difference 0.34, p 0.0080

correlation 0.53, permutation p 0.0076 on 25 points

resolution: the smallest p-value a test can report is 1 / (permutations + 1)
     100 shuffles -> floor 0.0099
    1000 shuffles -> floor 0.0010
   10000 shuffles -> floor 0.0001
```

Tests:

```
........                                                                 [100%]
8 passed in 0.05s
```

## What the numbers say

- The heavy-tailed comparison (12 lognormal values against 9) gives a difference of means of -2.50 with
  p = 0.0462 from 10000 shuffles, in 0.04 s. That is the case where a t-test's normality assumption is
  shaky and the permutation test needs no assumption at all.
- The paired before/after data, a consistent 0.34 mean drop across 8 pairs, gives p = 0.0080 with 5000
  sign flips. The paired test uses only the direction of each difference, so a consistent small shift is
  significant even though the raw values overlap heavily.
- The correlation test on 25 points gives r = 0.53 with p = 0.0076, and the null distribution is built by
  shuffling one column, which is exactly the hypothesis "these two are unrelated".
- The resolution floor is printed for three shuffle counts: 0.0099 at 100 shuffles, 0.0010 at 1000, 0.0001
  at 10000. A test that reports p = 0.0000 with 1000 shuffles is reporting its own resolution, not a fact.

## Limits

- Exchangeability is the assumption. Paired and two-sample tests here assume the labels or signs are
  interchangeable under the null, which fails for paired data with order effects and for samples drawn from
  different populations in a way that is not just a location shift.
- Random shuffling is Monte Carlo: the p-value has its own sampling error, and `seed` makes runs
  reproducible but does not make them exact. An exact test enumerates all permutations, which is only
  feasible for very small samples.
- No confidence intervals, no effect sizes beyond the statistic itself, and no multiple-comparison
  correction: combine it with the FDR procedures if you run many of these.
- Two-sided p-values are computed as the share of |statistic| at least as large as observed, which is the
  right definition for a symmetric statistic and a rough one otherwise.
