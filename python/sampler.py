"""Reconstruct the Gaussian experiment from section 6 of the report."""

from math import fsum, log, sqrt
from random import Random
from statistics import mean, stdev
from typing import NamedTuple

TRUTH = (0.5, 0.3, 0.2)
PRIOR_MEAN = 0.5
PRIOR_SD = 0.1


class Fit(NamedTuple):
    draws: list
    acceptance: float
    exact_mean: tuple
    exact_sd: tuple


def simulate(seed=42):
    """100 rows including the fixed initial observation."""
    rng = Random(seed)
    rows = [(10.0, 20.0, 30.0)]
    for _ in range(99):
        rows.append(tuple(b * x + rng.gauss(0, 1) for b, x in zip(TRUTH, rows[-1])))
    return rows


def exact_posterior(data):
    """Independent Gaussian posteriors conditional on the initial row."""
    means, sds = [], []
    for column in zip(*data):
        x, y = column[:-1], column[1:]
        precision = PRIOR_SD ** -2 + fsum(v * v for v in x)
        weighted = PRIOR_MEAN / PRIOR_SD**2 + fsum(u * v for u, v in zip(x, y))
        means.append(weighted / precision)
        sds.append(1 / sqrt(precision))
    return tuple(means), tuple(sds)


def log_target(beta, pairs):
    """Log posterior up to a constant, evaluated on all adjacent pairs."""
    prior = sum(((b - PRIOR_MEAN) / PRIOR_SD) ** 2 for b in beta)
    b1, b2, b3 = beta
    residuals = fsum(
        (y1 - b1*x1)**2 + (y2 - b2*x2)**2 + (y3 - b3*x3)**2
        for (x1, x2, x3), (y1, y2, y3) in pairs
    )
    return -0.5 * (prior + residuals)


def fit(data, seed=43, iterations=10000, burn=1000, thin=10):
    """Random-walk Metropolis with a joint, symmetric Gaussian proposal."""
    if len(data) < 2 or any(len(row) != 3 for row in data):
        raise ValueError("Expected at least two observations of three series")
    if not 0 <= burn < iterations or not 1 <= thin <= iterations - burn:
        raise ValueError("The schedule must retain at least one draw")
    rng = Random(seed)
    pairs = list(zip(data, data[1:]))
    current = (PRIOR_MEAN,) * 3
    score = log_target(current, pairs)
    draws = []
    accepted = 0
    for step in range(1, iterations + 1):
        candidate = tuple(b + rng.gauss(0, 0.1) for b in current)
        new_score = log_target(candidate, pairs)
        if log(1 - rng.random()) < new_score - score:
            current, score = candidate, new_score
            accepted += 1
        # Rejected steps still count as visits to the current state.
        if step > burn and (step - burn) % thin == 0:
            draws.append(current)
    return Fit(draws, accepted / iterations, *exact_posterior(data))


def summary(result):
    """One row for each persistence coefficient, in series order."""
    for j, values in enumerate(zip(*result.draws)):
        ordered = sorted(values)
        yield (TRUTH[j], mean(values), result.exact_mean[j], stdev(values),
               result.exact_sd[j], ordered[int(len(values) * .025)],
               ordered[int(len(values) * .975)])


if __name__ == "__main__":
    result = fit(simulate())
    print(f"{len(result.draws)} saved states, {result.acceptance:.2%} acceptance")
    print("  truth  MH mean    exact    MH SD exact SD     2.5%    97.5%")
    for row in summary(result):
        print(" ".join(f"{value:7.4f}" for value in row))
