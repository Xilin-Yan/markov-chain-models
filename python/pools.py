"""A synthetic, coupled example for the manuscript's three balance equations.

Set external inputs to zero. Hold five transfer rates fixed and infer k12.
Only this demonstration uses the coupled equations. See sampler.py for the
separate autoregressive experiment from the report's MATLAB screenshots.
"""

from math import exp, fsum
from random import Random

# Directed rates per time unit in order 12, 21, 13, 31, 23, 32.
RATES = (0.30, 0.08, 0.04, 0.02, 0.12, 0.03)
INITIAL = (60.0, 25.0, 15.0)
SIGMA = 1.5


def derivative(state, rates):
    a, b, c = state
    k12, k21, k13, k31, k23, k32 = rates
    ab = k12 * a - k21 * b
    ac = k13 * a - k31 * c
    bc = k23 * b - k32 * c
    return -ab - ac, ab - bc, ac + bc


def trajectory(rates=RATES, substeps=4):
    """Fourth-order Runge–Kutta. Return times 0, 0.5, ..., 10."""
    if len(rates) != 6 or min(rates) < 0 or substeps < 1:
        raise ValueError("Expected six nonnegative rates and positive substeps")
    h = 0.5 / substeps
    state = INITIAL
    rows = [state]

    def advance(x, slope, dt):
        return tuple(v + dt * d for v, d in zip(x, slope))

    for _ in range(20):
        for _ in range(substeps):
            a = derivative(state, rates)
            b = derivative(advance(state, a, h / 2), rates)
            c = derivative(advance(state, b, h / 2), rates)
            d = derivative(advance(state, c, h), rates)
            state = tuple(x + h * (u + 2*v + 2*w + z) / 6
                          for x, u, v, w, z in zip(state, a, b, c, d))
        rows.append(state)
    return rows


def observations(seed=44):
    """Add independent measurement noise after the known initial state."""
    rng = Random(seed)
    return [tuple(v + rng.gauss(0, SIGMA) for v in row)
            for row in trajectory(substeps=16)[1:]]


def posterior_grid(data, cells=800):
    """Midpoint quadrature with a uniform prior over [0, 0.8]."""
    if len(data) != 20 or any(len(row) != 3 for row in data) or cells < 1:
        raise ValueError("Expected 20 three-pool observations and a positive grid size")
    grid = [(i + 0.5) * 0.8 / cells for i in range(cells)]
    scores = []
    for k12 in grid:
        expected = trajectory((k12, *RATES[1:]))[1:]
        error = fsum((y - mu)**2 for row, prediction in zip(data, expected)
                     for y, mu in zip(row, prediction))
        scores.append(-error / (2 * SIGMA**2))
    best = max(scores)
    weights = [exp(value - best) for value in scores]
    norm = fsum(weights)
    return [(k, w / norm) for k, w in zip(grid, weights)]


def summarize(grid):
    """Return the posterior mean and central 95% interval."""
    def quantile(p):
        cumulative = 0.0
        for k, weight in grid:
            cumulative += weight
            if cumulative >= p:
                return k
        return grid[-1][0]

    return fsum(k * w for k, w in grid), quantile(.025), quantile(.975)


if __name__ == "__main__":
    estimate, low, high = summarize(posterior_grid(observations()))
    print(f"k12 = {RATES[0]:.4f}, posterior mean {estimate:.4f}, "
          f"95% interval [{low:.4f}, {high:.4f}]")
