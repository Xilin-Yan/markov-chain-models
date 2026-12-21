"""Transition models for market shares, a single-server queue and text."""

from collections import Counter, defaultdict
from math import fsum, prod
from random import Random
from typing import NamedTuple


class Market(NamedTuple):
    transition: tuple
    august: tuple
    september: tuple
    december: tuple
    stationary: tuple


def market_forecast():
    """Advance a row vector of shares using monthly switching frequencies."""
    counts = ((336, 48, 96), (32, 224, 64), (64, 32, 704))
    totals = tuple(map(sum, counts))
    transition = tuple(tuple(n / total for n in row)
                       for row, total in zip(counts, totals))
    august = tuple(n / sum(totals) for n in totals)

    def step(shares):
        return tuple(fsum(p * q for p, q in zip(shares, column))
                     for column in zip(*transition))

    september = step(august)
    december = step(step(step(september)))
    # Every transition is positive, so power iteration converges.
    shares = december
    for _ in range(500):
        updated = step(shares)
        if max(abs(x - y) for x, y in zip(updated, shares)) < 1e-15:
            return Market(transition, august, september, december, updated)
        shares = updated
    raise RuntimeError("Market shares did not stabilize")


class Queue(NamedTuple):
    path: list
    mean_system: float
    utilization: float
    exact_mean: float
    exact_utilization: float


def mm1_queue(seed=43):
    """Start empty, record the first 100 units and average over [1000, 101000]."""
    rng = Random(seed)
    arrival, service = 5, 6
    preview, warmup, duration = 100, 1000, 100000
    stop = warmup + duration
    time = area = busy = 0.0
    n = 0  # Includes the customer in service.
    path = [(time, n)]
    while time < stop:
        rate = arrival + (service if n else 0)
        end = min(stop, time + rng.expovariate(rate))
        # Count only the part of this holding time inside the measurement window.
        dt = max(0.0, end - max(time, warmup))
        area += dt * n
        busy += dt * (n > 0)
        if end == stop:
            break
        n += 1 if rng.random() < arrival / rate else -1
        time = end
        if time < preview:
            path.append((time, n))
    path.append((preview, path[-1][1]))
    return Queue(path, area / duration, busy / duration,
                 arrival / (service - arrival), arrival / service)


SENTENCES = ("the river flows", "the river bends", "the tide flows")


def bigrams(sentences=SENTENCES):
    """Fit unsmoothed next-token probabilities without crossing boundaries."""
    counts = defaultdict(Counter)
    for sentence in sentences:
        tokens = ["<s>", *sentence.split(), "</s>"]
        for word, following in zip(tokens, tokens[1:]):
            counts[word][following] += 1
    model = {}
    for word, row in counts.items():
        total = sum(row.values())
        model[word] = {token: n / total for token, n in row.items()}
    return model


def sentence_probability(sentence, model):
    """Include both boundary transitions and give unseen bigrams zero mass."""
    tokens = ["<s>", *sentence.split(), "</s>"]
    return prod(model.get(a, {}).get(b, 0.0) for a, b in zip(tokens, tokens[1:]))


if __name__ == "__main__":
    market = market_forecast()
    for label in ("september", "december", "stationary"):
        print(label.capitalize(), *(f"{p:.8f}" for p in getattr(market, label)))
    queue = mm1_queue()
    print(f"Mean population {queue.mean_system:.4f} (exact {queue.exact_mean:.4f})")
    print(f"Utilization {queue.utilization:.4f} (exact {queue.exact_utilization:.4f})")
    model = bigrams()
    print(f"P(river | the) = {model['the']['river']:.4f}")
    for sentence in (*SENTENCES, "the tide bends"):
        print(f"P({sentence}) = {sentence_probability(sentence, model):.4f}")
