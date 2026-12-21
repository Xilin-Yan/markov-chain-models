# Markov chains and Bayesian inference

How close can a simple Metropolis sampler get to a known posterior? In this experiment, 900 saved draws recover the three analytic means to within **0.003**. A second experiment asks a different question. What can measurements of three interacting pools tell us about the rate of exchange between them?

[Read the final report](docs/final-report.md) · [Read the paper (PDF)](docs/paper.pdf) · [View the paper source](docs/paper.tex)

![Sampled posterior densities in green and exact Gaussian curves in blue](docs/posterior.svg)

The histograms show a seeded Python reconstruction of the report's MATLAB experiment. Each coefficient measures persistence in one independent time series. The coupled model in the paper has six directed transfer rates. The two examples use different data and answer different questions.

## Explore the models

| Question | Implementation | Reference result or check |
|---|---|---|
| Can Metropolis recover a Gaussian posterior? | [MATLAB](matlab/mcmc_three_pool_model.m) · [Python](python/sampler.py) | Sample means of 0.4413, 0.3156 and 0.2121 versus 0.4435, 0.3167 and 0.2129 analytically |
| How well can one transfer rate be estimated if the other five are known? | [Three-pool solver](python/pools.py) | Posterior mean 0.3016 for a simulated rate of 0.3000 |
| Where do market shares settle if switching rates stay fixed? | [MATLAB](matlab/market_forecast.m) · [Python](python/chains.py) | Long-run shares of 21.875%, 15.625% and 62.5% |
| How many customers are in a single-server system? | [MATLAB](matlab/mm1_queue.m) · [Python](python/chains.py) | Time average 5.0492 versus 5 in equilibrium |
| What happens when a word pair never occurs? | [Bigram model](python/chains.py) | A three-sentence example exposes the zero-probability problem |

## Run the examples

Run these commands at the repository root with Python 3.9 or newer. All examples use the standard library and include their own inputs.

```sh
python3 python/sampler.py
python3 python/pools.py
python3 python/chains.py
python3 -m unittest discover -s python -v
```

Run `python3 python/figure.py` to regenerate the density comparison. The [tests](python/test_models.py) cover the posterior calculation, retained states, mass conservation, numerical refinement, forecasts, queue dynamics and sentence boundaries.

For base MATLAB R2018b or newer, start in the repository root and run

```matlab
cd matlab
run_all(true)
```

Use `run_all(false)` for the numerical checks without figures. MATLAB and Python draw different random sequences. Each sampler compares its estimates to an exact posterior calculated on its own observations.

## About the material

The [report](docs/final-report.md) reconstructs the experiments from the original code screenshots and explains the changes to likelihood evaluation, sample storage and queue accounting. The [paper](docs/paper.pdf) is an edited technical adaptation covering continuous-time pool exchange, Bayesian inference and language modeling. The coupled numerical example and the miniature text corpus are new demonstrations. All simulation results shown here come from the accompanying Python code.
