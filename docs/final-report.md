# From a Markov chain to a posterior distribution

[Project overview](../README.md) · [Companion paper](paper.pdf) · [MATLAB examples](../matlab) · [Python examples](../python)

A sequence of measurements and a sequence of Monte Carlo draws can both be Markov chains. They run on different clocks. In the experiment below, the first clock advances through 100 observations. The second advances through 10,000 proposed coefficient vectors for those same observations.

The central check is simple. The model has an exact posterior. How closely does a random-walk Metropolis sampler recover it?

## 1. What the chain converges to

For a time-homogeneous chain, the current state determines the conditional distribution of the next state. With discrete states, a row of $P$ gives these probabilities. A row vector of initial probabilities $p_0$ evolves as $p_n=p_0P^n$. A stationary distribution satisfies $\pi P=\pi$.

A state is **recurrent** if a chain starting there returns with probability one. It is **positive recurrent** if the expected return time is finite. Two states communicate if each can be reached from the other. A chain is **irreducible** when every pair communicates. The period of a state is the greatest common divisor of its possible positive return times.

For a finite irreducible chain, there is a unique stationary distribution. For convergence to it from every starting state, aperiodicity matters too. A chain that alternates deterministically between two states has stationary distribution $(1/2,1/2)$, yet its position oscillates forever from a fixed start. For an irreducible positive recurrent countable chain, the stationary mass at state $j$ is $1/\mathbb E_j[T_j^+]$, the reciprocal of its mean first return time.

Monte Carlo integration estimates an expectation by averaging function values over draws. MCMC constructs a transition rule whose invariant distribution is the desired target. Consecutive draws can be correlated, so 900 saved states need not carry the information of 900 independent observations.

## 2. Two different three-variable models

The report develops a model of transfers among three pools. Let $C_i$ denote the amount in pool $i$, $u_i$ an external input, and $k_{ij}$ the rate from $i$ to $j$. The governing equations are

$$
\begin{aligned}
\dot C_1 &= u_1-(k_{12}+k_{13})C_1+k_{21}C_2+k_{31}C_3,\\
\dot C_2 &= u_2+k_{12}C_1-(k_{21}+k_{23})C_2+k_{32}C_3,\\
\dot C_3 &= u_3+k_{13}C_1+k_{23}C_2-(k_{31}+k_{32})C_3.
\end{aligned}
$$

Adding the three rows cancels every internal transfer. With zero inputs total mass must remain constant. This gives a direct test of the [coupled solver](../python/pools.py).

The MATLAB experiment in section 6 of the original report uses a different transition. Each series has its own persistence coefficient and independent noise. A value in one series never enters the update of another. These series may become negative, and their sum varies over time. Treating the three fitted coefficients as physical transfer rates would therefore be misleading.

| Feature | Report simulation | Coupled extension |
|---|---|---|
| State | Three independent AR(1) series | Three interacting pool amounts |
| Noise | Innovations at every transition | Measurement noise on a deterministic trajectory |
| Unknowns | Three persistence coefficients | One transfer rate, five held fixed |
| Inference | Random-walk Metropolis | One-dimensional posterior grid |
| Reference check | Conjugate Gaussian posterior | Mass balance and numerical refinement |

## 3. Reconstructing the sampling experiment

[MATLAB sampler](../matlab/mcmc_three_pool_model.m) · [Python sampler](../python/sampler.py)

The simulation starts at $x_0=(10,20,30)$ and generates 99 transitions. For series $j$,

$$
x_{t,j}=\beta_j x_{t-1,j}+\epsilon_{t,j},\qquad
\epsilon_{t,j}\sim\mathcal N(0,1),\qquad
\beta_j\sim\mathcal N(0.5,0.1^2).
$$

The generating coefficients are $(0.5,0.3,0.2)$. The analysis conditions on the initial row. Independent Gaussian innovations give the following log posterior, up to a constant.

$$
\ell(\beta)=-\frac12\sum_{j=1}^{3}\left[
\sum_{t=1}^{99}(x_{t,j}-\beta_jx_{t-1,j})^2+
\frac{(\beta_j-0.5)^2}{0.1^2}\right].
$$

Starting at the prior mean, propose $\beta'=\beta+0.1z$ with $z\sim\mathcal N(0,I_3)$. Symmetry cancels the proposal densities. Accept when $\log U<\ell(\beta')-\ell(\beta)$ for $U$ uniform on $(0,1)$. On rejection the current state is repeated. After 1,000 warm-up steps, saving every tenth state through step 10,000 leaves 900 rows. This schedule follows the original experiment.

### Independent calculation

Completing the square produces a Gaussian posterior for each coefficient. With prior mean $m_0$ and prior standard deviation $s_0$, its variance and mean are

$$
v_j=\left(s_0^{-2}+\sum_{t=1}^{99}x_{t-1,j}^2\right)^{-1},
\qquad
m_j=v_j\left(m_0s_0^{-2}+\sum_{t=1}^{99}x_{t-1,j}x_{t,j}\right).
$$

The Python implementation scores the raw residuals at every proposal and computes these moments separately. This makes the exact calculation useful for detecting indexing mistakes.

### Results from the reconstructed experiment

The following values come from a fresh Python run with data seed 42 and sampler seed 43. The original screenshots did not specify a seed. MATLAB uses its own random number generator and checks its own simulated data against the same formulas.

| Series | Generating value | Sample mean | Exact mean | Sample SD | Exact SD | Central 95% of draws |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0.5000 | 0.4413 | 0.4435 | 0.0556 | 0.0563 | 0.3333–0.5438 |
| 2 | 0.3000 | 0.3156 | 0.3167 | 0.0387 | 0.0396 | 0.2382–0.3909 |
| 3 | 0.2000 | 0.2121 | 0.2129 | 0.0290 | 0.0294 | 0.1568–0.2679 |

![Metropolis histograms over the three conditional Gaussian densities](posterior.svg)

Series 1 illustrates two different sources of error. Its sampled mean is about 0.0022 below the exact conditional mean. The exact mean is itself about 0.0565 below the generating coefficient. Longer sampling can reduce the first discrepancy. It cannot change the observations used to compute the second.

The chain accepted 11.09% of joint proposals. The shared proposal scale of 0.1 is large relative to the third posterior SD of 0.0294. A longer study could rescale each coordinate, run several dispersed chains, and report effective sample sizes and split R-hat. Agreement of moments on one synthetic data set is a narrow implementation check.

## 4. An illustrative transfer-rate calculation

The [coupled example](../python/pools.py) adds an experiment for the equations in section 2. It starts at $(60,25,15)$, sets all inputs to zero and uses rates $(0.30,0.08,0.04,0.02,0.12,0.03)$ in the order $(12,21,13,31,23,32)$. All quantities are synthetic.

Twenty measurements per pool are spaced half a time unit apart, each with independent Gaussian measurement SD 1.5. The data generator uses seed 44 and 16 fourth-order Runge–Kutta steps per interval. The fitting routine uses four steps per interval and integrates over 800 equally spaced cells under a uniform prior on $[0,0.8]$ for $k_{12}$.

The posterior mean is **0.3016**, with an equal-tail 95% credible interval of **[0.2925, 0.3115]**. This narrow range assumes known initial amounts, known noise, and five fixed rates. It tells us little about how precisely all six rates could be recovered together. Observing only total mass would provide no information about any internal transfer in this closed system.

## 5. Forecasting from observed transitions

[MATLAB forecast](../matlab/market_forecast.m) · [Python forecast](../python/chains.py)

In the report's switching example, 1,600 households buy from three brands. Rows denote the August brand and columns the September brand. Divide each row of the count matrix by its total.

$$
N=\begin{pmatrix}336&48&96\\32&224&64\\64&32&704\end{pmatrix},
\qquad
P=\begin{pmatrix}0.70&0.10&0.20\\0.10&0.70&0.20\\0.08&0.04&0.88\end{pmatrix}.
$$

| Horizon | Calculation | Brand A | Brand B | Brand C |
|---|---|---:|---:|---:|
| August | Initial shares | 30.00% | 20.00% | 50.00% |
| September | $p_0P$ | 27.00% | 19.00% | 54.00% |
| December | $p_0P^4$ | 23.19% | 16.98% | 59.83% |
| Long run | $\pi P=\pi$ | 21.875% | 15.625% | 62.500% |

Brand C retains 88% of its customers while each other brand retains 70%. Its share rises to $20/32$ in the stationary distribution $(7,5,20)/32$. That forecast assumes switching probabilities remain unchanged. Only the first transition is observed.

## 6. A continuous-time queue

[MATLAB queue](../matlab/mm1_queue.m) · [Python queue](../python/chains.py)

Let $N(t)$ count everyone in an M/M/1 system, including the customer in service. Arrivals occur at rate $\lambda=5$. A single busy server completes service at rate $\mu=6$. When empty, the next event must be an arrival. When occupied, the waiting time to the next event is exponential with rate 11, and the next event is an arrival with probability $5/11$.

Local balance gives $\lambda\pi_n=\mu\pi_{n+1}$. The geometric probabilities $\pi_n=(1-\rho)\rho^n$ sum to one when $\rho=\lambda/\mu<1$. Here the mean population is $L=\rho/(1-\rho)=5$, the mean waiting line length is $L_q=L-\rho=25/6$, and the mean total time is $W=L/\lambda=1$.

The simulator starts empty and keeps the first 100 time units for plotting. It then measures the interval from time 1,000 through 101,000. Each population is weighted by its holding time. The Python run with seed 43 gives a mean population of **5.0492** and a busy fraction of **0.8334**, compared with exact values **5** and **0.8333**.

## 7. Changes to the original implementation

| Issue in the screenshots | Treatment in this repository |
|---|---|
| Adding a column proposal to a row parameter vector can create a 3-by-3 array. | Propose a single three-component vector. |
| Passing one row to a likelihood loop that begins at row two skips every residual. | Score all 99 adjacent pairs in log space. |
| Each step overwrote the sample buffer. | Store each scheduled state, including repeated states after rejections. |
| Separate plot calls replaced earlier traces. | Plot all three columns together and compare histograms with exact densities. |
| The queue used elapsed time since the last arrival at each tick and counted the in-service customer twice. | Simulate exponential holding times and track one population variable. |

The manuscript and presentation provide context for the three-pool equations. The [companion paper](paper.pdf) also develops the language-model example. The numerical tables above come from the reconstructed code. No observations from an external data set are required.
