function fit = mcmc_three_pool_model(seed)
%MCMC_THREE_POOL_MODEL Fit three independent AR(1) series (report section 6).
% The coefficients describe persistence within each series. The coupled
% differential equations in the paper use different parameters.
if nargin < 1, seed = 42; end
previous = rng;
restore = onCleanup(@() rng(previous));
rng(seed, 'twister');

fit.truth = [0.5 0.3 0.2];
data = zeros(100, 3);
data(1,:) = [10 20 30];
for t = 2:size(data, 1)
    data(t,:) = data(t-1,:) .* fit.truth + randn(1, 3);
end
fit.data = data;

% Condition on the first row. Each innovation has unit variance.
x = data(1:end-1,:);
y = data(2:end,:);
priorMean = [0.5 0.5 0.5];
priorSD = 0.1;
logTarget = @(b) -0.5 * (sum((y - x .* b).^2, 'all') + ...
    sum(((b - priorMean) ./ priorSD).^2));

% Gaussian conjugacy gives an independent check on the sampler.
precision = priorSD^(-2) + sum(x.^2, 1);
fit.exactMean = (priorMean / priorSD^2 + sum(x .* y, 1)) ./ precision;
fit.exactSD = 1 ./ sqrt(precision);

iterations = 10000;
burn = 1000;
thin = 10;
draws = zeros((iterations - burn) / thin, 3);
current = priorMean;
logCurrent = logTarget(current);
accepted = 0;
for i = 1:iterations
    proposal = current + 0.1 * randn(1, 3);
    logProposal = logTarget(proposal);
    if log(rand) < logProposal - logCurrent
        current = proposal;
        logCurrent = logProposal;
        accepted = accepted + 1;
    end
    % Rejections contribute repeated states to the posterior sample.
    if i > burn && mod(i - burn, thin) == 0
        draws((i - burn) / thin,:) = current;
    end
end
fit.draws = draws;
fit.acceptance = accepted / iterations;
end
