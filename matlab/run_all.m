function run_all(makePlots)
%RUN_ALL Run the three report examples and check them against exact results.
% Use run_all(false) for a terminal session or run_all(true) for figures.
if nargin < 1, makePlots = usejava('desktop'); end

fit = mcmc_three_pool_model();
estimate = mean(fit.draws, 1);
assert(isequal(size(fit.draws), [900 3]));
assert(fit.acceptance > 0 && fit.acceptance < 1);
% Regression tolerances use units of posterior SD, not standard errors.
assert(all(abs(estimate - fit.exactMean) < 0.3 * fit.exactSD));
assert(all(abs(std(fit.draws) ./ fit.exactSD - 1) < 0.25));
fprintf('Metropolis acceptance  %.2f%%\n', 100 * fit.acceptance);
fprintf('Posterior means        %9.6f %9.6f %9.6f\n', estimate);
fprintf('Exact means            %9.6f %9.6f %9.6f\n', fit.exactMean);

market = market_forecast();
assert(max(abs(sum(market.transition, 2) - 1)) < 1e-12);
assert(norm(market.september - [0.27 0.19 0.54]) < 1e-12);
assert(norm(market.december - [0.23191168 0.16981504 0.59827328]) < 1e-12);
assert(norm(market.stationary - [7 5 20]/32) < 1e-12);
fprintf('September shares       %9.6f %9.6f %9.6f\n', market.september);
fprintf('December shares        %9.6f %9.6f %9.6f\n', market.december);
fprintf('Stationary shares      %9.6f %9.6f %9.6f\n', market.stationary);

queue = mm1_queue();
assert(all(queue.path(:,2) >= 0) && all(diff(queue.path(:,1)) > 0));
assert(abs(queue.meanSystem - queue.exactMean) < 0.5);
assert(abs(queue.utilization - queue.exactUtilization) < 0.02);
fprintf('Mean population        %.4f (exact %.4f)\n', queue.meanSystem, queue.exactMean);
fprintf('Server utilization     %.4f (exact %.4f)\n', queue.utilization, queue.exactUtilization);

if makePlots
    figure('Name', 'Simulated observations');
    plot(fit.data);
    xlabel('Time step'); ylabel('Value'); legend('Series 1', 'Series 2', 'Series 3');
    figure('Name', 'Metropolis draws and exact posterior densities');
    for j = 1:3
        subplot(3, 1, j);
        histogram(fit.draws(:,j), 'Normalization', 'pdf');
        hold on;
        z = linspace(-4, 4, 200);
        plot(fit.exactMean(j) + z * fit.exactSD(j), ...
            exp(-z.^2 / 2) / (sqrt(2*pi) * fit.exactSD(j)), 'LineWidth', 2);
        xlabel(sprintf('Coefficient %d', j)); ylabel('Density');
    end
    figure('Name', 'M/M/1 sample path');
    stairs(queue.path(:,1), queue.path(:,2));
    xlabel('Time'); ylabel('Customers in system');
end
end
