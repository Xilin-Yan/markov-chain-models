function queue = mm1_queue(seed)
%MM1_QUEUE Simulate an initially empty M/M/1 system in continuous time.
% The population includes the customer in service, if any.
if nargin < 1, seed = 43; end
previous = rng;
restore = onCleanup(@() rng(previous));
rng(seed, 'twister');

lambda = 5;
mu = 6;
preview = 100;
warmup = 1000;
duration = 100000;
stop = warmup + duration;
time = 0;
n = 0;
path = [time n];
area = 0;
busy = 0;
while time < stop
    % Arrivals and departures compete only while the server is busy.
    rate = lambda + mu * (n > 0);
    next = min(stop, time - log(rand) / rate);
    % Weight by the holding time inside the measurement window.
    dt = max(0, next - max(time, warmup));
    area = area + dt * n;
    busy = busy + dt * (n > 0);
    if next == stop, break; end
    if rand < lambda / rate
        n = n + 1;
    else
        n = n - 1;
    end
    time = next;
    if time < preview
        path(end+1,:) = [time n]; %#ok<AGROW>
    end
end
queue.path = [path; preview path(end,2)];
queue.meanSystem = area / duration;
queue.utilization = busy / duration;
queue.exactMean = lambda / (mu - lambda);
queue.exactUtilization = lambda / mu;
end
