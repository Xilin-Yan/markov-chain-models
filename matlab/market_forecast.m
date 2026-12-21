function market = market_forecast()
%MARKET_FORECAST Project the August shares from 1,600 household transitions.
% Rows represent August brands, columns represent September brands.
counts = [336 48 96; 32 224 64; 64 32 704];
totals = sum(counts, 2);
P = counts ./ totals;
market.transition = P;
market.august = totals' / sum(totals);
market.september = market.august * P;
market.december = market.august * P^4;

% Replace one redundant balance equation by the normalization constraint.
A = P' - eye(3);
A(3,:) = 1;
market.stationary = (A \ [0; 0; 1])';
end
