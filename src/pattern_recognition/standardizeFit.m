function [mu, sd] = standardizeFit(X)
% STANDARDIZEFIT  Per-feature mean and std of the training data (std 0 -> 1).
    mu = mean(X, 1);
    sd = std(X, 0, 1);
    sd(sd == 0) = 1;
end
