function model = mahalTrain(X, y, params)
% MAHALTRAIN  Minimum-Mahalanobis-distance classifier with stable covariances.
%   Each class covariance is shrunk towards the pooled covariance:
%       S_c = (1 - a) * C_c + a * C_pooled + r * mean(diag) * I
%   a = params.shrinkage (0: own covariance, 1: shared covariance), r = params.ridge.
%   This keeps S_c well conditioned for small classes. A Cholesky factor of
%   every S_c is stored so prediction never inverts a matrix.
%   params.rowNorm = 1: brightness normalisation of every vector first (rowNormalize).
    model.rowNorm = params.rowNorm;
    if model.rowNorm, X = rowNormalize(X); end
    [model.mu, model.sd] = standardizeFit(X);
    X = (X - model.mu) ./ model.sd;
    y = y(:);
    K = max(y);
    d = size(X, 2);
    model.means = zeros(K, d);
    covs = cell(K, 1);
    pooled = zeros(d);
    for c = 1:K
        Xc = X(y == c, :);
        model.means(c, :) = mean(Xc, 1);
        Xc0 = Xc - model.means(c, :);
        covs{c} = (Xc0' * Xc0) / max(size(Xc, 1) - 1, 1);
        pooled = pooled + Xc0' * Xc0;
    end
    pooled = pooled / (numel(y) - K);
    a = params.shrinkage;
    model.L = cell(K, 1);
    for c = 1:K
        S = (1 - a) * covs{c} + a * pooled;
        S = (S + S') / 2 + (params.ridge * mean(diag(S)) + 1e-8) * eye(d);
        model.L{c} = chol(S, 'lower');
    end
end
