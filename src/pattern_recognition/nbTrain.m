function model = nbTrain(X, y, params)
% NBTRAIN  Gaussian naive Bayes: features independent given the class, each
%   one normal with its own class mean and variance. A small variance floor
%   (params.varFloor, in standardized units) avoids division by zero.
%   Neighbouring region means are strongly correlated, which breaks the naive
%   independence assumption. Two optional pre-processing steps fix most of it:
%   params.rowNorm = 1: brightness normalisation of every vector (rowNormalize)
%   params.pca = 1:     rotate onto the principal axes of the training data
%                       (eigenvectors of its covariance), which are uncorrelated.
    model.rowNorm = params.rowNorm;
    model.pca = params.pca;
    if model.rowNorm, X = rowNormalize(X); end
    [model.mu, model.sd] = standardizeFit(X);
    X = (X - model.mu) ./ model.sd;
    if model.pca
        [V, E] = eig(cov(X));
        [e, o] = sort(diag(E), 'descend');
        model.V = V(:, o(e > 1e-9 * e(1)));
        X = X * model.V;
    end
    y = y(:);
    K = max(y);
    d = size(X, 2);
    model.means = zeros(K, d);
    model.vars = zeros(K, d);
    model.logPrior = zeros(1, K);
    for c = 1:K
        Xc = X(y == c, :);
        model.means(c, :) = mean(Xc, 1);
        model.vars(c, :) = var(Xc, 1, 1) + params.varFloor;
        model.logPrior(c) = log(size(Xc, 1) / numel(y));
    end
end
