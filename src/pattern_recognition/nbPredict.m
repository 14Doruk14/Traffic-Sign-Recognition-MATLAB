function pred = nbPredict(model, X)
% NBPREDICT  argmax_c  log P(c) + sum_j log N(x_j; mean_cj, var_cj)
    if model.rowNorm, X = rowNormalize(X); end
    X = (X - model.mu) ./ model.sd;
    if model.pca, X = X * model.V; end
    K = size(model.means, 1);
    L = zeros(size(X, 1), K);
    for c = 1:K
        v = model.vars(c, :);
        L(:, c) = model.logPrior(c) - 0.5 * sum(log(2 * pi * v)) ...
                  - 0.5 * sum((X - model.means(c, :)) .^ 2 ./ v, 2);
    end
    [~, pred] = max(L, [], 2);
end
