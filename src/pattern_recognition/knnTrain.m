function model = knnTrain(X, y, params)
% KNNTRAIN  k-nearest neighbours: "training" stores the data plus the squared
%   norms of the training rows, which the accelerated search reuses.
    model.k = params.k;
    model.standardize = params.standardize;
    if model.standardize
        [model.mu, model.sd] = standardizeFit(X);
    else
        model.mu = zeros(1, size(X, 2));
        model.sd = ones(1, size(X, 2));
    end
    model.X = (X - model.mu) ./ model.sd;
    model.y = y(:);
    model.K = max(y);
    model.sqNorm = sum(model.X .^ 2, 2)';
end
