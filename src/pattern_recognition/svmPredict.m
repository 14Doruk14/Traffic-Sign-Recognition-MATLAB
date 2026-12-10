function pred = svmPredict(model, X)
% SVMPREDICT  One-vs-rest: the class with the largest decision value w_c' z + b_c.
    if model.rowNorm, X = rowNormalize(X); end
    X = (X - model.mu) ./ model.sd;
    pred = zeros(size(X, 1), 1);
    for s = 1:5000:size(X, 1)
        idx = s:min(s + 4999, size(X, 1));
        [~, pred(idx)] = max(svmFeatures(model, X(idx, :)) * model.W + model.b, [], 2);
    end
end
