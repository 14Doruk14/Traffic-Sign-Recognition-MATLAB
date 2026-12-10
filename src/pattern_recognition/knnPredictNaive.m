function pred = knnPredictNaive(model, X)
% KNNPREDICTNAIVE  Reference 1-NN with explicit loops (used to measure the speed-up).
    X = (X - model.mu) ./ model.sd;
    pred = zeros(size(X, 1), 1);
    for i = 1:size(X, 1)
        best = inf;
        for j = 1:size(model.X, 1)
            d = sum((X(i, :) - model.X(j, :)) .^ 2);
            if d < best
                best = d;
                pred(i) = model.y(j);
            end
        end
    end
end
