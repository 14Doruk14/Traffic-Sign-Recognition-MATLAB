function pred = knnPredict(model, X)
% KNNPREDICT  Accelerated exact k-NN search.
%   Speed-ups compared to a loop over pairs (see knnPredictNaive):
%   1) ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a.b  -> one matrix product per block (BLAS)
%   2) test rows are processed in blocks of 500 to bound memory
%   3) mink finds only the k smallest distances instead of sorting all of them
%   Ties in the vote are broken in favour of the nearer neighbours.
    X = (X - model.mu) ./ model.sd;
    n = size(X, 1);
    pred = zeros(n, 1);
    k = model.k;
    w = 1 + (k:-1:1) * 1e-6;
    for s = 1:500:n
        idx = s:min(s + 499, n);
        D = sum(X(idx, :) .^ 2, 2) + model.sqNorm - 2 * X(idx, :) * model.X';
        [~, nn] = mink(D, k, 2);
        if k == 1
            pred(idx) = model.y(nn);
        else
            labs = reshape(model.y(nn), numel(idx), k);
            votes = zeros(numel(idx), model.K);
            for j = 1:k
                votes = votes + w(j) * (labs(:, j) == 1:model.K);
            end
            [~, pred(idx)] = max(votes, [], 2);
        end
    end
end
