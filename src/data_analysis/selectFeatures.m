function S = selectFeatures(F, y, rank, trainIdx, valIdx, allowedDrop, doForward)
% SELECTFEATURES  Task 5: smallest set of top-ranked features close to the baseline.
%   Baseline = 1NN validation accuracy with all features. For k = 1..d the top-k
%   features of the Task-4 ranking are evaluated; the selected subset is the
%   smallest k whose accuracy is within ALLOWEDDROP of the baseline.
%   The test set is not used here. Optional greedy forward selection is run for
%   comparison (adds the feature that helps most, until the same goal is met).
    Xtr = F(trainIdx, :); ytr = y(trainIdx);
    Xva = F(valIdx, :);   yva = y(valIdx);
    d = size(F, 2);

    S.baseline = nn1Accuracy(Xtr, ytr, Xva, yva);
    S.goal = S.baseline - allowedDrop;
    S.curve = zeros(1, d);
    for k = 1:d
        cols = rank(1:k);
        S.curve(k) = nn1Accuracy(Xtr(:, cols), ytr, Xva(:, cols), yva);
    end
    S.k = find(S.curve >= S.goal, 1);
    if isempty(S.k)
        [~, S.k] = max(S.curve);
    end
    S.features = rank(1:S.k);
    S.acc = S.curve(S.k);

    S.forwardSet = [];
    S.forwardAcc = [];
    if ~doForward
        return;
    end
    remaining = 1:d;
    while ~isempty(remaining)
        best = -1; bestF = 0;
        for f = remaining
            cols = [S.forwardSet f];
            a = nn1Accuracy(Xtr(:, cols), ytr, Xva(:, cols), yva);
            if a > best
                best = a; bestF = f;
            end
        end
        S.forwardSet(end+1) = bestF;
        S.forwardAcc(end+1) = best;
        remaining(remaining == bestF) = [];
        if best >= S.goal
            break;
        end
    end
end
