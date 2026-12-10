function R = rankFeatures(F, y, trainIdx, valIdx, miBins)
% RANKFEATURES  Task 4: how informative is each single feature?
%   Primary score: 1NN validation accuracy using only that feature (trained on
%   the training set). Second score: mutual information I(feature; class) on the
%   training set, with the feature quantized into MIBINS equal-width bins.
    d = size(F, 2);
    R.acc = zeros(1, d);
    for k = 1:d
        R.acc(k) = nn1Accuracy1D(F(trainIdx, k), y(trainIdx), F(valIdx, k), y(valIdx));
    end
    [~, R.rank] = sort(R.acc, 'descend');

    ytr = y(trainIdx);
    Fq = quantizeColumns(F(trainIdx, :), miBins);
    Hy = labelEntropy(ytr);
    R.MI = zeros(1, d);
    for k = 1:d
        Hcond = 0;
        for v = unique(Fq(:, k))'
            S = Fq(:, k) == v;
            Hcond = Hcond + mean(S) * labelEntropy(ytr(S));
        end
        R.MI(k) = Hy - Hcond;
    end
    [~, R.rankMI] = sort(R.MI, 'descend');
    R.spearman = rankAgreement(R.rank, R.rankMI);
end

function acc = nn1Accuracy1D(xtr, ytr, xva, yva)
% 1NN on one feature: sort the training values once, then every validation value
% finds its nearest training value by interpolation (O(n log n) instead of n x m).
% Equal training values vote: the most frequent class at that value wins.
    [u, ~, ic] = unique(xtr);
    lab = accumarray(ic, ytr, [], @mode);
    if numel(u) == 1
        acc = mean(yva == lab(1));
        return;
    end
    j = interp1(u, 1:numel(u), xva, 'nearest', 'extrap');
    acc = mean(lab(j) == yva);
end

function rho = rankAgreement(r1, r2)
    d = numel(r1);
    p1(r1) = 1:d;
    p2(r2) = 1:d;
    rho = 1 - 6 * sum((p1 - p2) .^ 2) / (d * (d ^ 2 - 1));
end
