function pred = mahalPredict(model, X)
% MAHALPREDICT  Assign each sample to the class with the smallest
%   d_c^2 = (x - m_c)' S_c^-1 (x - m_c) = || L_c \ (x - m_c) ||^2.
    if model.rowNorm, X = rowNormalize(X); end
    X = (X - model.mu) ./ model.sd;
    K = size(model.means, 1);
    D = zeros(size(X, 1), K);
    for c = 1:K
        Z = model.L{c} \ (X - model.means(c, :))';
        D(:, c) = sum(Z .^ 2, 1)';
    end
    [~, pred] = min(D, [], 2);
end
