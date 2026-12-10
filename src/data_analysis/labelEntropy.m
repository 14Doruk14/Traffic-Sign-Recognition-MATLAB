function H = labelEntropy(y)
    [~, ~, idx] = unique(y);
    p = accumarray(idx, 1) / numel(y);
    H = -sum(p .* log2(p));
end
