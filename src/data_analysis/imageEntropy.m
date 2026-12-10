function H = imageEntropy(I, nLevels)
    if nargin < 2
        nLevels = 256;
    end
    h = accumarray(double(I(:)) + 1, 1, [nLevels 1]);
    p = h / sum(h);
    p = p(p > 0);
    H = -sum(p .* log2(p));
end
