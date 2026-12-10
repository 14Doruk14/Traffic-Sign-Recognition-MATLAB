function Xq = quantizeColumns(X, Q)
    lo = min(X, [], 1);
    hi = max(X, [], 1);
    span = hi - lo;
    span(span == 0) = 1;
    Xq = floor((X - lo) ./ span * Q) + 1;
    Xq(Xq > Q) = Q;
end
