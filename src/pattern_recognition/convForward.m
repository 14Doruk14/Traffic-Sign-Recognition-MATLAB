function [Z, cols] = convForward(L, X)
% CONVFORWARD  Valid convolution of a batch X (h x w x c x B) with L.W (f x k*k*c).
    B = size(X, 4);
    Xf = reshape(X, [], B);
    cols = reshape(Xf(L.idx(:), :), size(L.idx, 1), []);      % k*k*c x (positions * B)
    Z = L.W * cols + L.b;                                     % f x (positions * B)
    Z = permute(reshape(Z, size(L.W, 1), L.outSize(1), L.outSize(2), B), [2 3 1 4]);
end
