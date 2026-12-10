function [Y, arg] = poolForward(X)
% POOLFORWARD  2x2 max-pooling with stride 2 (an odd last row/column is dropped).
%   arg remembers which of the 4 inputs was the maximum, for back-propagation.
    [h, w, c, B] = size(X);
    h2 = floor(h / 2); w2 = floor(w / 2);
    Xr = reshape(X(1:2*h2, 1:2*w2, :, :), 2, h2, 2, w2, c, B);
    Xr = reshape(permute(Xr, [1 3 2 4 5 6]), 4, []);
    [Y, arg] = max(Xr, [], 1);
    Y = reshape(Y, h2, w2, c, B);
end
