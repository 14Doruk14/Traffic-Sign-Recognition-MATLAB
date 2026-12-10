function dX = poolBackward(dY, arg, inSize)
% POOLBACKWARD  Route each output gradient back to the input that was the maximum.
    [h2, w2, c, B] = size(dY);
    n = numel(dY);
    M = zeros(4, n, 'like', dY);
    M(sub2ind([4 n], arg(:)', 1:n)) = dY(:)';
    M = permute(reshape(M, 2, 2, h2, w2, c, B), [1 3 2 4 5 6]);
    dX = zeros(inSize(1), inSize(2), c, B, 'like', dY);
    dX(1:2*h2, 1:2*w2, :, :) = reshape(M, 2 * h2, 2 * w2, c, B);
end
