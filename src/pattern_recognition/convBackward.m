function [dW, db, dX] = convBackward(L, dZ, cols, needDX)
% CONVBACKWARD  Gradients of a convolution layer.
%   dZ: ho x wo x f x B gradient of the layer output.
%   dW = dZ * cols',  db = sum of dZ,  dX = scatter(W' * dZ)  (only if needDX).
    f = size(L.W, 1);
    B = size(dZ, 4);
    dZm = reshape(permute(dZ, [3 1 2 4]), f, []);
    dW = dZm * cols';
    db = sum(dZm, 2);
    dX = [];
    if needDX
        dcols = L.W' * dZm;
        dX = L.S * double(reshape(dcols, [], B));
        dX = reshape(cast(dX, 'like', dZ), L.inSize(1), L.inSize(2), L.inSize(3), B);
    end
end
