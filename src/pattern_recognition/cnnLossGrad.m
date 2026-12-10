function [loss, g] = cnnLossGrad(net, X, y)
% CNNLOSSGRAD  Softmax cross-entropy loss and all gradients by back-propagation.
    [scores, c] = cnnForward(net, X);
    B = numel(y);
    scores = scores - max(scores, [], 1);
    P = exp(scores);
    P = P ./ sum(P, 1);
    ind = sub2ind(size(P), y(:)', 1:B);
    loss = -mean(log(P(ind) + 1e-12));

    dS = P;                                   % d loss / d scores = softmax - one-hot
    dS(ind) = dS(ind) - 1;
    dS = dS / B;
    g.fc.W = dS * c.f';
    g.fc.b = sum(dS, 2);
    dP2 = reshape(net.fc.W' * dS, [c.P2size(1:3) B]);
    dZ2 = poolBackward(dP2, c.arg2, size(c.Z2)) .* (c.Z2 > 0);         % pool, then ReLU
    [g.c2.W, g.c2.b, dP1] = convBackward(net.c2, dZ2, c.cols2, true);
    dZ1 = poolBackward(dP1, c.arg1, size(c.Z1)) .* (c.Z1 > 0);
    [g.c1.W, g.c1.b] = convBackward(net.c1, dZ1, c.cols1, false);
end
