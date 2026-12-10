function [scores, cache] = cnnForward(net, X)
% CNNFORWARD  Forward pass; X is h x w x 1 x B. scores: K x B (before softmax).
    [cache.Z1, cache.cols1] = convForward(net.c1, X);
    A1 = max(cache.Z1, 0);
    [cache.P1, cache.arg1] = poolForward(A1);
    [cache.Z2, cache.cols2] = convForward(net.c2, cache.P1);
    A2 = max(cache.Z2, 0);
    [P2, cache.arg2] = poolForward(A2);
    cache.f = reshape(P2, [], size(X, 4));
    cache.P2size = size(P2);
    scores = net.fc.W * cache.f + net.fc.b;
end
