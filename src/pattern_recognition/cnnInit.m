function net = cnnInit(h, w, f1, f2, K, precision)
% CNNINIT  Build the network used in Task 6:
%   input h x w x 1
%   conv 3x3 (f1 filters) -> ReLU -> max-pool 2x2
%   conv 3x3 (f2 filters) -> ReLU -> max-pool 2x2
%   fully connected -> K class scores -> softmax
%   Weights: He initialisation  N(0, 2 / fan_in), biases 0.
    if nargin < 6
        precision = 'single';
    end
    k = 3;
    net.c1 = convLayer(h, w, 1, f1, k, precision);
    h1 = floor(net.c1.outSize(1) / 2); w1 = floor(net.c1.outSize(2) / 2);
    net.c2 = convLayer(h1, w1, f1, f2, k, precision);
    h2 = floor(net.c2.outSize(1) / 2); w2 = floor(net.c2.outSize(2) / 2);
    nFlat = h2 * w2 * f2;
    net.fc.W = randn(K, nFlat, precision) * sqrt(2 / nFlat);
    net.fc.b = zeros(K, 1, precision);
    net.shapes = struct('input', [h w 1], 'conv1', [net.c1.outSize f1], 'pool1', [h1 w1 f1], ...
                        'conv2', [net.c2.outSize f2], 'pool2', [h2 w2 f2], 'fc', [nFlat K]);
end

function L = convLayer(h, w, c, f, k, precision)
    [L.idx, L.S] = im2colIndex(h, w, c, k);
    L.inSize = [h w c];
    L.outSize = [h - k + 1, w - k + 1];
    L.W = randn(f, k * k * c, precision) * sqrt(2 / (k * k * c));
    L.b = zeros(f, 1, precision);
end
