function model = cnnTrain(X, y, params)
% CNNTRAIN  Train the CNN with mini-batch back-propagation and the Adam optimiser.
%   X: h x w x N images (gray levels), y: N x 1 labels 1..K.
%   Inputs are scaled to [0, 1] and centred with the training mean.
    rng(params.seed);
    [h, w, N] = size(X);
    K = max(y);
    model.scale = max(1, double(max(X(:))));
    Xs = single(X) / model.scale;
    model.mean = mean(Xs(:));
    Xs = Xs - model.mean;
    net = cnnInit(h, w, params.filters1, params.filters2, K, 'single');

    names = {'c1', 'W'; 'c1', 'b'; 'c2', 'W'; 'c2', 'b'; 'fc', 'W'; 'fc', 'b'};
    m = cell(size(names, 1), 1); v = m;
    for i = 1:size(names, 1)
        m{i} = zeros(size(net.(names{i, 1}).(names{i, 2})), 'single');
        v{i} = m{i};
    end
    beta1 = 0.9; beta2 = 0.999; epsAdam = 1e-8; t = 0;
    model.lossHistory = zeros(1, params.epochs);
    for ep = 1:params.epochs
        perm = randperm(N);
        total = 0; nb = 0;
        for s = 1:params.batch:N
            idx = perm(s:min(s + params.batch - 1, N));
            [loss, g] = cnnLossGrad(net, reshape(Xs(:, :, idx), h, w, 1, []), y(idx));
            t = t + 1;
            for i = 1:size(names, 1)
                gi = g.(names{i, 1}).(names{i, 2});
                m{i} = beta1 * m{i} + (1 - beta1) * gi;
                v{i} = beta2 * v{i} + (1 - beta2) * gi .^ 2;
                step = params.learningRate * (m{i} / (1 - beta1 ^ t)) ./ (sqrt(v{i} / (1 - beta2 ^ t)) + epsAdam);
                net.(names{i, 1}).(names{i, 2}) = net.(names{i, 1}).(names{i, 2}) - step;
            end
            total = total + loss; nb = nb + 1;
        end
        model.lossHistory(ep) = total / nb;
        if isfield(params, 'verbose') && params.verbose
            fprintf('  CNN epoch %d/%d  loss %.4f\n', ep, params.epochs, model.lossHistory(ep));
        end
    end
    model.net = net;
end
