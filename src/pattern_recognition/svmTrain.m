function model = svmTrain(X, y, params)
% SVMTRAIN  Multi-class SVM, one-vs-rest, trained with Pegasos-style SGD.
%   Each class c gets a weight vector w_c minimising
%       lambda/2 ||w_c||^2 + mean( max(0, 1 - t_i (w_c' z_i + b_c)) ),  t_i = +-1
%   All K problems are updated together in one matrix step per mini-batch.
%   params.rbf = 1: z = random Fourier features, an explicit approximation of the
%   RBF (Gaussian) kernel  z(x) = sqrt(2/D) cos(x W + b),  W ~ N(0, 1/sigma^2).
%   sigma = 0 -> median pairwise distance of a training sample (median heuristic).
    rng(params.seed);
    model.rowNorm = params.rowNorm;            % 1: brightness normalisation first
    if model.rowNorm, X = rowNormalize(X); end
    [model.mu, model.sd] = standardizeFit(X);
    X = (X - model.mu) ./ model.sd;
    y = y(:);
    K = max(y);
    model.rbf = params.rbf;
    if model.rbf
        sigma = params.sigma;
        if sigma <= 0
            s = X(randperm(size(X, 1), min(1000, size(X, 1))), :);
            d2 = sum(s .^ 2, 2) + sum(s .^ 2, 2)' - 2 * (s * s');
            sigma = sqrt(median(d2(d2 > 0)));
        end
        model.sigma = sigma;
        model.Wrff = randn(size(X, 2), params.nFeatures) / sigma;
        model.brff = 2 * pi * rand(1, params.nFeatures);
    end
    Z = svmFeatures(model, X);
    [N, D] = size(Z);
    T = -ones(N, K);
    T(sub2ind([N K], (1:N)', y)) = 1;

    W = zeros(D, K);
    b = zeros(1, K);
    lambda = params.lambda;
    eta0 = 0.5;
    t = 0;
    for ep = 1:params.epochs
        perm = randperm(N);
        for s = 1:params.batch:N
            idx = perm(s:min(s + params.batch - 1, N));
            t = t + 1;
            eta = eta0 / (1 + eta0 * lambda * t);
            Zb = Z(idx, :);
            Tb = T(idx, :);
            G = Tb .* ((Tb .* (Zb * W + b)) < 1);     % hinge sub-gradient (violators only)
            W = (1 - eta * lambda) * W + (eta / numel(idx)) * (Zb' * G);
            b = b + (eta / numel(idx)) * sum(G, 1);
        end
    end
    model.W = W;
    model.b = b;
end
