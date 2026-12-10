function pred = cnnPredict(model, X)
% CNNPREDICT  Class with the largest score, computed in batches of 500 images.
    [h, w, N] = size(X);
    Xs = single(X) / model.scale - model.mean;
    pred = zeros(N, 1);
    for s = 1:500:N
        idx = s:min(s + 499, N);
        scores = cnnForward(model.net, reshape(Xs(:, :, idx), h, w, 1, []));
        [~, p] = max(scores, [], 1);
        pred(idx) = p';
    end
end
