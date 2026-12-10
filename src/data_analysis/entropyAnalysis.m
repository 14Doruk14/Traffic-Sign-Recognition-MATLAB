function T = entropyAnalysis(images, tol)
% ENTROPYANALYSIS  Task 1: mean image entropy at doubling resolutions.
%   Every image is resized to R x R for R = 4, 8, 16, ... up to the median image
%   size (images have different original sizes, so all are mapped to a square).
%   Selected resolution Rstar: first R whose next doubling adds less than TOL bits
%   of mean entropy (the plateau). The knee point is reported as a second view.
    N = numel(images);
    sizes = cellfun(@(I) min(size(I, 1), size(I, 2)), images);
    maxRes = max(8, 2 ^ floor(log2(median(sizes))));
    T.resList = 2 .^ (2:log2(maxRes));
    T.meanEnt = zeros(size(T.resList));
    for i = 1:numel(T.resList)
        r = T.resList(i);
        e = zeros(N, 1);
        for n = 1:N
            e(n) = imageEntropy(imresize(images{n}, [r r]));
        end
        T.meanEnt(i) = mean(e);
    end
    T.gain = diff(T.meanEnt);
    T.tol = tol;
    k = find(T.gain < tol, 1);
    if isempty(k)
        k = numel(T.resList);
    end
    T.Rstar = T.resList(k);
    T.Rknee = T.resList(kneePoint(log2(T.resList), T.meanEnt));
    T.originalSizes = sizes;
end
