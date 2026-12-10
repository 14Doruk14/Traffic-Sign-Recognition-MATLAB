function D = dynamicRange(images, minOccupancy)
% DYNAMICRANGE  Task 2: histograms of the Task-1 images at different bin counts.
%   Bin size w = 1, 2, 4, ... 128 gray levels per bin -> B = 256/w bins.
%   For every image: fraction of occupied bins and histogram entropy; plus the
%   pooled histogram of all pixels. Bins that stay empty in a typical image carry
%   no information, so the selected level count is the finest B whose mean
%   per-image occupancy is at least MINOCCUPANCY.
%   Intensity mapping: new level = floor(old / wStar), i.e. 0 .. Bstar-1.
    N = numel(images);
    D.wList = 2 .^ (0:7);
    D.binCounts = 256 ./ D.wList;
    nW = numel(D.wList);
    D.meanOccupancy = zeros(1, nW);
    D.meanImageEntropy = zeros(1, nW);
    D.pooledEntropy = zeros(1, nW);
    D.pooledFilled = false(1, nW);
    pixels = cell2mat(cellfun(@(I) double(I(:)), images, 'UniformOutput', false));
    for i = 1:nW
        w = D.wList(i);
        B = D.binCounts(i);
        occ = zeros(N, 1);
        ent = zeros(N, 1);
        for n = 1:N
            h = accumarray(floor(double(images{n}(:)) / w) + 1, 1, [B 1]);
            occ(n) = mean(h > 0);
            p = h(h > 0) / sum(h);
            ent(n) = -sum(p .* log2(p));
        end
        D.meanOccupancy(i) = mean(occ);
        D.meanImageEntropy(i) = mean(ent);
        h = accumarray(floor(pixels / w) + 1, 1, [B 1]);
        D.pooledFilled(i) = all(h > 0);
        p = h(h > 0) / sum(h);
        D.pooledEntropy(i) = -sum(p .* log2(p));
    end
    D.minOccupancy = minOccupancy;
    k = find(D.meanOccupancy >= minOccupancy, 1);
    if isempty(k)
        k = nW;
    end
    D.wStar = D.wList(k);
    D.Bstar = D.binCounts(k);
end
