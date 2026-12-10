function [trainIdx, valIdx, testIdx] = splitData(y, ratios, seed)
% SPLITDATA  Stratified train / validation / test split.
%   Each class is shuffled with a fixed seed and cut by RATIOS (e.g. [0.6 0.2 0.2]),
%   so every class keeps the same proportion in all three sets.
    rng(seed);
    y = y(:);
    trainIdx = []; valIdx = []; testIdx = [];
    for c = unique(y)'
        idx = find(y == c);
        idx = idx(randperm(numel(idx)));
        nTr = round(ratios(1) * numel(idx));
        nVa = round(ratios(2) * numel(idx));
        trainIdx = [trainIdx; idx(1:nTr)];                %#ok<AGROW>
        valIdx = [valIdx; idx(nTr+1:nTr+nVa)];            %#ok<AGROW>
        testIdx = [testIdx; idx(nTr+nVa+1:end)];          %#ok<AGROW>
    end
    trainIdx = sort(trainIdx); valIdx = sort(valIdx); testIdx = sort(testIdx);
end
