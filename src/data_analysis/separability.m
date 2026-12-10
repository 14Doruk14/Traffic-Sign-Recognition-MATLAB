function s = separability(X, y, Q)
% SEPARABILITY  Task 7: how often do different classes share the same feature vector?
%   Equality rule: every feature is quantized into Q equal-width bins over its
%   range (quantizeColumns); two vectors are "equal" when all their bins match.
%   groupRatio  = distinct vectors containing one class / all distinct vectors
%   sampleRatio = samples whose vector belongs to a single-class group / all samples
%   collisions  = the largest cross-class groups (size, classes involved)
%   This is an indicator of overlap, not a guaranteed accuracy.
    y = y(:);
    Xq = quantizeColumns(X, Q);
    [~, ~, g] = unique(Xq, 'rows');
    pairs = unique([g y], 'rows');
    classesPerGroup = accumarray(pairs(:, 1), 1);
    groupSize = accumarray(g, 1);
    s.Q = Q;
    s.nGroups = numel(classesPerGroup);
    s.groupRatio = mean(classesPerGroup == 1);
    s.sampleRatio = mean(classesPerGroup(g) == 1);
    mixed = find(classesPerGroup > 1);
    [~, order] = sort(groupSize(mixed), 'descend');
    mixed = mixed(order(1:min(5, numel(order))));
    s.collisions = struct('size', {}, 'classes', {});
    for j = 1:numel(mixed)
        s.collisions(j).size = groupSize(mixed(j));
        s.collisions(j).classes = unique(y(g == mixed(j)))';
    end
end
