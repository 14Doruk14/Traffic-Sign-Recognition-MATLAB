function [Xtr, Xva, Xte] = methodInput(P, method)
% METHODINPUT  Pick the representation a method needs from the pipeline result:
%   'features' -> selected region means (rows), 'images' -> h x w x N image stack.
    if strcmp(method.input, 'images')
        Xtr = P.imgCNN(:, :, P.trainIdx);
        Xva = P.imgCNN(:, :, P.valIdx);
        Xte = P.imgCNN(:, :, P.testIdx);
    else
        Xtr = P.X(P.trainIdx, :);
        Xva = P.X(P.valIdx, :);
        Xte = P.X(P.testIdx, :);
    end
end
