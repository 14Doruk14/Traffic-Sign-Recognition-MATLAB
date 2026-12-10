function C = confusionMatrix(yTrue, yPred, K)
% CONFUSIONMATRIX  C(i, j) = number of samples of true class i predicted as j.
    C = accumarray([yTrue(:) yPred(:)], 1, [K K]);
end
