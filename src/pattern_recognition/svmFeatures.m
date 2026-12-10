function Z = svmFeatures(model, X)
% SVMFEATURES  Linear features, or random Fourier features approximating an RBF kernel.
    if model.rbf
        Z = sqrt(2 / size(model.Wrff, 2)) * cos(X * model.Wrff + model.brff);
    else
        Z = X;
    end
end
