function X = rowNormalize(X)
% ROWNORMALIZE  Brightness/contrast normalisation of each feature vector:
%   subtract the vector's own mean and divide by its own std.
%   Region means of one image all move together with the lighting; this removes
%   that common factor so the Gaussian models see the shape of the sign instead.
%   With fewer than 3 features the normalised vector carries (almost) no
%   information, so X is returned unchanged.
    if size(X, 2) < 3
        return;
    end
    X = (X - mean(X, 2)) ./ max(std(X, 0, 2), 1e-6);
end
