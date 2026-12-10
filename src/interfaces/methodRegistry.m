function M = methodRegistry()
% METHODREGISTRY  The recognition methods of Task 6, behind one common interface.
%   name      display name
%   input     'features' (selected region means) or 'images' (CNN)
%   train     @(X, y, params) -> model
%   predict   @(model, X) -> predicted class indices
%   defaults  default parameters (shown and editable in the UI)
%   tune      one parameter name and the values tried on the validation set ('' = none)

    M = struct('name', {}, 'input', {}, 'train', {}, 'predict', {}, ...
               'defaults', {}, 'tuneParam', {}, 'tuneValues', {});

    M(end+1) = entry('KNN', 'features', @knnTrain, @knnPredict, ...
        struct('k', 1, 'standardize', 0), 'k', [1 3 5 7 9]);

    M(end+1) = entry('Mahalanobis', 'features', @mahalTrain, @mahalPredict, ...
        struct('shrinkage', 0.25, 'ridge', 1e-3, 'rowNorm', 1), 'shrinkage', [0 0.25 0.5 0.75 1]);

    M(end+1) = entry('Naive Bayes', 'features', @nbTrain, @nbPredict, ...
        struct('varFloor', 1e-3, 'rowNorm', 1, 'pca', 1), '', []);

    M(end+1) = entry('SVM', 'features', @svmTrain, @svmPredict, ...
        struct('lambda', 1e-6, 'rbf', 1, 'rowNorm', 1, 'nFeatures', 1500, 'sigma', 0, ...
               'epochs', 20, 'batch', 128, 'seed', 1), 'lambda', [1e-4 1e-5 1e-6]);

    M(end+1) = entry('CNN', 'images', @cnnTrain, @cnnPredict, ...
        struct('filters1', 8, 'filters2', 16, 'epochs', 8, 'batch', 64, ...
               'learningRate', 2e-3, 'seed', 1), '', []);
end

function e = entry(name, input, trainFn, predictFn, defaults, tuneParam, tuneValues)
    e = struct('name', name, 'input', input, 'train', trainFn, 'predict', predictFn, ...
               'defaults', defaults, 'tuneParam', tuneParam, 'tuneValues', tuneValues);
end
