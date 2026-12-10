function cfg = projectConfig()
% PROJECTCONFIG  Shared settings and the interface contract used by every module.
%
% Interface contract (all modules follow it):
%   images      N x 1 cell, each a 2-D grayscale matrix (double, gray levels)
%   y           N x 1 class index 1..K, aligned with images / feature rows
%   classNames  K x 1 cell of folder names (GTSRB class number as text)
%   X           N x d feature matrix, row n belongs to y(n)
%   splits      trainIdx / valIdx / testIdx: disjoint index vectors into 1..N
%   model = method.train(Xtrain, ytrain, params)
%   pred  = method.predict(model, X)        (N x 1 class indices)
%   result struct from runMethod: name, params, valAcc, testAcc, trainTime,
%           predTime, predTest, confusion (K x K, rows = true class)
%
% Thresholds below are fixed BEFORE looking at the results.

    cfg.root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    cfg.dataFolder = fullfile(cfg.root, 'GTSRB', 'Final_Training', 'Images');
    cfg.resultsDir = fullfile(cfg.root, 'results');
    cfg.pipelineFile = fullfile(cfg.resultsDir, 'pipeline.mat');
    cfg.recognitionFile = fullfile(cfg.resultsDir, 'recognition.mat');

    cfg.seed = 1;
    cfg.splitRatios = [0.6 0.2 0.2];   % train / validation / test (test is only used at the end)

    % Task 1: first resolution whose next doubling adds less than this many bits of mean entropy
    cfg.entropyTol = 0.3;
    % Task 2: finest quantization whose bins are, on average, at least this full in one image
    cfg.minOccupancy = 0.5;
    % Task 4: number of bins used for the mutual-information ranking (second measure)
    cfg.miBins = 16;
    % Task 5: allowed validation-accuracy drop of the selected subset vs. all features
    cfg.allowedDrop = 0.01;
    cfg.forwardSelection = true;       % also run greedy forward selection for comparison
    % Task 7: quantization levels used to decide when two feature vectors are "equal"
    cfg.sepLevels = [2 4 8 16 32];
    % Task 8: grids to try, and the validation accuracy the selected subset must reach
    cfg.gridSizes = [4 5 6];
    cfg.targetValAcc = 0.88;
    % Task 6: image size fed to the CNN (region means are too small for convolution)
    cfg.cnnRes = 32;
end
