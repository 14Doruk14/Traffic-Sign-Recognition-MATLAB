function tests = testProject
% TESTPROJECT  Task 10: unit tests for every module + one end-to-end test.
%   Run:  results = runtests('tests')     (from the project folder)
    tests = functiontests(localfunctions);
end

function setupOnce(tc)
    root = fileparts(fileparts(mfilename('fullpath')));
    addpath(genpath(fullfile(root, 'src')));
    tc.TestData.root = root;
end

% ---------------- data analysis ----------------
function testImageEntropy(tc)
    I = uint8([zeros(4, 2), 255 * ones(4, 2)]);           % two equally likely levels
    verifyEqual(tc, imageEntropy(I), 1, 'AbsTol', 1e-12);
    verifyEqual(tc, imageEntropy(uint8(ones(5))), 0, 'AbsTol', 1e-12);
end

function testKneePoint(tc)
    x = 1:5; y = [0 8 9 9.5 9.7];
    verifyEqual(tc, kneePoint(x, y), 2);
end

function testEntropyAnalysisPlateau(tc)
    rng(0);
    imgs = arrayfun(@(~) uint8(255 * rand(32)), 1:5, 'UniformOutput', false)';
    T = entropyAnalysis(imgs, 0.3);
    verifyEqual(tc, T.resList, [4 8 16 32]);
    verifyTrue(tc, all(diff(T.meanEnt) > 0));
    verifyTrue(tc, ismember(T.Rstar, T.resList));
end

function testDynamicRangeOccupancy(tc)
    imgs = {uint8(reshape(0:255, 16, 16))};               % every gray level once
    D = dynamicRange(imgs, 0.5);
    verifyEqual(tc, D.meanOccupancy, ones(1, 8));          % all bins full at every bin size
    verifyEqual(tc, D.Bstar, 256);
    verifyEqual(tc, D.pooledEntropy(1), 8, 'AbsTol', 1e-12);
end

function testExtractFeatures(tc)
    I = [ones(4, 4), 2 * ones(4, 4); 3 * ones(4, 4), 4 * ones(4, 4)];
    F = extractFeatures({I}, 2);
    verifyEqual(tc, F, [1 2 3 4]);                         % row by row, left to right
    F4 = extractFeatures({I}, 4);
    verifyEqual(tc, size(F4), [1 16]);
end

function testSplitDisjointAndStratified(tc)
    y = repelem((1:3)', [50 100 30]);
    [a, b, c] = splitData(y, [0.6 0.2 0.2], 1);
    verifyEmpty(tc, intersect(a, b)); verifyEmpty(tc, intersect(a, c)); verifyEmpty(tc, intersect(b, c));
    verifyEqual(tc, sort([a; b; c]), (1:numel(y))');
    verifyEqual(tc, sum(y(a) == 2), 60);
    [a2, ~, ~] = splitData(y, [0.6 0.2 0.2], 1);
    verifyEqual(tc, a, a2);                                % reproducible
end

function testQuantizeColumns(tc)
    X = [0 10; 5 20; 10 30];
    Q = quantizeColumns(X, 4);
    verifyEqual(tc, min(Q(:)), 1); verifyEqual(tc, max(Q(:)), 4);
end

function testSeparability(tc)
    X = [0 0; 0 0; 1 1; 1 1; 2 2];
    y = [1; 2; 3; 3; 4];                                   % first vector shared by classes 1 and 2
    s = separability(X, y, 3);
    verifyEqual(tc, s.nGroups, 3);
    verifyEqual(tc, s.groupRatio, 2 / 3, 'AbsTol', 1e-12);
    verifyEqual(tc, s.collisions(1).classes, [1 2]);
end

function testRankingFindsInformativeFeature(tc)
    rng(1);
    y = repelem((1:3)', 100);
    F = [randn(300, 1), y + 0.05 * randn(300, 1), randn(300, 1)];   % only feature 2 is useful
    [tr, va] = splitData(y, [0.5 0.5 0], 1);
    R = rankFeatures(F, y, tr, va, 8);
    verifyEqual(tc, R.rank(1), 2);
    verifyEqual(tc, R.rankMI(1), 2);
    S = selectFeatures(F, y, R.rank, tr, va, 0.01, true);
    verifyEqual(tc, S.features, 2);
end

% ---------------- recognition methods ----------------
function testClassifiersOnSeparableData(tc)
    [X, y, Xt, yt] = blobs();
    M = methodRegistry();
    for m = M(strcmp({M.input}, 'features'))
        params = m.defaults;
        if isfield(params, 'rowNorm'), params.rowNorm = 0; end   % image-specific step, off for toy data
        model = m.train(X, y, params);
        acc = mean(m.predict(model, Xt) == yt);
        verifyGreaterThan(tc, acc, 0.95, sprintf('%s accuracy %.3f', m.name, acc));
    end
end

function testKnnAcceleratedMatchesNaive(tc)
    rng(2);
    X = randn(300, 5); y = randi(4, 300, 1); Xt = randn(50, 5);
    model = knnTrain(X, y, struct('k', 1, 'standardize', 0));
    verifyEqual(tc, knnPredict(model, Xt), knnPredictNaive(model, Xt));
end

function testMahalanobisStableWithFewSamples(tc)
    rng(3);
    X = [randn(3, 6); randn(40, 6) + 3];                   % class 1 has fewer samples than dimensions
    y = [ones(3, 1); 2 * ones(40, 1)];
    model = mahalTrain(X, y, struct('shrinkage', 0.5, 'ridge', 1e-3, 'rowNorm', 0));
    verifyTrue(tc, all(isfinite(mahalPredict(model, X))));
end

function testRowNormalize(tc)
    X = [1 2 3; 10 20 30];
    Z = rowNormalize(X);
    verifyEqual(tc, Z(1, :), Z(2, :), 'AbsTol', 1e-12);       % brightness/contrast removed
    verifyEqual(tc, mean(Z, 2), [0; 0], 'AbsTol', 1e-12);
end

function testNaiveBayesPcaHandlesCorrelatedFeatures(tc)
    rng(8);
    y = repelem((1:2)', 200);
    b = randn(400, 1) * 5;                                    % shared "brightness" factor
    X = [b + y, b, b - y] + 0.1 * randn(400, 3);
    p0 = struct('varFloor', 1e-3, 'rowNorm', 0, 'pca', 0);
    p1 = p0; p1.pca = 1;
    acc0 = mean(nbPredict(nbTrain(X, y, p0), X) == y);
    acc1 = mean(nbPredict(nbTrain(X, y, p1), X) == y);
    verifyGreaterThan(tc, acc1, 0.95);
    verifyGreaterThan(tc, acc1, acc0);
end

function testCnnGradient(tc)
    rng(4);
    net = cnnInit(12, 12, 3, 4, 5, 'double');
    X = randn(12, 12, 1, 4); y = [1 3 5 2]';
    [~, g] = cnnLossGrad(net, X, y);
    names = {'c1', 'W'; 'c2', 'W'; 'fc', 'W'; 'c1', 'b'};
    for i = 1:size(names, 1)
        P = net.(names{i, 1}).(names{i, 2});
        G = g.(names{i, 1}).(names{i, 2});
        for j = [1 numel(P)]
            h = 1e-5;
            n1 = net; n1.(names{i, 1}).(names{i, 2})(j) = P(j) + h;
            n2 = net; n2.(names{i, 1}).(names{i, 2})(j) = P(j) - h;
            num = (cnnLossGrad(n1, X, y) - cnnLossGrad(n2, X, y)) / (2 * h);
            verifyEqual(tc, G(j), num, 'RelTol', 1e-4, 'AbsTol', 1e-8);
        end
    end
end

function testCnnLearnsBars(tc)
    rng(5);
    N = 200; X = zeros(16, 16, N); y = zeros(N, 1);
    for n = 1:N
        p = randi([3 14]);
        if mod(n, 2)
            X(:, p, n) = 7; y(n) = 1;                      % vertical bar
        else
            X(p, :, n) = 7; y(n) = 2;                      % horizontal bar
        end
    end
    params = struct('filters1', 4, 'filters2', 4, 'epochs', 15, 'batch', 20, 'learningRate', 5e-3, 'seed', 1);
    model = cnnTrain(X, y, params);
    verifyGreaterThan(tc, mean(cnnPredict(model, X) == y), 0.95);
    verifyLessThan(tc, model.lossHistory(end), model.lossHistory(1));
end

% ---------------- integration ----------------
function testEndToEndSmallDataset(tc)
    % Synthetic image folder (3 classes) -> full pipeline -> every method.
    tmp = tempname; mkdir(tmp);
    tc.addTeardown(@() rmdir(tmp, 's'));
    rng(6);
    for c = 1:3
        d = fullfile(tmp, sprintf('%d', c - 1)); mkdir(d);
        for n = 1:40
            I = uint8(40 * rand(30, 30));
            switch c
                case 1, I(:, 10:20) = 220;                 % vertical band
                case 2, I(10:20, :) = 220;                 % horizontal band
                case 3, I(10:20, 10:20) = 220;             % centre square
            end
            imwrite(I, fullfile(d, sprintf('%05d.png', n)));
        end
    end
    cfg = projectConfig();
    cfg.dataFolder = tmp;
    cfg.resultsDir = tmp;
    cfg.pipelineFile = fullfile(tmp, 'pipeline.mat');
    cfg.recognitionFile = fullfile(tmp, 'recognition.mat');
    cfg.gridSizes = [2 4];
    cfg.cnnRes = 16;
    P = runPipeline(cfg, @(~) []);
    verifyEqual(tc, P.N, 120); verifyEqual(tc, P.K, 3);
    verifyEqual(tc, size(P.X, 1), 120);
    verifyEqual(tc, size(P.imgCNN), [16 16 120]);
    verifyTrue(tc, isfile(cfg.pipelineFile));
    R = runRecognition(P, {}, @(~) []);
    verifyEqual(tc, numel(R), 5);
    verifyGreaterThan(tc, min([R.testAcc]), 0.8);
    verifyTrue(tc, isfile(cfg.recognitionFile));
end

function [X, y, Xt, yt] = blobs()
    rng(7);
    C = [0 0 0; 6 0 0; 0 6 0; 0 0 6];
    y = repelem((1:4)', 80); yt = repelem((1:4)', 30);
    X = C(y, :) + randn(numel(y), 3);
    Xt = C(yt, :) + randn(numel(yt), 3);
end
