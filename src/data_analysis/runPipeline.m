function P = runPipeline(cfg, progress)
% RUNPIPELINE  Tasks 1-5, 7 and 8: from image folder to the final feature vector.
%   P = runPipeline(cfg)            uses projectConfig settings, prints progress
%   P = runPipeline(cfg, @(msg)..)  progress callback (used by the UI)
%   The result is also saved to cfg.pipelineFile.
    if nargin < 2
        progress = @(msg) fprintf('%s\n', msg);
    end

    progress('Loading images ...');
    [raw, y, classNames, files] = loadImages(cfg.dataFolder);
    if isempty(raw)
        error(['No images found in:\n  %s\nPut the GTSRB training images there ' ...
               '(sub-folders per class with .ppm/.png files).'], cfg.dataFolder);
    end
    P.cfg = cfg;
    P.y = y;
    P.classNames = classNames;
    P.files = files;
    P.N = numel(raw);
    P.K = numel(classNames);
    progress(sprintf('%d images, %d classes', P.N, P.K));
    [P.trainIdx, P.valIdx, P.testIdx] = splitData(y, cfg.splitRatios, cfg.seed);

    % ---- Task 1: resolution
    progress('Task 1: entropy vs resolution ...');
    P.task1 = entropyAnalysis(raw, cfg.entropyTol);
    R = P.task1.Rstar;
    resized = cellfun(@(I) imresize(I, [R R]), raw, 'UniformOutput', false);
    progress(sprintf('Task 1: selected resolution %d x %d (knee point %d x %d)', R, R, P.task1.Rknee, P.task1.Rknee));

    % ---- Task 2: dynamic range
    progress('Task 2: histogram / dynamic range ...');
    P.task2 = dynamicRange(resized, cfg.minOccupancy);
    images = quantizeImages(resized, P.task2.wStar);
    progress(sprintf('Task 2: bin size %d -> %d gray levels', P.task2.wStar, P.task2.Bstar));

    % ---- Tasks 3, 4, 5, 7 for every grid (Task 8 chooses among them)
    grids = struct([]);
    for g = 1:numel(cfg.gridSizes)
        G = cfg.gridSizes(g);
        F = extractFeatures(images, G);
        progress(sprintf('Grid %dx%d: %d features, ranking ...', G, G, size(F, 2)));
        rk = rankFeatures(F, y, P.trainIdx, P.valIdx, cfg.miBins);
        progress(sprintf('Grid %dx%d: selecting features ...', G, G));
        sel = selectFeatures(F, y, rk.rank, P.trainIdx, P.valIdx, cfg.allowedDrop, cfg.forwardSelection);
        sepAll = arrayfun(@(Q) separability(F, y, Q), cfg.sepLevels);
        sepSel = arrayfun(@(Q) separability(F(:, sel.features), y, Q), cfg.sepLevels);
        grids(g).G = G;
        grids(g).F = F;
        grids(g).rankInfo = rk;
        grids(g).sel = sel;
        grids(g).sepAll = sepAll;
        grids(g).sepSel = sepSel;
        progress(sprintf('  all %d features: val acc %.4f | top %d features: %.4f | forward %d: %.4f', ...
            size(F, 2), sel.baseline, sel.k, sel.acc, numel(sel.forwardSet), lastOr(sel.forwardAcc)));
    end
    P.grids = grids;

    % ---- Task 8: smallest grid whose selected subset reaches the target
    selAcc = arrayfun(@(r) r.sel.acc, grids);
    chosen = find(selAcc >= cfg.targetValAcc, 1);
    P.targetMet = ~isempty(chosen);
    if ~P.targetMet
        [~, chosen] = max(selAcc);
    end
    P.chosen = chosen;
    P.G = grids(chosen).G;
    P.selectedFeatures = grids(chosen).sel.features;
    P.X = grids(chosen).F(:, P.selectedFeatures);
    progress(sprintf('Task 8: chosen grid %dx%d (target %.2f %s), %d features: %s', P.G, P.G, ...
        cfg.targetValAcc, ternaryText(P.targetMet, 'met', 'not met -> best'), ...
        numel(P.selectedFeatures), mat2str(P.selectedFeatures)));

    % ---- images for the CNN (same gray-level mapping, larger size)
    c = cfg.cnnRes;
    P.imgCNN = zeros(c, c, P.N, 'uint8');
    for n = 1:P.N
        P.imgCNN(:, :, n) = uint8(floor(double(imresize(raw{n}, [c c])) / P.task2.wStar));
    end

    % ---- data size: original vs reduced representation (bits per image)
    P.size.originalBits = mean(cellfun(@numel, raw)) * 8;
    P.size.task1Bits = R * R * 8;
    P.size.task2Bits = R * R * log2(P.task2.Bstar);
    P.size.featureBits = numel(P.selectedFeatures) * log2(P.task2.Bstar);

    if ~exist(cfg.resultsDir, 'dir')
        mkdir(cfg.resultsDir);
    end
    save(cfg.pipelineFile, 'P', '-v7.3');
    progress(sprintf('Saved %s', cfg.pipelineFile));
end

function v = lastOr(a)
    if isempty(a), v = NaN; else, v = a(end); end
end

function t = ternaryText(c, a, b)
    if c, t = a; else, t = b; end
end
