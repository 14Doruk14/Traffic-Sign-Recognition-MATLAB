function fig = launchApp()
% LAUNCHAPP  Task 9: graphical interface for the whole system.
%   Left: choose the dataset folder, run or load the analysis (Tasks 1-8),
%         choose a recognition method, edit its parameters, train and test.
%   Right (tabs): dataset samples, analysis plots, recognition results,
%         CNN architecture + training loss, comparison of all methods.
    cfg = projectConfig();
    S.cfg = cfg;
    S.P = [];
    S.R = struct([]);          % results produced in this session (+ loaded ones)
    S.M = methodRegistry();

    fig = uifigure('Name', 'Project 4 - Traffic sign recognition', 'Position', [60 60 1280 760]);
    main = uigridlayout(fig, [1 2]);
    main.ColumnWidth = {320, '1x'};

    % ---------------- left panel ----------------
    left = uigridlayout(main, [17 2]);
    left.RowHeight = {22, 26, 26, 26, 26, 110, 22, 26, 22, 170, 30, 22, 26, 26, '1x', 22, 22};
    left.ColumnWidth = {'1x', 90};
    lbl(left, 'Dataset folder', 1, [1 2], true);
    ui.folder = uieditfield(left, 'text', 'Value', cfg.dataFolder);
    place(ui.folder, 2, [1 2]);
    ui.browse = uibutton(left, 'Text', 'Browse...', 'ButtonPushedFcn', @onBrowse);
    place(ui.browse, 3, 2);
    ui.run = uibutton(left, 'Text', 'Run analysis (Tasks 1-8)', 'ButtonPushedFcn', @onRunPipeline);
    place(ui.run, 4, [1 2]);
    ui.load = uibutton(left, 'Text', 'Load saved results', 'ButtonPushedFcn', @onLoad);
    place(ui.load, 5, [1 2]);
    ui.info = uitextarea(left, 'Editable', 'off', 'Value', {'No data loaded yet.'});
    place(ui.info, 6, [1 2]);

    lbl(left, 'Recognition method', 7, [1 2], true);
    ui.method = uidropdown(left, 'Items', {S.M.name}, 'ValueChangedFcn', @onMethodChanged);
    place(ui.method, 8, [1 2]);
    lbl(left, 'Parameters (edit the Value column)', 9, [1 2], false);
    ui.params = uitable(left, 'ColumnName', {'Parameter', 'Value'}, 'ColumnEditable', [false true], ...
                        'RowName', {});
    place(ui.params, 10, [1 2]);
    ui.train = uibutton(left, 'Text', 'Train & test selected method', 'FontWeight', 'bold', ...
                        'ButtonPushedFcn', @onTrain);
    place(ui.train, 11, [1 2]);
    ui.tune = uicheckbox(left, 'Text', 'Tune parameter on validation set', 'Value', false);
    place(ui.tune, 12, [1 2]);
    ui.all = uibutton(left, 'Text', 'Run all methods (Task 6)', 'ButtonPushedFcn', @onRunAll);
    place(ui.all, 13, [1 2]);
    ui.status = uilabel(left, 'Text', 'Ready.', 'WordWrap', 'on', 'VerticalAlignment', 'top');
    place(ui.status, [14 15], [1 2]);

    % ---------------- right: tabs ----------------
    tabs = uitabgroup(main);
    t1 = uitab(tabs, 'Title', 'Dataset');
    g1 = uigridlayout(t1, [2 2]); g1.RowHeight = {26, '1x'}; g1.ColumnWidth = {200, '1x'};
    ui.classPick = uidropdown(g1, 'Items', {'All classes'}, 'ValueChangedFcn', @(~, ~) showSamples());
    place(ui.classPick, 1, 1);
    ui.classText = uilabel(g1, 'Text', '');
    place(ui.classText, 1, 2);
    ui.axSamples = uiaxes(g1);
    place(ui.axSamples, 2, [1 2]);

    t2 = uitab(tabs, 'Title', 'Analysis (Tasks 1-8)');
    g2 = uigridlayout(t2, [2 3]);
    ui.axT1 = uiaxes(g2); ui.axT2 = uiaxes(g2); ui.axT4 = uiaxes(g2);
    ui.axT5 = uiaxes(g2); ui.axT7 = uiaxes(g2); ui.axT8 = uiaxes(g2);

    t3 = uitab(tabs, 'Title', 'Recognition');
    g3 = uigridlayout(t3, [2 2]); g3.RowHeight = {'1x', 150}; g3.ColumnWidth = {'1.2x', '1x'};
    ui.axConf = uiaxes(g3); place(ui.axConf, 1, 1);
    ui.axClass = uiaxes(g3); place(ui.axClass, 1, 2);
    ui.metrics = uitextarea(g3, 'Editable', 'off', 'FontName', 'Consolas');
    place(ui.metrics, 2, [1 2]);

    t6 = uitab(tabs, 'Title', 'Test examples');
    g6 = uigridlayout(t6, [2 4]); g6.RowHeight = {26, '1x'}; g6.ColumnWidth = {160, 170, 200, '1x'};
    ui.exMethod = uidropdown(g6, 'Items', {'(no results yet)'}, 'ValueChangedFcn', @(~, ~) showExamples());
    place(ui.exMethod, 1, 1);
    ui.exClass = uidropdown(g6, 'Items', {'All classes'}, 'ItemsData', 0, 'ValueChangedFcn', @(~, ~) showExamples());
    place(ui.exClass, 1, 2);
    ui.exWrong = uicheckbox(g6, 'Text', 'Only wrong predictions', 'ValueChangedFcn', @(~, ~) showExamples());
    place(ui.exWrong, 1, 3);
    ui.exNew = uibutton(g6, 'Text', 'Other random images', 'ButtonPushedFcn', @(~, ~) showExamples(true));
    place(ui.exNew, 1, 4);
    ui.axEx = uiaxes(g6);
    place(ui.axEx, 2, [1 4]);
    ui.exSeed = 0;

    t4 = uitab(tabs, 'Title', 'CNN');
    g4 = uigridlayout(t4, [2 2]); g4.RowHeight = {'1.3x', '1x'};
    ui.axArch = uiaxes(g4); place(ui.axArch, 1, [1 2]);
    ui.axLoss = uiaxes(g4); place(ui.axLoss, 2, 1);
    ui.axFilt = uiaxes(g4); place(ui.axFilt, 2, 2);

    t5 = uitab(tabs, 'Title', 'Comparison (Task 6)');
    g5 = uigridlayout(t5, [2 2]); g5.RowHeight = {'1x', 130};
    ui.axAcc = uiaxes(g5); ui.axTime = uiaxes(g5);
    ui.table = uitable(g5, 'ColumnName', {'Method', 'Parameters', 'Val acc %', 'Test acc %', 'Train s', 'Predict s'});
    place(ui.table, 2, [1 2]);
    ui.tabs = tabs; ui.tabRec = t3; ui.tabCnn = t4; ui.tabCmp = t5;

    onMethodChanged();
    if isfile(cfg.pipelineFile)
        setStatus('Saved results found: press "Load saved results" (or run the analysis again).');
    end

    % =============== callbacks ===============
    function onBrowse(~, ~)
        d = uigetdir(ui.folder.Value, 'Select the image folder (one sub-folder per class)');
        figure(fig);
        if ischar(d)
            ui.folder.Value = d;
        end
    end

    function onRunPipeline(~, ~)
        if ~isfolder(ui.folder.Value)
            uialert(fig, 'The dataset folder does not exist.', 'Invalid input'); return;
        end
        c = S.cfg;
        c.dataFolder = ui.folder.Value;
        dlg = uiprogressdlg(fig, 'Title', 'Running Tasks 1-8', 'Indeterminate', 'on', ...
                            'Message', 'Starting ...');
        try
            P = runPipeline(c, @(m) set(dlg, 'Message', m));
            close(dlg);
            setData(P, struct([]));
        catch err
            close(dlg);
            uialert(fig, err.message, 'Analysis failed');
        end
    end

    function onLoad(~, ~)
        if ~isfile(S.cfg.pipelineFile)
            uialert(fig, 'No saved results yet. Run the analysis first.', 'Not found'); return;
        end
        dlg = uiprogressdlg(fig, 'Title', 'Loading', 'Indeterminate', 'on');
        L = load(S.cfg.pipelineFile, 'P');
        R = struct([]);
        if isfile(S.cfg.recognitionFile)
            Rl = load(S.cfg.recognitionFile, 'R');
            R = Rl.R;
        end
        close(dlg);
        setData(L.P, R);
    end

    function onMethodChanged(~, ~)
        m = currentMethod();
        f = fieldnames(m.defaults);
        vals = cellfun(@(k) num2str(m.defaults.(k)), f, 'UniformOutput', false);
        ui.params.Data = [f vals];
        if isempty(m.tuneParam)
            ui.tune.Text = 'Tune on validation set (no tuning for this method)';
            ui.tune.Enable = 'off'; ui.tune.Value = false;
        else
            ui.tune.Text = sprintf('Tune "%s" on validation set', m.tuneParam);
            ui.tune.Enable = 'on';
        end
    end

    function onTrain(~, ~)
        if isempty(S.P)
            uialert(fig, 'Load or run the analysis first.', 'No data'); return;
        end
        m = currentMethod();
        [params, msg] = readParams(m);
        if ~isempty(msg)
            uialert(fig, msg, 'Invalid parameter'); return;
        end
        dlg = uiprogressdlg(fig, 'Title', ['Training ' m.name], 'Indeterminate', 'on', ...
                            'Message', 'Training on the training set ...');
        try
            if ui.tune.Value && ~isempty(m.tuneParam)
                acc = zeros(size(m.tuneValues));
                for j = 1:numel(m.tuneValues)
                    p = params; p.(m.tuneParam) = m.tuneValues(j);
                    dlg.Message = sprintf('Tuning %s = %g ...', m.tuneParam, m.tuneValues(j));
                    acc(j) = runMethod(S.P, m, p).valAcc;
                end
                [~, b] = max(acc);
                params.(m.tuneParam) = m.tuneValues(b);
                dlg.Message = sprintf('Best %s = %g, final training ...', m.tuneParam, m.tuneValues(b));
            end
            r = runMethod(S.P, m, params);
            close(dlg);
            addResult(r);
            showResult(r);
        catch err
            close(dlg);
            uialert(fig, err.message, 'Training failed');
        end
    end

    function onRunAll(~, ~)
        if isempty(S.P)
            uialert(fig, 'Load or run the analysis first.', 'No data'); return;
        end
        dlg = uiprogressdlg(fig, 'Title', 'Task 6: all methods', 'Indeterminate', 'on');
        try
            R = runRecognition(S.P, {}, @(msg) set(dlg, 'Message', msg));
            close(dlg);
            for i = 1:numel(R)
                addResult(R(i));
            end
            showComparison();
            ui.tabs.SelectedTab = ui.tabCmp;
        catch err
            close(dlg);
            uialert(fig, err.message, 'Task 6 failed');
        end
    end

    % =============== helpers ===============
    function m = currentMethod()
        m = S.M(strcmp({S.M.name}, ui.method.Value));
    end

    function [params, msg] = readParams(m)
        % validate every edited value: must be a finite number >= 0,
        % integers where the default is an integer, k/epochs/batch/filters >= 1
        params = m.defaults;
        msg = '';
        D = ui.params.Data;
        for i = 1:size(D, 1)
            name = D{i, 1};
            v = str2double(D{i, 2});
            def = m.defaults.(name);
            if ~isfinite(v) || v < 0
                msg = sprintf('"%s" must be a number >= 0.', name); return;
            end
            if any(strcmp(name, {'standardize', 'rbf', 'rowNorm', 'pca'}))
                if ~any(v == [0 1])
                    msg = sprintf('"%s" must be 0 or 1.', name); return;
                end
            elseif def == round(def) && def >= 1 && (v ~= round(v) || v < 1)
                msg = sprintf('"%s" must be a whole number >= 1.', name); return;
            end
            if strcmp(name, 'shrinkage') && v > 1
                msg = '"shrinkage" must be between 0 and 1.'; return;
            end
            params.(name) = v;
        end
        if strcmp(m.name, 'KNN') && params.k > numel(S.P.trainIdx)
            msg = 'k is larger than the training set.'; return;
        end
    end

    function setData(P, R)
        S.P = P;
        S.R = struct([]);
        for i = 1:numel(R)
            addResult(R(i));
        end
        T1 = P.task1; T2 = P.task2;
        ui.info.Value = {
            sprintf('%d images, %d classes', P.N, P.K)
            sprintf('Split train/val/test: %d / %d / %d', numel(P.trainIdx), numel(P.valIdx), numel(P.testIdx))
            sprintf('Task 1: %d x %d pixels', T1.Rstar, T1.Rstar)
            sprintf('Task 2: %d gray levels', T2.Bstar)
            sprintf('Task 8: grid %dx%d, %d features', P.G, P.G, numel(P.selectedFeatures))
            sprintf('Selected: %s', mat2str(P.selectedFeatures))};
        ids = str2double(P.classNames);
        [~, o] = sort(ids);
        ui.classPick.Items = [{'All classes'}, arrayfun(@(c) sprintf('Class %d', ids(c)), o', 'UniformOutput', false)];
        ui.classPick.ItemsData = [0, o'];
        ui.classPick.Value = 0;
        ui.exClass.Items = ui.classPick.Items;
        ui.exClass.ItemsData = ui.classPick.ItemsData;
        ui.exClass.Value = 0;
        showSamples();
        plotTask1(P, ui.axT1); plotTask2(P, ui.axT2);
        plotRanking(P, P.chosen, ui.axT4); plotSelection(P, P.chosen, ui.axT5);
        plotSeparability(P, ui.axT7); plotGrids(P, ui.axT8);
        m = S.M(strcmp({S.M.name}, 'CNN'));
        net0 = cnnInit(P.cfg.cnnRes, P.cfg.cnnRes, m.defaults.filters1, m.defaults.filters2, P.K);
        drawCnnArchitecture(net0.shapes, ui.axArch);
        if ~isempty(S.R)
            showComparison();
            showResult(S.R(end));
        end
        setStatus(sprintf('Data ready: %d images.', P.N));
    end

    function showSamples()
        if isempty(S.P), return; end
        c = ui.classPick.Value;
        if c == 0
            imshow(sampleMosaic(S.P, [], 0), 'Parent', ui.axSamples);
            ui.classText.Text = 'First image of every class (sorted by class number)';
        else
            imshow(sampleMosaic(S.P, c, 40), 'Parent', ui.axSamples);
            ui.classText.Text = sprintf('Class %s: %d images', S.P.classNames{c}, sum(S.P.y == c));
        end
    end

    function addResult(r)
        keep = {'name', 'params', 'valAcc', 'testAcc', 'trainTime', 'predTime', 'predTest', 'confusion', 'model'};
        r2 = struct();
        for i = 1:numel(keep)
            r2.(keep{i}) = r.(keep{i});
        end
        if isempty(S.R)
            S.R = r2;
        else
            j = find(strcmp({S.R.name}, r2.name));
            if isempty(j), j = numel(S.R) + 1; end
            S.R(j) = r2;
        end
        showComparison();
        ui.exMethod.Items = {S.R.name};
        ui.exMethod.Value = r2.name;
        showExamples();
    end

    function showResult(r)
        P = S.P;
        plotConfusion(P, r, ui.axConf);
        yte = P.y(P.testIdx);
        ids = str2double(P.classNames);
        [~, o] = sort(ids);
        acc = arrayfun(@(c) mean(r.predTest(yte == c) == c), o);
        bar(ui.axClass, ids(o), 100 * acc);
        xlabel(ui.axClass, 'Class'); ylabel(ui.axClass, 'Test accuracy (%)');
        title(ui.axClass, 'Per-class accuracy'); grid(ui.axClass, 'on');
        ylim(ui.axClass, [0 100]);
        [~, worst] = sort(acc);
        ui.metrics.Value = {
            sprintf('Method: %s    parameters: %s', r.name, paramText(r.params))
            sprintf('Validation accuracy: %.2f %%    Test accuracy: %.2f %%', 100 * r.valAcc, 100 * r.testAcc)
            sprintf('Training time: %.2f s    Prediction time (%d test images): %.3f s', r.trainTime, numel(yte), r.predTime)
            sprintf('Hardest classes: %s', strjoin(arrayfun(@(c) sprintf('%d (%.0f%%)', ids(o(c)), 100 * acc(c)), ...
                worst(1:min(5, end))', 'UniformOutput', false), ', '))};
        if strcmp(r.name, 'CNN')
            drawCnnArchitecture(r.model.net.shapes, ui.axArch);
            plot(ui.axLoss, r.model.lossHistory, '-o', 'LineWidth', 1.5);
            xlabel(ui.axLoss, 'Epoch'); ylabel(ui.axLoss, 'Training loss'); grid(ui.axLoss, 'on');
            title(ui.axLoss, 'CNN training loss');
            W = r.model.net.c1.W;
            tiles = zeros(3 * 2 + 1, 3 * ceil(size(W, 1) / 2) + ceil(size(W, 1) / 2) + 1) + min(W(:));
            for f = 1:size(W, 1)
                rr = mod(f - 1, 2); cc = floor((f - 1) / 2);
                tiles(rr * 4 + (2:4), cc * 4 + (2:4)) = reshape(W(f, :), 3, 3);
            end
            imagesc(ui.axFilt, tiles); axis(ui.axFilt, 'image'); colormap(ui.axFilt, gray);
            set(ui.axFilt, 'XTick', [], 'YTick', []);
            title(ui.axFilt, 'Learned first-layer 3x3 filters');
            ui.tabs.SelectedTab = ui.tabCnn;
        else
            ui.tabs.SelectedTab = ui.tabRec;
        end
        setStatus(sprintf('%s: test accuracy %.2f %%', r.name, 100 * r.testAcc));
    end

    function showComparison()
        if isempty(S.R), return; end
        plotComparison(S.R, ui.axAcc, ui.axTime);
        ui.table.Data = [{S.R.name}', cellfun(@paramText, {S.R.params}', 'UniformOutput', false), ...
            num2cell(round(100 * [S.R.valAcc]', 2)), num2cell(round(100 * [S.R.testAcc]', 2)), ...
            num2cell(round([S.R.trainTime]', 3)), num2cell(round([S.R.predTime]', 3))];
    end

    function showExamples(newDraw)
        if isempty(S.P) || isempty(S.R), return; end
        if nargin > 0 && newDraw, ui.exSeed = ui.exSeed + 1; end
        names = {S.R.name};
        ui.exMethod.Items = names;
        if ~any(strcmp(names, ui.exMethod.Value)), ui.exMethod.Value = names{end}; end
        r = S.R(strcmp(names, ui.exMethod.Value));
        showPredictions(S.P, r, ui.axEx, ui.exClass.Value, ui.exWrong.Value, 40, ui.exSeed);
    end

    function setStatus(t)
        ui.status.Text = t;
        drawnow;
    end
end

function t = paramText(p)
    f = fieldnames(p);
    f = f(~strcmp(f, 'verbose'));
    t = strjoin(cellfun(@(k) sprintf('%s=%g', k, p.(k)), f, 'UniformOutput', false), ', ');
end

function lbl(parent, text, row, col, bold)
    l = uilabel(parent, 'Text', text);
    if bold, l.FontWeight = 'bold'; end
    place(l, row, col);
end

function place(c, row, col)
    c.Layout.Row = row;
    c.Layout.Column = col;
end
