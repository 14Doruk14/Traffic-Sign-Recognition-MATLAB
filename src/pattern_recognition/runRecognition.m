function R = runRecognition(P, names, progress)
% RUNRECOGNITION  Task 6: every method on identical train / validation / test sets.
%   For a method with a tuning parameter, each value is trained on the training
%   set and scored on the validation set; the best one is kept. The test set is
%   used only once, for the final numbers. Results are saved to recognition.mat.
    if nargin < 3
        progress = @(msg) fprintf('%s\n', msg);
    end
    M = methodRegistry();
    if nargin < 2 || isempty(names)
        names = {M.name};
    end
    R = struct([]);
    for i = 1:numel(names)
        method = M(strcmp({M.name}, names{i}));
        params = method.defaults;
        tuning = [];
        if ~isempty(method.tuneParam)
            tuning = zeros(size(method.tuneValues));
            for j = 1:numel(method.tuneValues)
                p = params;
                p.(method.tuneParam) = method.tuneValues(j);
                rj = runMethod(P, method, p);
                tuning(j) = rj.valAcc;
                progress(sprintf('  %s %s=%g: val acc %.4f', method.name, method.tuneParam, method.tuneValues(j), rj.valAcc));
            end
            [~, best] = max(tuning);
            params.(method.tuneParam) = method.tuneValues(best);
        end
        if strcmp(method.name, 'CNN')
            params.verbose = true;
        end
        r = runMethod(P, method, params);
        r.tuneParam = method.tuneParam;
        r.tuneValues = method.tuneValues;
        r.tuneValAcc = tuning;
        r.speedup = NaN;
        progress(sprintf('%-12s test acc %.4f | val %.4f | train %.2f s | predict %.3f s', ...
            r.name, r.testAcc, r.valAcc, r.trainTime, r.predTime));
        if strcmp(method.name, 'KNN')
            r = addKnnSpeedup(P, r);
            progress(sprintf('  KNN search speed-up vs. naive loops: %.0fx', r.speedup));
        end
        if isempty(R)
            R = r;
        else
            R(end+1) = r;    %#ok<AGROW>
        end
    end
    save(P.cfg.recognitionFile, 'R');
end

function r = addKnnSpeedup(P, r)
% time 200 test samples with the naive double loop vs. the accelerated search
    Xte = P.X(P.testIdx(1:min(200, numel(P.testIdx))), :);
    tic; knnPredictNaive(r.model, Xte); tNaive = toc;
    m = r.model; m.k = 1;
    tic; knnPredict(m, Xte); tFast = toc;
    r.speedup = tNaive / max(tFast, eps);
end
