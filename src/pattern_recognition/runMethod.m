function r = runMethod(P, method, params)
% RUNMETHOD  Train one method on the training set and evaluate it on the
%   validation and test sets with the same fixed split for every method.
    [Xtr, Xva, Xte] = methodInput(P, method);
    ytr = P.y(P.trainIdx); yva = P.y(P.valIdx); yte = P.y(P.testIdx);

    tic;
    model = method.train(Xtr, ytr, params);
    r.trainTime = toc;
    r.valAcc = mean(method.predict(model, Xva) == yva);
    tic;
    r.predTest = method.predict(model, Xte);
    r.predTime = toc;
    r.testAcc = mean(r.predTest == yte);
    r.name = method.name;
    r.params = params;
    r.confusion = confusionMatrix(yte, r.predTest, P.K);
    r.model = model;
end
