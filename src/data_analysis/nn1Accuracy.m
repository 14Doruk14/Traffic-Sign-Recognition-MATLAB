function acc = nn1Accuracy(Xtr, ytr, Xte, yte)
    chunk = 500;   % 500 x ~31k train distances ~ 125 MB per block
    nTe = size(Xte, 1);
    trSq = sum(Xtr .^ 2, 2)';
    correct = 0;
    for s = 1:chunk:nTe
        idx = s:min(s + chunk - 1, nTe);
        D = sum(Xte(idx, :) .^ 2, 2) + trSq - 2 * Xte(idx, :) * Xtr';
        [~, nearest] = min(D, [], 2);
        correct = correct + sum(ytr(nearest) == yte(idx));
    end
    acc = correct / nTe;
end
