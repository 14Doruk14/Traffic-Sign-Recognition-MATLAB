function plotConfusion(P, r, ax)
% PLOTCONFUSION  Row-normalised confusion matrix (% of each true class).
    if nargin < 3, ax = gca; end
    ids = str2double(P.classNames);
    [~, o] = sort(ids);
    C = r.confusion(o, o);
    Cn = 100 * C ./ max(sum(C, 2), 1);
    imagesc(ax, 0:P.K-1, 0:P.K-1, Cn);
    axis(ax, 'square'); colorbar(ax); clim(ax, [0 100]);
    step = max(1, ceil(P.K / 10));
    set(ax, 'XTick', 0:step:P.K-1, 'YTick', 0:step:P.K-1);
    xlabel(ax, 'Predicted class'); ylabel(ax, 'True class');
    title(ax, sprintf('%s: test accuracy %.2f %%', r.name, 100 * r.testAcc));
end
