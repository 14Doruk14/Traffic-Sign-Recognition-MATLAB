function plotTask2(P, ax)
% PLOTTASK2  Per-image bin occupancy and histogram entropy vs number of gray levels.
    if nargin < 2, ax = gca; end
    D = P.task2;
    yyaxis(ax, 'left');
    plot(ax, D.binCounts, D.meanOccupancy, '-o', 'LineWidth', 1.5);
    hold(ax, 'on');
    plot(ax, D.Bstar, D.meanOccupancy(D.binCounts == D.Bstar), 'rs', 'MarkerSize', 12, 'LineWidth', 2);
    yline(ax, D.minOccupancy, ':');
    hold(ax, 'off');
    ylabel(ax, 'Mean occupied fraction of bins');
    yyaxis(ax, 'right');
    plot(ax, D.binCounts, D.meanImageEntropy, '-s', D.binCounts, D.pooledEntropy, '--d');
    ylabel(ax, 'Histogram entropy (bits)');
    set(ax, 'XScale', 'log', 'XTick', fliplr(D.binCounts));
    xlabel(ax, 'Number of gray levels (bins)');
    legend(ax, {'occupancy', 'selected', 'threshold', 'entropy per image', 'entropy pooled'}, 'Location', 'west');
    title(ax, sprintf('Task 2: %d gray levels (bin size %d)', D.Bstar, D.wStar));
    grid(ax, 'on');
end
