function plotSeparability(P, ax)
% PLOTSEPARABILITY  Tasks 7-8: separability ratio of every grid, all vs selected features.
    if nargin < 2, ax = gca; end
    Q = P.cfg.sepLevels;
    names = {};
    hold(ax, 'on');
    for g = 1:numel(P.grids)
        G = P.grids(g).G;
        plot(ax, Q, [P.grids(g).sepAll.groupRatio], '-o');
        plot(ax, Q, [P.grids(g).sepSel.groupRatio], '--s');
        names = [names, {sprintf('%dx%d all', G, G), sprintf('%dx%d selected', G, G)}]; %#ok<AGROW>
    end
    hold(ax, 'off');
    set(ax, 'XScale', 'log', 'XTick', Q);
    xlabel(ax, 'Quantization levels per feature (Q)');
    ylabel(ax, 'Single-class vectors / distinct vectors');
    legend(ax, names, 'Location', 'southeast');
    title(ax, 'Task 7: class separability');
    grid(ax, 'on');
end
