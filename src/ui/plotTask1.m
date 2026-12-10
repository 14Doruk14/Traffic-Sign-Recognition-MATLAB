function plotTask1(P, ax)
% PLOTTASK1  Mean entropy vs resolution, selected resolution in red.
    if nargin < 2, ax = gca; end
    T = P.task1;
    plot(ax, T.resList, T.meanEnt, '-o', 'LineWidth', 1.5);
    hold(ax, 'on');
    plot(ax, T.Rstar, T.meanEnt(T.resList == T.Rstar), 'rs', 'MarkerSize', 12, 'LineWidth', 2);
    hold(ax, 'off');
    set(ax, 'XScale', 'log', 'XTick', T.resList);
    xlabel(ax, 'Resolution (N x N)'); ylabel(ax, 'Mean entropy (bits)');
    title(ax, sprintf('Task 1: selected %dx%d (gain < %.2f bits)', T.Rstar, T.Rstar, T.tol));
    grid(ax, 'on');
end
