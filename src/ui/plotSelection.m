function plotSelection(P, g, ax)
% PLOTSELECTION  Task 5: validation accuracy vs number of top-ranked features.
    if nargin < 2, g = P.chosen; end
    if nargin < 3, ax = gca; end
    S = P.grids(g).sel;
    d = numel(S.curve);
    plot(ax, 1:d, S.curve, '-o', 'LineWidth', 1.5);
    hold(ax, 'on');
    if ~isempty(S.forwardAcc)
        plot(ax, 1:numel(S.forwardAcc), S.forwardAcc, '-s');
    end
    yline(ax, S.baseline, 'k--'); yline(ax, S.goal, 'k:');
    plot(ax, S.k, S.acc, 'rp', 'MarkerSize', 16, 'MarkerFaceColor', 'r');
    hold(ax, 'off');
    xlabel(ax, 'Number of features'); ylabel(ax, '1NN validation accuracy');
    legend(ax, {'top-k ranked', 'forward selection', 'all features', 'allowed drop', 'selected'}, 'Location', 'southeast');
    title(ax, sprintf('Task 5 (%dx%d): %d features selected', P.grids(g).G, P.grids(g).G, S.k));
    grid(ax, 'on');
end
