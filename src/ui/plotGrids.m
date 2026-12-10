function plotGrids(P, ax)
% PLOTGRIDS  Task 8: validation accuracy of each grid (all vs selected features).
    if nargin < 2, ax = gca; end
    G = [P.grids.G];
    acc = [arrayfun(@(r) r.sel.baseline, P.grids); arrayfun(@(r) r.sel.acc, P.grids)]';
    b = bar(ax, acc);
    hold(ax, 'on'); yline(ax, P.cfg.targetValAcc, 'r--', 'target'); hold(ax, 'off');
    set(ax, 'XTickLabel', arrayfun(@(g) sprintf('%dx%d', g, g), G, 'UniformOutput', false));
    for g = 1:numel(G)
        text(ax, g + 0.15, acc(g, 2), sprintf('%d f', P.grids(g).sel.k), 'HorizontalAlignment', 'center', ...
            'VerticalAlignment', 'bottom', 'FontSize', 8);
    end
    ylim(ax, [min(acc(:)) - 0.05, 1]);
    legend(ax, b, {'all features', 'selected'}, 'Location', 'northwest');
    ylabel(ax, '1NN validation accuracy');
    title(ax, sprintf('Task 8: chosen grid %dx%d', P.G, P.G));
    grid(ax, 'on');
end
