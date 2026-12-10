function plotRanking(P, g, ax)
% PLOTRANKING  Task 4: single-feature 1NN accuracy (bars) and its place on the image grid.
    if nargin < 2, g = P.chosen; end
    if nargin < 3, ax = gca; end
    r = P.grids(g).rankInfo;
    G = P.grids(g).G;
    img = reshape(r.acc, G, G)';
    imagesc(ax, img);
    axis(ax, 'image'); colorbar(ax);
    for k = 1:G * G
        [col, row] = ind2sub([G G], k);
        pos = find(r.rank == k);
        text(ax, col, row, sprintf('F%d\n#%d', k, pos), 'HorizontalAlignment', 'center', ...
             'Color', 'w', 'FontSize', 8, 'FontWeight', 'bold');
    end
    title(ax, sprintf('Task 4 (%dx%d): 1NN accuracy of each feature, #rank', G, G));
    set(ax, 'XTick', [], 'YTick', []);
end
