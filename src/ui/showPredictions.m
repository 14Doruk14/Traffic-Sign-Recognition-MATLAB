function showPredictions(P, r, ax, cls, wrongOnly, n, seed)
% SHOWPREDICTIONS  Test images with "true -> predicted" labels.
%   Green frame = correct, red frame = wrong. cls = 0: all classes.
    if nargin < 6, n = 40; end
    if nargin < 7, seed = 0; end
    yte = P.y(P.testIdx);
    pick = (1:numel(yte))';
    if cls > 0
        pick = pick(yte == cls);
    end
    if wrongOnly
        pick = pick(r.predTest(pick) ~= yte(pick));
    end
    rng(seed);
    pick = pick(randperm(numel(pick), min(n, numel(pick))));
    cla(ax);
    if isempty(pick)
        text(ax, 0.5, 0.5, 'No images for this selection', 'HorizontalAlignment', 'center');
        axis(ax, 'off');
        return;
    end
    tile = 64; cols = 8; rows = ceil(numel(pick) / cols);
    M = 255 * ones(rows * (tile + 16), cols * tile, 3, 'uint8');
    for i = 1:numel(pick)
        k = pick(i);
        I = imread(P.files{P.testIdx(k)});
        if size(I, 3) == 1, I = repmat(I, 1, 1, 3); end
        I = imresize(im2uint8(I), [tile - 6, tile - 6]);
        ok = r.predTest(k) == yte(k);
        frame = uint8(reshape(ternary(ok, [0 160 0], [210 0 0]), 1, 1, 3));
        y0 = floor((i - 1) / cols) * (tile + 16); x0 = mod(i - 1, cols) * tile;
        M(y0 + (1:tile), x0 + (1:tile), :) = repmat(frame, tile, tile);
        M(y0 + (4:tile-3), x0 + (4:tile-3), :) = I;
    end
    imshow(M, 'Parent', ax);
    hold(ax, 'on');
    for i = 1:numel(pick)
        k = pick(i);
        ok = r.predTest(k) == yte(k);
        y0 = floor((i - 1) / cols) * (tile + 16); x0 = mod(i - 1, cols) * tile;
        text(ax, x0 + tile / 2, y0 + tile + 8, sprintf('%s\\rightarrow%s', P.classNames{yte(k)}, P.classNames{r.predTest(k)}), ...
            'HorizontalAlignment', 'center', 'FontSize', 8, 'FontWeight', 'bold', ...
            'Color', ternary(ok, [0 0.5 0], [0.8 0 0]));
    end
    hold(ax, 'off');
    title(ax, sprintf('%s: %d test images (true \\rightarrow predicted)', r.name, numel(pick)));
end

function v = ternary(c, a, b)
    if c, v = a; else, v = b; end
end
