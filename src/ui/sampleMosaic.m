function M = sampleMosaic(P, cls, n, tile)
% SAMPLEMOSAIC  Image mosaic: first image of every class (cls = []) or n images of one class.
    if nargin < 4, tile = 48; end
    if isempty(cls)
        ids = str2double(P.classNames);
        [~, o] = sort(ids);
        pick = arrayfun(@(c) find(P.y == c, 1), o);
        cols = 9;
    else
        pick = find(P.y == cls, n);
        cols = min(10, numel(pick));
    end
    rows = ceil(numel(pick) / cols);
    M = 255 * ones(rows * tile, cols * tile, 3, 'uint8');
    for i = 1:numel(pick)
        I = imread(P.files{pick(i)});
        if size(I, 3) == 1, I = repmat(I, 1, 1, 3); end
        I = imresize(im2uint8(I), [tile - 2, tile - 2]);
        r = floor((i - 1) / cols); c = mod(i - 1, cols);
        M(r * tile + (2:tile-1) - 1, c * tile + (2:tile-1) - 1, :) = I;
    end
end
