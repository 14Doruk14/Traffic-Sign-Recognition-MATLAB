function [idx, S] = im2colIndex(h, w, c, k)
% IM2COLINDEX  Index table that turns a valid k x k convolution into one matrix product.
%   For an h x w x c input, column p of X(idx) holds the k*k*c values under the
%   filter at output position p (rows ordered: row offset, column offset, channel).
%   S is the sparse "scatter" matrix used in back-propagation: S * dcols adds every
%   column gradient back to the input pixel it came from.
    ho = h - k + 1;
    wo = w - k + 1;
    [di, dj, ch] = ndgrid(0:k-1, 0:k-1, 0:c-1);
    offset = di(:) + dj(:) * h + ch(:) * h * w;
    [oi, oj] = ndgrid(1:ho, 1:wo);
    base = oi(:)' + (oj(:)' - 1) * h;
    idx = offset + base;
    S = sparse(idx(:), 1:numel(idx), 1, h * w * c, numel(idx));
end
