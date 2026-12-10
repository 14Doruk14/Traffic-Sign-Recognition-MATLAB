function out = quantizeImages(images, w)
% QUANTIZEIMAGES  Map 0..255 gray values to levels 0 .. 256/w - 1 (floor(v / w)).
    out = cellfun(@(I) floor(double(I) / w), images, 'UniformOutput', false);
end
