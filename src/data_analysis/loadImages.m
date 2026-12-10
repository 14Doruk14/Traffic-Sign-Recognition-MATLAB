function [images, y, classNames, files] = loadImages(folder)
% LOADIMAGES  Read every .ppm/.png/.pgm image under FOLDER as 8-bit grayscale.
%   The class label is the name of the image's sub-folder (GTSRB layout), or the
%   file-name prefix before '_' when images sit directly in FOLDER.
%   files: N x 1 cell of full paths, in the same order as images and y.
    list = [dir(fullfile(folder, '**', '*.ppm')); dir(fullfile(folder, '**', '*.png')); dir(fullfile(folder, '**', '*.pgm'))];
    N = numel(list);
    images = cell(N, 1);
    labels = cell(N, 1);
    files = cell(N, 1);
    for n = 1:N
        files{n} = fullfile(list(n).folder, list(n).name);
        I = imread(files{n});
        if size(I, 3) == 3
            I = rgb2gray(I);
        end
        images{n} = im2uint8(I);
        labels{n} = classLabel(folder, list(n));
    end
    [classNames, ~, y] = unique(labels);
    y = y(:);
end

function label = classLabel(root, file)
    [~, parent] = fileparts(file.folder);
    [~, rootName] = fileparts(root);
    if ~strcmp(parent, rootName)
        label = parent;
    else
        [~, name] = fileparts(file.name);
        parts = strsplit(name, '_');
        label = parts{1};
    end
end
