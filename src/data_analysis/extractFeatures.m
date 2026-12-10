function F = extractFeatures(images, G)
    N = numel(images);
    F = zeros(N, G * G);
    for n = 1:N
        F(n, :) = blockMeans(images{n}, G);
    end
end

function f = blockMeans(I, G)
    [H, W] = size(I);
    r = round(linspace(0, H, G + 1));
    c = round(linspace(0, W, G + 1));
    f = zeros(1, G * G);
    k = 1;
    for i = 1:G
        for j = 1:G
            region = I(r(i)+1:r(i+1), c(j)+1:c(j+1));
            f(k) = mean(region(:));
            k = k + 1;
        end
    end
end
