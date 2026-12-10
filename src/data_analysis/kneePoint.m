function k = kneePoint(x, yv)
    if numel(x) < 3
        k = numel(x);
        return;
    end
    xn = (x - x(1)) / (x(end) - x(1));
    yr = yv(end) - yv(1);
    if yr == 0
        k = 1;
        return;
    end
    yn = (yv - yv(1)) / yr;
    [~, k] = max(yn - xn);
end
