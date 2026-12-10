function drawCnnArchitecture(shapes, ax)
% DRAWCNNARCHITECTURE  Draw the configured CNN: one block per layer, height ~ spatial size.
    if nargin < 2, ax = gca; end
    cla(ax); hold(ax, 'on'); axis(ax, 'off');
    L = {sprintf('Input\n%dx%dx%d', shapes.input), shapes.input(1), [0.85 0.85 0.85];
         sprintf('Conv 3x3\n%d filters\n+ ReLU\n%dx%dx%d', shapes.conv1(3), shapes.conv1), shapes.conv1(1), [0.55 0.75 1];
         sprintf('MaxPool 2x2\n%dx%dx%d', shapes.pool1), shapes.pool1(1), [1 0.8 0.5];
         sprintf('Conv 3x3\n%d filters\n+ ReLU\n%dx%dx%d', shapes.conv2(3), shapes.conv2), shapes.conv2(1), [0.55 0.75 1];
         sprintf('MaxPool 2x2\n%dx%dx%d', shapes.pool2), shapes.pool2(1), [1 0.8 0.5];
         sprintf('Fully conn.\n%d -> %d', shapes.fc), 4, [0.6 0.9 0.6];
         sprintf('Softmax\n%d classes', shapes.fc(2)), 2, [0.95 0.6 0.6]};
    x = 0;
    for i = 1:size(L, 1)
        hgt = 0.6 + 2.4 * L{i, 2} / shapes.input(1);
        rectangle(ax, 'Position', [x, -hgt / 2, 1.3, hgt], 'FaceColor', L{i, 3}, 'Curvature', 0.1);
        text(ax, x + 0.65, -hgt / 2 - 0.15, L{i, 1}, 'HorizontalAlignment', 'center', ...
            'VerticalAlignment', 'top', 'FontSize', 9);
        if i < size(L, 1)
            plot(ax, [x + 1.35, x + 2.2], [0 0], 'k-', 'LineWidth', 1.2);
            plot(ax, x + 2.2, 0, 'k>', 'MarkerFaceColor', 'k', 'MarkerSize', 4);
        end
        x = x + 2.3;
    end
    axis(ax, [-0.2, x, -3.2, 1.8]);
    title(ax, 'CNN architecture (trained with own back-propagation)');
    hold(ax, 'off');
end
