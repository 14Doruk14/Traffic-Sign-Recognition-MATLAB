function plotComparison(R, axAcc, axTime)
% PLOTCOMPARISON  Task 6: accuracy and time of every method.
    names = {R.name};
    x = 1:numel(R);
    b = bar(axAcc, x, 100 * [[R.valAcc]; [R.testAcc]]', 'grouped');
    set(axAcc, 'XTickLabel', names);
    ylabel(axAcc, 'Accuracy (%)'); legend(axAcc, b, {'validation', 'test'}, 'Location', 'southeast');
    for i = 1:numel(R)
        text(axAcc, i + 0.15, 100 * R(i).testAcc, sprintf('%.1f', 100 * R(i).testAcc), ...
            'HorizontalAlignment', 'center', 'VerticalAlignment', 'bottom', 'FontSize', 8);
    end
    ylim(axAcc, [0 100]); grid(axAcc, 'on');
    title(axAcc, 'Task 6: recognition accuracy');
    b = bar(axTime, x, [[R.trainTime]; [R.predTime]]', 'grouped');
    set(axTime, 'XTickLabel', names, 'YScale', 'log');
    ylabel(axTime, 'Time (s, log scale)'); legend(axTime, b, {'training', 'prediction (test set)'}, 'Location', 'northwest');
    grid(axTime, 'on');
    title(axTime, 'Task 6: training and prediction time');
end
