% SHOWRESULTS  Test-set results class by class for one Task-6 method.
%   Run main.m first. Set METHOD to any of: KNN, Mahalanobis, Naive Bayes, SVM, CNN
%   ('' = the method with the best test accuracy).
METHOD = '';

projectDir = fileparts(mfilename('fullpath'));
addpath(genpath(fullfile(projectDir, 'src')));
cfg = projectConfig();
load(cfg.pipelineFile, 'P');
load(cfg.recognitionFile, 'R');
if isempty(METHOD)
    [~, i] = max([R.testAcc]);
else
    i = find(strcmp({R.name}, METHOD), 1);
end
r = R(i);
yte = P.y(P.testIdx);
pred = r.predTest;
ids = str2double(P.classNames);
names = signNames();

fprintf('\n%s, %d test images: accuracy %.2f %%\n\n', r.name, numel(yte), 100 * r.testAcc);
acc = arrayfun(@(c) mean(pred(yte == c) == c), (1:P.K)');
[~, order] = sort(acc);
fprintf('%-5s %-38s %6s %8s\n', 'Class', 'Sign', 'Test n', 'Acc (%)');
for c = order'
    fprintf('%-5d %-38s %6d %8.1f\n', ids(c), names{ids(c) + 1}, sum(yte == c), 100 * acc(c));
end

[~, byId] = sort(ids);
figure('Name', 'Per-class accuracy');
bar(ids(byId), 100 * acc(byId));
xlabel('Class'); ylabel('Test accuracy (%)'); grid on;
title(sprintf('%s: per-class test accuracy (overall %.1f %%)', r.name, 100 * r.testAcc));

figure('Name', 'Confusion matrix');
plotConfusion(P, r, gca);

figure('Name', 'One test example per class');
tiledlayout(6, 8, 'TileSpacing', 'compact', 'Padding', 'compact');
for c = byId'
    k = find(yte == c, 1);
    nexttile;
    imshow(imread(P.files{P.testIdx(k)}), 'InitialMagnification', 'fit');
    col = [0 .5 0];
    if pred(k) ~= yte(k), col = [.8 0 0]; end
    title(sprintf('%d \\rightarrow %d', ids(yte(k)), ids(pred(k))), 'Color', col, 'FontSize', 8);
end
sgtitle(sprintf('%s: true \\rightarrow predicted (green = correct, red = wrong)', r.name));

wrong = find(pred ~= yte);
rng(0);
wrong = wrong(randperm(numel(wrong), min(24, numel(wrong))));
figure('Name', 'Mistakes');
tiledlayout(4, 6, 'TileSpacing', 'compact', 'Padding', 'compact');
for k = wrong'
    nexttile;
    imshow(imread(P.files{P.testIdx(k)}), 'InitialMagnification', 'fit');
    title(sprintf('true %d, said %d', ids(yte(k)), ids(pred(k))), 'Color', [.8 0 0], 'FontSize', 8);
end
sgtitle(sprintf('%s: random wrong predictions', r.name));

function n = signNames()
    n = {'Speed limit 20', 'Speed limit 30', 'Speed limit 50', 'Speed limit 60', ...
         'Speed limit 70', 'Speed limit 80', 'End of speed limit 80', 'Speed limit 100', ...
         'Speed limit 120', 'No passing', 'No passing for trucks >3.5t', ...
         'Right-of-way at next intersection', 'Priority road', 'Yield', 'Stop', ...
         'No vehicles', 'Trucks >3.5t prohibited', 'No entry', 'General caution', ...
         'Dangerous curve left', 'Dangerous curve right', 'Double curve', 'Bumpy road', ...
         'Slippery road', 'Road narrows on the right', 'Road work', 'Traffic signals', ...
         'Pedestrians', 'Children crossing', 'Bicycles crossing', 'Beware of ice/snow', ...
         'Wild animals crossing', 'End of all speed and passing limits', 'Turn right ahead', ...
         'Turn left ahead', 'Ahead only', 'Go straight or right', 'Go straight or left', ...
         'Keep right', 'Keep left', 'Roundabout mandatory', 'End of no passing', ...
         'End of no passing for trucks >3.5t'};
end
