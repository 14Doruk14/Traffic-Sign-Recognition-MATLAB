% MAIN  Project 4 - full run: Tasks 1-8 (data analysis, features) and Task 6 (recognition).
%   Task 9 (user interface): run  app
%   Task 10 (tests + report): run  finalReport
%   Settings: src/interfaces/projectConfig.m
projectDir = fileparts(mfilename('fullpath'));
addpath(genpath(fullfile(projectDir, 'src')));
cfg = projectConfig();

P = runPipeline(cfg);                      % Tasks 1, 2, 3, 4, 5, 7, 8
fprintf('\nTask 6: recognition methods\n');
R = runRecognition(P);                     % KNN, Mahalanobis, Naive Bayes, SVM, CNN

figure('Name', 'Tasks 1-2', 'Position', [50 400 1100 420]);
plotTask1(P, subplot(1, 2, 1));
plotTask2(P, subplot(1, 2, 2));
figure('Name', 'Tasks 4-5', 'Position', [80 350 1100 450]);
plotRanking(P, P.chosen, subplot(1, 2, 1));
plotSelection(P, P.chosen, subplot(1, 2, 2));
figure('Name', 'Tasks 7-8', 'Position', [110 300 1100 420]);
plotSeparability(P, subplot(1, 2, 1));
plotGrids(P, subplot(1, 2, 2));
figure('Name', 'Task 6', 'Position', [140 250 1100 420]);
plotComparison(R, subplot(1, 2, 1), subplot(1, 2, 2));
[~, best] = max([R.testAcc]);
figure('Name', 'Task 6: best method', 'Position', [170 200 1100 460]);
plotConfusion(P, R(best), subplot(1, 2, 1));
drawCnnArchitecture(R(strcmp({R.name}, 'CNN')).model.net.shapes, subplot(1, 2, 2));
