function plot_run2_results(runTag)
%PLOT_RUN2_RESULTS Generate all plots and comparison CSVs for TD3 v2 (run2_max_accuracy).
if nargin < 1 || isempty(runTag), runTag = 'td3_run2_100pct'; end

set(0, 'DefaultFigureVisible', 'off', 'DefaultFigureColor', 'w', ...
       'DefaultAxesColor', 'w', 'DefaultAxesXColor', 'k', 'DefaultAxesYColor', 'k', 'DefaultTextColor', 'k');

srcDir  = fileparts(mfilename('fullpath'));
rootDir = fileparts(srcDir);
p4Dir   = fileparts(rootDir);
ckptDir = fullfile(rootDir, 'checkpoints');
figDir  = fullfile(rootDir, 'figures');
if ~isfolder(figDir), mkdir(figDir); end

r2 = load(fullfile(ckptDir, sprintf('%s_results.mat', runTag)));
r1 = load(fullfile(p4Dir, 'checkpoints', 'td3_run1_300k_results.mat'), 'tuneTable', 'evalTable');

stages = r2.stages;
Hcell  = r2.stageHistory;

%% Fig 1: Learning curves (Stages 1–3)
fig1 = figure('Color', 'w', 'Position', [100 100 1240 420]);
try, theme(fig1, 'light'); end
tiledlayout(1, 3, 'TileSpacing', 'compact');
for s = 1:3
    nexttile;
    H = Hcell{s};
    if isempty(H), continue; end
    plot(H.CumSteps/1000, H.Return, 'Color', [0.76 0.78 0.82], 'LineWidth', 0.8); hold on;
    plot(H.CumSteps/1000, movmean(H.Return, 25), 'Color', [0.10 0.50 0.30], 'LineWidth', 1.9);
    grid on;
    xlabel('Cumulative steps (k)'); ylabel('Episode return');
    title(sprintf('%s (%dk steps, %.1f%% succ)', stages(s).name, round(stages(s).steps/1000), ...
        100*mean(H.Outcome == "success")));
    legend({'Episode return', '25-ep moving avg'}, 'Location', 'southeast');
end
exportgraphics(fig1, fullfile(figDir, sprintf('%s_learning_curves.png', runTag)), 'Resolution', 200);
close(fig1);

%% Fig 2: Stage-wise success rate & outcome breakdown
fig2 = figure('Color', 'w', 'Position', [100 100 780 400]);
try, theme(fig2, 'light'); end
outMat = zeros(3, 4);
for s = 1:3
    H = Hcell{s};
    if isempty(H), continue; end
    outMat(s, 1) = 100 * mean(H.Outcome == "success");
    outMat(s, 2) = 100 * mean(H.Outcome == "timeout");
    outMat(s, 3) = 100 * mean(H.Outcome == "failure (joint limit)");
    outMat(s, 4) = 100 * mean(H.Outcome == "failure (collision)");
end
b = bar(outMat, 'stacked');
b(1).FaceColor = [0.17 0.63 0.17];
b(2).FaceColor = [0.95 0.68 0.12];
b(3).FaceColor = [0.84 0.15 0.16];
b(4).FaceColor = [0.58 0.40 0.74];
xticklabels({'Stage 1', 'Stage 2', 'Stage 3'});
ylabel('Episodes (%)'); ylim([0 105]); grid on;
legend({'Success', 'Timeout', 'Joint-limit fail', 'Collision fail'}, 'Location', 'bestoutside');
title(sprintf('TD3 v2 Episode Outcomes Across Curriculum (%s)', strrep(runTag, '_', ' ')));
exportgraphics(fig2, fullfile(figDir, sprintf('%s_stage_outcomes.png', runTag)), 'Resolution', 200);
close(fig2);

%% Fig 3: Frozen Comparison — td3_run1_300k vs td3_run2 (30 unseen cases, evalSeed=2)
fig3 = figure('Color', 'w', 'Position', [100 100 1240 420]);
try, theme(fig3, 'light'); end
tiledlayout(1, 3, 'TileSpacing', 'compact');

nexttile;
T1 = r1.evalTable; T2 = r2.evalTable;
m = [100*mean(T1.Outcome=="success"), 100*mean(T1.Outcome=="timeout"), 100*mean(T1.Outcome=="failure (joint limit)"), 100*mean(T1.Outcome=="failure (collision)");
     100*mean(T2.Outcome=="success"), 100*mean(T2.Outcome=="timeout"), 100*mean(T2.Outcome=="failure (joint limit)"), 100*mean(T2.Outcome=="failure (collision)")];
b = bar(m, 'stacked');
b(1).FaceColor = [0.17 0.63 0.17];
b(2).FaceColor = [0.95 0.68 0.12];
b(3).FaceColor = [0.84 0.15 0.16];
b(4).FaceColor = [0.58 0.40 0.74];
xticklabels({'Run 1 (v1)', 'Run 2 (v2)'});
ylabel('Cases (%)'); ylim([0 105]); grid on;
title('30 Unseen Cases (evalSeed = 2)');
legend({'Success', 'Timeout', 'Joint limit', 'Collision'}, 'Location', 'southoutside', 'NumColumns', 2);

nexttile;
bar(1:2, [mean(T1.FinalPosErr_cm), mean(T2.FinalPosErr_cm)], 'FaceColor', [0.22 0.49 0.72]); hold on;
errorbar(1:2, [mean(T1.FinalPosErr_cm), mean(T2.FinalPosErr_cm)], ...
         [std(T1.FinalPosErr_cm), std(T2.FinalPosErr_cm)], 'k.', 'LineWidth', 1.4, 'CapSize', 8);
yline(2.0, 'r--', 'LineWidth', 1.5, 'Label', '2 cm tol');
xticks(1:2); xticklabels({'Run 1 (v1)', 'Run 2 (v2)'});
ylabel('Final Position Error (cm)'); grid on;
title('Final Position Error (Mean \pm SD)');

nexttile;
bar(1:2, [mean(T1.FinalOriErr_deg), mean(T2.FinalOriErr_deg)], 'FaceColor', [0.15 0.60 0.42]); hold on;
errorbar(1:2, [mean(T1.FinalOriErr_deg), mean(T2.FinalOriErr_deg)], ...
         [std(T1.FinalOriErr_deg), std(T2.FinalOriErr_deg)], 'k.', 'LineWidth', 1.4, 'CapSize', 8);
yline(10.0, 'r--', 'LineWidth', 1.5, 'Label', '10 deg tol');
xticks(1:2); xticklabels({'Run 1 (v1)', 'Run 2 (v2)'});
ylabel('Final Pointing Error (deg)'); grid on;
title('Final Pointing Error (Mean \pm SD)');

exportgraphics(fig3, fullfile(figDir, sprintf('%s_vs_run1_eval30.png', runTag)), 'Resolution', 200);
close(fig3);

%% Fig 4: Representative 3D End-Effector Paths & Error vs Step (evalSeed=2)
fig4 = figure('Color', 'w', 'Position', [100 100 1240 430]);
try, theme(fig4, 'light'); end
tiledlayout(1, 3, 'TileSpacing', 'compact');

pick = 1:min(6, numel(r2.evalTraj));
cols = lines(numel(pick));

nexttile; hold on; grid on;
for i = 1:numel(pick)
    tr = r2.evalTraj{pick(i)};
    plot(1:numel(tr.ep), 100*tr.ep, 'Color', cols(i,:), 'LineWidth', 1.5, 'DisplayName', sprintf('Case %d', pick(i)));
end
yline(2.0, 'r--', 'LineWidth', 1.3, 'DisplayName', '2 cm tol');
xlabel('Step'); ylabel('Position Error (cm)'); title('Position Error vs. Step (evalSeed = 2)');
legend('Location', 'best');

nexttile; hold on; grid on;
for i = 1:numel(pick)
    tr = r2.evalTraj{pick(i)};
    plot(1:numel(tr.th), tr.th, 'Color', cols(i,:), 'LineWidth', 1.5);
end
yline(10.0, 'r--', 'LineWidth', 1.3);
xlabel('Step'); ylabel('Pointing Error (deg)'); title('Pointing Error vs. Step (evalSeed = 2)');

nexttile; hold on; grid on; view(35, 25);
for i = 1:numel(pick)
    tr = r2.evalTraj{pick(i)};
    plot3(tr.p(:,1), tr.p(:,2), tr.p(:,3), 'Color', cols(i,:), 'LineWidth', 1.6);
    plot3(tr.pGoal(1), tr.pGoal(2), tr.pGoal(3), 'p', 'MarkerSize', 9, 'MarkerFaceColor', cols(i,:), 'MarkerEdgeColor', 'k');
end
xlabel('X (m)'); ylabel('Y (m)'); zlabel('Z (m)'); title('3D Camera TCP Paths (evalSeed = 2)');

exportgraphics(fig4, fullfile(figDir, sprintf('%s_trajectories_eval.png', runTag)), 'Resolution', 200);
close(fig4);

writetable(r2.tuneTable, fullfile(ckptDir, sprintf('%s_tune10.csv', runTag)));
writetable(r2.evalTable, fullfile(ckptDir, sprintf('%s_eval30.csv', runTag)));
fprintf('Saved all Run 2 figures and CSVs for %s.\n', runTag);
end
