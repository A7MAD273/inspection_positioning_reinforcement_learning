function progress4_plot_and_compare(td3RunTag)
%PROGRESS4_PLOT_AND_COMPARE Generate all Progress 4 high-resolution figures and summary tables.
if nargin < 1 || isempty(td3RunTag), td3RunTag = 'td3_run1_300k'; end

set(0, 'DefaultFigureVisible', 'off', 'DefaultFigureColor', 'w', ...
       'DefaultAxesColor', 'w', 'DefaultAxesXColor', 'k', 'DefaultAxesYColor', 'k', 'DefaultTextColor', 'k');

srcDir  = fileparts(mfilename('fullpath'));
rootDir = fileparts(srcDir);
projDir = fileparts(rootDir);
ckptDir = fullfile(rootDir, 'checkpoints');
figDir  = fullfile(rootDir, 'figures');
if ~isfolder(figDir), mkdir(figDir); end

% Load TD3 results
td3Data = load(fullfile(ckptDir, sprintf('%s_results.mat', td3RunTag)));
% Load IK & SAC 30-case eval results
baseData = load(fullfile(ckptDir, 'ik_and_sac_eval.mat'));
% Load Progress 3 SAC training history
sacTrain = load(fullfile(projDir, 'Progress 3', 'checkpoints', 'p3_results.mat'), 'stages', 'stageHistory', 'stageTimes');

stages = td3Data.stages;
td3H   = td3Data.stageHistory;
sacH   = sacTrain.stageHistory;

td3Eval = td3Data.evalTable;
sacEval = baseData.sacEvalTable;
ikEval  = baseData.ikEvalTable;

%% ===================== Fig 1: TD3 Learning Curves (Stages 1–3) =====================
fig1 = figure('Color', 'w', 'Position', [100 100 1240 420]);
try, theme(fig1, 'light'); end
tiledlayout(1, 3, 'TileSpacing', 'compact');
for s = 1:3
    nexttile;
    H = td3H{s};
    plot(H.CumSteps/1000, H.Return, 'Color', [0.76 0.78 0.82], 'LineWidth', 0.8); hold on;
    plot(H.CumSteps/1000, movmean(H.Return, 25), 'Color', [0.12 0.46 0.71], 'LineWidth', 1.9);
    grid on;
    xlabel('Cumulative steps (k)');
    ylabel('Episode return');
    title(sprintf('%s (%dk steps, %.1f%% succ)', stages(s).name, stages(s).steps/1000, ...
        100*mean(H.Outcome == "success")));
    legend({'Episode return', '25-ep moving avg'}, 'Location', 'southeast');
end
exportgraphics(fig1, fullfile(figDir, 'p4_td3_learning_curves.png'), 'Resolution', 200);
close(fig1);

%% ===================== Fig 2: TD3 Stage Outcome Breakdown =====================
fig2 = figure('Color', 'w', 'Position', [100 100 780 400]);
try, theme(fig2, 'light'); end
outMat = zeros(3, 4);
for s = 1:3
    H = td3H{s};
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
title(sprintf('TD3 Training Episode Outcomes Across Curriculum Stages (%s)', strrep(td3RunTag, '_', ' ')));
exportgraphics(fig2, fullfile(figDir, 'p4_td3_stage_outcomes.png'), 'Resolution', 200);
close(fig2);

%% ===================== Fig 3: 3-Way Comparison on 30 Unseen Cases (evalSeed = 2) =====================
fig3 = figure('Color', 'w', 'Position', [100 100 1280 430]);
try, theme(fig3, 'light'); end
tiledlayout(1, 3, 'TileSpacing', 'compact');

% Panel A: Outcome breakdown
nexttile;
evalTables = {sacEval, td3Eval, ikEval};
evalMat = zeros(3, 4);
for i = 1:3
    T = evalTables{i};
    evalMat(i, 1) = 100 * mean(T.Outcome == "success");
    evalMat(i, 2) = 100 * mean(T.Outcome == "timeout");
    evalMat(i, 3) = 100 * mean(T.Outcome == "failure (joint limit)");
    evalMat(i, 4) = 100 * mean(T.Outcome == "failure (collision)");
end
b = bar(evalMat, 'stacked');
b(1).FaceColor = [0.17 0.63 0.17];
b(2).FaceColor = [0.95 0.68 0.12];
b(3).FaceColor = [0.84 0.15 0.16];
b(4).FaceColor = [0.58 0.40 0.74];
xticklabels({'SAC (P3)', 'TD3 (P4)', 'Adapted IK'});
ylabel('Cases (%)'); ylim([0 105]); grid on;
title('Outcome Breakdown (30 Unseen Cases)');
legend({'Success', 'Timeout', 'Joint limit', 'Collision'}, 'Location', 'southoutside', 'NumColumns', 2);

% Panel B: Final Position Error (mean +/- SD)
nexttile;
posMeans = cellfun(@(T) mean(T.FinalPosErr_cm), evalTables);
posSDs   = cellfun(@(T) std(T.FinalPosErr_cm), evalTables);
bar(1:3, posMeans, 'FaceColor', [0.22 0.49 0.72]); hold on;
errorbar(1:3, posMeans, posSDs, 'k.', 'LineWidth', 1.4, 'CapSize', 8);
yline(2.0, 'r--', 'LineWidth', 1.5, 'Label', '2 cm tol');
xticks(1:3); xticklabels({'SAC (P3)', 'TD3 (P4)', 'Adapted IK'});
ylabel('Final Position Error (cm)'); grid on;
title('Final Position Error (Mean \pm SD)');

% Panel C: Final Pointing Error (mean +/- SD)
nexttile;
oriMeans = cellfun(@(T) mean(T.FinalOriErr_deg), evalTables);
oriSDs   = cellfun(@(T) std(T.FinalOriErr_deg), evalTables);
bar(1:3, oriMeans, 'FaceColor', [0.15 0.60 0.42]); hold on;
errorbar(1:3, oriMeans, oriSDs, 'k.', 'LineWidth', 1.4, 'CapSize', 8);
yline(10.0, 'r--', 'LineWidth', 1.5, 'Label', '10 deg tol');
xticks(1:3); xticklabels({'SAC (P3)', 'TD3 (P4)', 'Adapted IK'});
ylabel('Final Pointing Error (deg)'); grid on;
title('Final Pointing Error (Mean \pm SD)');

exportgraphics(fig3, fullfile(figDir, 'p4_eval_comparison_30cases.png'), 'Resolution', 200);
close(fig3);

%% ===================== Fig 4: Per-Case Error Comparison (30 Unseen Cases) =====================
fig4 = figure('Color', 'w', 'Position', [100 100 1280 560]);
try, theme(fig4, 'light'); end
tiledlayout(2, 1, 'TileSpacing', 'compact');

nexttile;
b = bar(1:30, [sacEval.FinalPosErr_cm, td3Eval.FinalPosErr_cm, ikEval.FinalPosErr_cm], 'grouped');
b(1).FaceColor = [0.55 0.55 0.62];
b(2).FaceColor = [0.12 0.46 0.71];
b(3).FaceColor = [0.17 0.63 0.17];
hold on; yline(2.0, 'r--', 'LineWidth', 1.3);
ylabel('Pos Error (cm)'); grid on;
title('Per-Case Final Position Error Across 30 Unseen Cases (evalSeed = 2, tol = 2 cm)');
legend({'SAC (P3)', 'TD3 (P4)', 'Adapted IK', '2 cm tol'}, 'Location', 'northeast', 'NumColumns', 4);

nexttile;
b = bar(1:30, [sacEval.FinalOriErr_deg, td3Eval.FinalOriErr_deg, ikEval.FinalOriErr_deg], 'grouped');
b(1).FaceColor = [0.55 0.55 0.62];
b(2).FaceColor = [0.12 0.46 0.71];
b(3).FaceColor = [0.17 0.63 0.17];
hold on; yline(10.0, 'r--', 'LineWidth', 1.3);
ylim([0 175]); % leave headroom above max error (152.5 deg) so bars do not clip under legend
xlabel('Evaluation Case Index (evalSeed = 2)');
ylabel('Pointing Error (deg)'); grid on;
title('Per-Case Final Pointing Error Across 30 Unseen Cases (evalSeed = 2, tol = 10^\circ)');
legend({'SAC (P3)', 'TD3 (P4)', 'Adapted IK', '10 deg tol'}, 'Location', 'northeast', 'NumColumns', 4);

exportgraphics(fig4, fullfile(figDir, 'p4_per_case_errors_30.png'), 'Resolution', 200);
close(fig4);

%% ===================== Fig 5: Representative Trajectory & Error vs Step =====================
% Pick the best TD3 case (smallest final pos error) and Case 19 (where SAC succeeded)
[~, bestTd3Idx] = min(td3Eval.FinalPosErr_cm);
pickCases = unique([bestTd3Idx, 19], 'stable'); % 'stable' keeps bestTd3Idx first instead of sorting ascending
if numel(pickCases) == 1, pickCases = [bestTd3Idx, 1]; end

fig5 = figure('Color', 'w', 'Position', [100 100 1240 430]);
try, theme(fig5, 'light'); end
tiledlayout(1, 3, 'TileSpacing', 'compact');

ci = pickCases(1);
tSac = baseData.sacEvalTraj{ci};
tTd3 = td3Data.evalTraj{ci};
tIk  = baseData.ikEvalTraj{ci};

nexttile;
plot(1:numel(tSac.ep), 100*tSac.ep, 'Color', [0.50 0.50 0.55], 'LineWidth', 1.4); hold on;
plot(1:numel(tTd3.ep), 100*tTd3.ep, 'Color', [0.12 0.46 0.71], 'LineWidth', 1.8);
plot(1:numel(tIk.ep),  100*tIk.ep,  'Color', [0.17 0.63 0.17], 'LineWidth', 1.8);
yline(2.0, 'r--', 'LineWidth', 1.2);
grid on; xlabel('Step'); ylabel('Position Error (cm)');
title(sprintf('Case %d: Position Error vs. Step', ci));
legend({sprintf('SAC (%s)', tSac.why), sprintf('TD3 (%s)', tTd3.why), sprintf('IK (%s)', tIk.why)}, 'Location', 'best');

nexttile;
plot(1:numel(tSac.th), tSac.th, 'Color', [0.50 0.50 0.55], 'LineWidth', 1.4); hold on;
plot(1:numel(tTd3.th), tTd3.th, 'Color', [0.12 0.46 0.71], 'LineWidth', 1.8);
plot(1:numel(tIk.th),  tIk.th,  'Color', [0.17 0.63 0.17], 'LineWidth', 1.8);
yline(10.0, 'r--', 'LineWidth', 1.2);
grid on; xlabel('Step'); ylabel('Pointing Error (deg)');
title(sprintf('Case %d: Pointing Error vs. Step', ci));
legend({'SAC', 'TD3', 'IK'}, 'Location', 'best');

nexttile;
plot3(tSac.p(:,1), tSac.p(:,2), tSac.p(:,3), 'Color', [0.50 0.50 0.55], 'LineWidth', 1.3); hold on;
plot3(tTd3.p(:,1), tTd3.p(:,2), tTd3.p(:,3), 'Color', [0.12 0.46 0.71], 'LineWidth', 1.8);
plot3(tIk.p(:,1),  tIk.p(:,2),  tIk.p(:,3),  'Color', [0.17 0.63 0.17], 'LineWidth', 1.8);
plot3(tIk.pGoal(1), tIk.pGoal(2), tIk.pGoal(3), 'rp', 'MarkerSize', 12, 'MarkerFaceColor', 'r');
grid on; view(35, 25);
xlabel('X (m)'); ylabel('Y (m)'); zlabel('Z (m)');
title(sprintf('Case %d: 3D Camera TCP Trajectory', ci));
legend({'SAC', 'TD3', 'IK', 'Goal TCP'}, 'Location', 'best');

exportgraphics(fig5, fullfile(figDir, 'p4_trajectory_error_vs_step.png'), 'Resolution', 200);
close(fig5);

%% ===================== Fig 6: SAC (Run 8) vs TD3 Training Progression =====================
fig6 = figure('Color', 'w', 'Position', [100 100 900 420]);
try, theme(fig6, 'light'); end
sacMetrics = [ ...
    100*mean(sacH{1}.Outcome=="success"), ...
    100*mean(sacH{2}.Outcome=="success"), ...
    100*mean(sacH{3}.Outcome=="success"), ...
    max(movmean(double(sacH{3}.Outcome=="success"), 25))*100 ];
td3Metrics = [ ...
    100*mean(td3H{1}.Outcome=="success"), ...
    100*mean(td3H{2}.Outcome=="success"), ...
    100*mean(td3H{3}.Outcome=="success"), ...
    max(movmean(double(td3H{3}.Outcome=="success"), 25))*100 ];
b = bar([sacMetrics; td3Metrics]', 'grouped');
b(1).FaceColor = [0.55 0.55 0.62];
b(2).FaceColor = [0.12 0.46 0.71];
xticklabels({'Stage 1 Overall', 'Stage 2 Overall', 'Stage 3 Overall', 'Stage 3 Peak (25-ep)'});
ylabel('Training Success Rate (%)'); ylim([0 max([sacMetrics, td3Metrics, 20])*1.25]); grid on;
legend({'SAC (Progress 3, Run 8)', 'TD3 (Progress 4)'}, 'Location', 'northeast');
title('Curriculum Training Success Rate: SAC vs. TD3 (300k Steps, Identical Env & Seeds)');
exportgraphics(fig6, fullfile(figDir, 'p4_sac_vs_td3_stage_progression.png'), 'Resolution', 200);
close(fig6);

%% Save clean summary CSVs for report generation
writetable(sacEval, fullfile(ckptDir, 'eval30_sac.csv'));
writetable(td3Eval, fullfile(ckptDir, 'eval30_td3.csv'));
writetable(ikEval,  fullfile(ckptDir, 'eval30_ik.csv'));
writetable(td3Data.tuneTable, fullfile(ckptDir, 'tune10_td3.csv'));

fprintf('Saved all 6 Progress 4 figures to %s\n', figDir);
fprintf('Saved CSV comparison tables to %s\n', ckptDir);
end
