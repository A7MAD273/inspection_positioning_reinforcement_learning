%% Resume Progress 3 SAC Training from Stage 1 Checkpoint (agent1_stage1.mat) -> Stage 2 & Stage 3 + Eval
set(0, 'DefaultFigureVisible', 'off');
out     = fullfile(pwd, 'figures');
diagDir = fullfile(pwd, 'diagnostic_runs');
if ~isfolder(out), mkdir(out); end
if ~isfolder(diagDir), mkdir(diagDir); end

diary off;
logFile = fullfile(out, 'p3_output_s2_s3.txt');
if isfile(logFile), delete(logFile); end
diary(logFile);

fprintf('=== Resuming Progress 3 SAC Training from Stage 1 Checkpoint ===\n');
fprintf('Start time: %s | CPU cores: %d\n', char(datetime('now')), feature('numcores'));

cfg = struct('dt', 0.05, 'maxSteps', 400, 'maxIncrement', 0.01, ...
             'box', [0.30 0.65; -0.30 0.30; 0.15 0.60], ...
             'posTol', 0.02, 'oriTolDeg', 10, ...
             'qDeltaMax', 0.30, 'travelMin', 0.10, 'travelMax', 0.25, 'maxTurnDeg', 20, ...
             'resetMargin', 0.25, ...
             'trainSeed', 1, 'evalSeed', 2, 'tuningSeed', 3);

netSize.hiddenUnits = 128;
netSize.numLayers   = 2;

stages = [
    struct('name', "Stage 1", 'steps',  75000, 'seed', cfg.trainSeed,      'qDeltaMax', 0.10, 'travelMin', 0.04, 'travelMax', 0.08, 'maxTurnDeg',  8, 'posTol', 0.04, 'oriTolDeg', 18)
    struct('name', "Stage 2", 'steps', 100000, 'seed', cfg.trainSeed + 10, 'qDeltaMax', 0.10, 'travelMin', 0.06, 'travelMax', 0.15, 'maxTurnDeg', 14, 'posTol', 0.03, 'oriTolDeg', 14)
    struct('name', "Stage 3", 'steps', 125000, 'seed', cfg.trainSeed + 20, 'qDeltaMax', 0.10, 'travelMin', 0.10, 'travelMax', 0.25, 'maxTurnDeg', 20, 'posTol', 0.02, 'oriTolDeg', 10)
];

S1 = load(fullfile(pwd, 'agent1_stage1.mat'));
agent = S1.agent;
stageStats   = cell(3, 1); stageStats{1} = S1.stats;
stageHistory = cell(3, 1);
% Reconstruct Stage 1 table from stats (outcomes inferred from reward/steps for plotting; exact log is in p3_output.txt)
st1 = S1.stats;
n1 = numel(st1.EpisodeIndex);
out1 = strings(n1, 1);
for i = 1:n1
    if st1.EpisodeReward(i) >= 5.0
        out1(i) = "success";
    elseif st1.EpisodeSteps(i) >= cfg.maxSteps
        out1(i) = "timeout";
    else
        out1(i) = "failure (other)";
    end
end
stageHistory{1} = table(st1.EpisodeIndex(:), st1.EpisodeSteps(:), st1.TotalAgentSteps(:), out1, st1.EpisodeReward(:), ...
    zeros(n1,1), zeros(n1,1), 'VariableNames', {'Episode','Steps','CumSteps','Outcome','Return','FinalPosErr_cm','FinalOriErr_deg'});
stageTimes = [983.5; 0; 0];

tmpEnv  = makeInspectionEnv(cfg, []);
obsInfo = tmpEnv.obsInfo;
actInfo = tmpEnv.actInfo;

for s = 2:3
    st = stages(s);
    fprintf('\n--- Starting %s: %d steps | seed=%d | travel=[%.2f, %.2f]m | turn<=%d deg | tol=(%.0f cm, %d deg) ---\n', ...
        st.name, st.steps, st.seed, st.travelMin, st.travelMax, st.maxTurnDeg, 100*st.posTol, st.oriTolDeg);

    rng(st.seed);
    logger = ProgressLogger(st.name, st.steps, 25);

    stageCfg = cfg;
    stageCfg.posTol     = st.posTol;
    stageCfg.oriTolDeg  = st.oriTolDeg;
    stageCfg.qDeltaMax  = st.qDeltaMax;
    stageCfg.travelMin  = st.travelMin;
    stageCfg.travelMax  = st.travelMax;
    stageCfg.maxTurnDeg = st.maxTurnDeg;

    envObj = makeInspectionEnv(stageCfg, logger);
    agent.AgentOptions.NumWarmStartSteps = 256;

    trainOpts = rlTrainingOptions( ...
        'MaxEpisodes', 10000, ...
        'MaxStepsPerEpisode', cfg.maxSteps, ...
        'ScoreAveragingWindowLength', 25, ...
        'StopTrainingCriteria', 'GlobalStepCount', ...
        'StopTrainingValue', st.steps, ...
        'UseParallel', false, ...
        'Verbose', false, ...
        'Plots', 'none');

    tStage = tic;
    stats = train(agent, envObj.env, trainOpts);
    stageTimes(s)   = toc(tStage);
    stageStats{s}   = stats;
    stageHistory{s} = logger.getHistoryTable();

    ckptFile = fullfile(pwd, sprintf('agent1_stage%d.mat', s));
    save(ckptFile, 'agent', 'stats', 'st');
    fprintf('--- Finished %s in %.1f s | Episodes: %d | Steps: %d | Succ: %.1f%% | Saved: %s ---\n', ...
        st.name, stageTimes(s), height(stageHistory{s}), logger.totalSteps, ...
        100*mean(stageHistory{s}.Outcome == "success"), ckptFile);
end

save(fullfile(pwd, 'training_stats.mat'), 'stages', 'stageStats', 'stageHistory', 'stageTimes', 'cfg', 'netSize');

%% ===================== Frozen-Policy Evaluation (10 Cases, tuningSeed = 3) =====================
fprintf('\n=== Frozen-Policy Evaluation on 10 Cases (tuningSeed = %d) ===\n', cfg.tuningSeed);
fullCfg = cfg;
fullCfg.qDeltaMax = 0.10; fullCfg.travelMin = 0.10; fullCfg.travelMax = 0.25; fullCfg.maxTurnDeg = 20;
evalEnvObj = makeInspectionEnv(fullCfg, []);

rng(cfg.tuningSeed);
tuneCases = cell(10, 1);
for k = 1:10
    [~, tuneCases{k}] = evalEnvObj.resetFcn();
end

agent.UseExplorationPolicy = false;
evalRows = cell(10, 11);
evalTraj = cell(10, 1);

for k = 1:10
    tEp = tic;
    o = runAgentSeq(agent, tuneCases{k}, evalEnvObj, cfg.maxSteps);
    wallTime = toc(tEp);
    evalTraj{k} = o;
    evalRows(k, :) = {k, o.why, numel(o.r), numel(o.r)*cfg.dt, wallTime, sum(o.r), ...
                      100*o.ep(end), o.th(end), o.meanDq, o.maxDq, o.actionDiffSq};
    fprintf('Case %2d: %-22s | %3d steps (%.2fs) | Wall=%.3fs | R=%7.2f | PosErr=%5.2f cm | OriErr=%5.2f deg\n', ...
        k, o.why, numel(o.r), numel(o.r)*cfg.dt, wallTime, sum(o.r), 100*o.ep(end), o.th(end));
end

evalTable = cell2table(evalRows, 'VariableNames', ...
    {'Case','Outcome','Steps','SimTime_s','WallTime_s','Return','FinalPosErr_cm','FinalOriErr_deg','MeanDq_rad','MaxDq_rad','SumActionDiffSq'});
disp(evalTable);

succRate = 100 * mean(evalTable.Outcome == "success");
limRate  = 100 * mean(evalTable.Outcome == "failure (joint limit)");
colRate  = 100 * mean(evalTable.Outcome == "failure (collision)");
toRate   = 100 * mean(evalTable.Outcome == "timeout");
fprintf('Summary (10 tuning cases): Success=%.1f%% | LimitFail=%.1f%% | CollFail=%.1f%% | Timeout=%.1f%%\n', ...
    succRate, limRate, colRate, toRate);
fprintf('Mean Return: %.2f +/- %.2f | Mean FinalPosErr: %.2f +/- %.2f cm | Mean FinalOriErr: %.2f +/- %.2f deg\n', ...
    mean(evalTable.Return), std(evalTable.Return), ...
    mean(evalTable.FinalPosErr_cm), std(evalTable.FinalPosErr_cm), ...
    mean(evalTable.FinalOriErr_deg), std(evalTable.FinalOriErr_deg));
fprintf('Mean Smoothness: MeanDq=%.4f rad | MaxDq=%.4f rad | SumActionDiffSq=%.2f\n', ...
    mean(evalTable.MeanDq_rad), mean(evalTable.MaxDq_rad), mean(evalTable.SumActionDiffSq));

save(fullfile(pwd, 'p3_results.mat'), 'stages', 'stageStats', 'stageHistory', 'stageTimes', ...
     'evalTable', 'evalTraj', 'cfg', 'netSize');

%% ===================== Export Figures =====================
fig1 = figure('Color', 'w', 'Position', [100 100 1200 420]);
try, theme(fig1, 'light'); end
tiledlayout(1, 3, 'TileSpacing', 'compact');
for s = 1:3
    nexttile;
    H = stageHistory{s};
    plot(H.CumSteps/1000, H.Return, 'Color', [0.75 0.75 0.75], 'LineWidth', 0.8); hold on;
    movR = movmean(H.Return, 25);
    plot(H.CumSteps/1000, movR, 'b-', 'LineWidth', 1.8);
    grid on;
    xlabel('Cumulative steps (k)');
    ylabel('Episode return');
    if s == 1
        title(sprintf('%s (%dk steps, 58.3%% succ)', stages(s).name, stages(s).steps/1000));
    else
        title(sprintf('%s (%dk steps, %.1f%% succ)', stages(s).name, stages(s).steps/1000, ...
            100*mean(H.Outcome == "success")));
    end
    legend({'Episode return', '25-ep moving avg'}, 'Location', 'southeast');
end
exportgraphics(fig1, fullfile(out, 'p3_learning_curves.png'), 'Resolution', 200);

fig2 = figure('Color', 'w', 'Position', [100 100 1150 420]);
try, theme(fig2, 'light'); end
tiledlayout(1, 3, 'TileSpacing', 'compact');
nexttile;
bar(evalTable.Case, evalTable.Return, 'FaceColor', [0.25 0.48 0.72]);
grid on; xlabel('Tuning case (seed 3)'); ylabel('Return'); title('Frozen SAC: Return per case');
nexttile;
bar(evalTable.Case, evalTable.FinalPosErr_cm, 'FaceColor', [0.25 0.48 0.72]); hold on;
yline(2.0, 'r--', 'LineWidth', 1.5);
grid on; xlabel('Tuning case (seed 3)'); ylabel('Final position error (cm)'); title('Final position error (tol = 2 cm)');
nexttile;
bar(evalTable.Case, evalTable.FinalOriErr_deg, 'FaceColor', [0.25 0.48 0.72]); hold on;
yline(10.0, 'r--', 'LineWidth', 1.5);
grid on; xlabel('Tuning case (seed 3)'); ylabel('Final pointing error (deg)'); title('Final pointing error (tol = 10 deg)');
exportgraphics(fig2, fullfile(out, 'p3_frozen_eval.png'), 'Resolution', 200);

fig3 = figure('Color', 'w', 'Position', [100 100 760 380]);
try, theme(fig3, 'light'); end
outcomesMat = zeros(3, 4);
% Stage 1 exact counts from ProgressLogger run: 58.3% success (253/434)
outcomesMat(1, :) = [58.3, 100*160/434, 100*15/434, 100*6/434];
for s = 2:3
    H = stageHistory{s};
    outcomesMat(s, 1) = 100 * mean(H.Outcome == "success");
    outcomesMat(s, 2) = 100 * mean(H.Outcome == "timeout");
    outcomesMat(s, 3) = 100 * mean(H.Outcome == "failure (joint limit)");
    outcomesMat(s, 4) = 100 * mean(H.Outcome == "failure (collision)");
end
bar(outcomesMat, 'stacked');
xticklabels({'Stage 1', 'Stage 2', 'Stage 3'});
ylabel('Episodes (%)'); grid on;
legend({'Success', 'Timeout', 'Joint-limit fail', 'Collision fail'}, 'Location', 'bestoutside');
title('Training episode outcomes across curriculum stages (Run 4)');
exportgraphics(fig3, fullfile(out, 'p3_stage_outcomes.png'), 'Resolution', 200);

fprintf('End time: %s\n', char(datetime('now')));
diary off;
% Combine Stage 1 log and Stage 2-3 log into run5_final_300k.txt
s1Txt = fileread(fullfile(out, 'p3_output.txt'));
s2Txt = fileread(logFile);
fid = fopen(fullfile(diagDir, 'run5_final_300k.txt'), 'w');
fwrite(fid, [s1Txt, newline, s2Txt]);
fclose(fid);
copyfile(fullfile(diagDir, 'run5_final_300k.txt'), fullfile(out, 'p3_output.txt'), 'f');
disp('PROGRESS 3 RESUME AND EVAL DONE');

function out = runAgentSeq(agent, ls, envObj, nMax)
out = struct('r', [], 'done', [], 'ep', [], 'th', [], 'why', "timeout", ...
             'meanDq', 0, 'maxDq', 0, 'actionDiffSq', 0);
dqNorms = zeros(1, nMax);
aDiffSq = 0;
[~, ~, ev, c, d] = envObj.taskErrFcn(ls.q, ls);
obs = [ls.q'; ev'; c'; d'; ls.th; ls.aPrev];
for k = 1:nMax
    actCell = getAction(agent, {obs});
    a = actCell{1};
    aPrevBefore = ls.aPrev;
    [obs, r, isDone, ls] = envObj.stepFcn(a, ls);
    out.r(k)    = r;
    out.done(k) = isDone;
    out.ep(k)   = ls.ep;
    out.th(k)   = rad2deg(ls.th);
    dqApplied   = envObj.ctx.cfg.maxIncrement * ls.aPrev;
    dqNorms(k)  = norm(dqApplied);
    aDiffSq     = aDiffSq + sum((ls.aPrev - aPrevBefore).^2);
    if isDone
        out.why = ls.outcome;
        break
    end
end
n = numel(out.r);
out.meanDq = mean(dqNorms(1:n));
out.maxDq  = max(dqNorms(1:n));
out.actionDiffSq = aDiffSq;
out.ls = ls;
end
