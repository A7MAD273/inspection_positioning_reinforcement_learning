%% MCT464 Project - Progress 3: First Agent Trained (SAC with Curriculum - Run 4 Final)
% Team 9, task: Inspection positioning.
% Uses makeInspectionEnv.m (0.25 rad safe reset margin, 3.0x pointing weight,
% smooth joint-limit proximity penalty, checkCollision on every step).

set(0, 'DefaultFigureVisible', 'off', 'DefaultFigureColor', 'w', ...
       'DefaultAxesColor', 'w', 'DefaultAxesXColor', 'k', 'DefaultAxesYColor', 'k', 'DefaultTextColor', 'k');
rootDir = fileparts(fileparts(mfilename('fullpath')));
out     = fullfile(rootDir, 'figures');
diagDir = fullfile(rootDir, 'diagnostic_runs');
ckptDir = fullfile(rootDir, 'checkpoints');
if ~isfolder(out), mkdir(out); end
if ~isfolder(diagDir), mkdir(diagDir); end
if ~isfolder(ckptDir), mkdir(ckptDir); end

diary off;
logFile = fullfile(out, 'p3_output.txt');
if isfile(logFile), delete(logFile); end
diary(logFile);

fprintf('=== MCT464 Progress 3: SAC Curriculum Training (Run 8 - Final Rule-Compliant 300k) ===\n');
fprintf('Start time: %s | CPU cores: %d\n', char(datetime('now')), feature('numcores'));
try
    [~, sysMem] = memory;
    fprintf('System RAM: %.2f GB\n', sysMem.PhysicalMemory.Total / 1e9);
catch
end

%% ===================== PART A: Setup from Progress 1 & 2 =====================
cfg = struct('dt', 0.05, 'maxSteps', 400, 'maxIncrement', 0.01, ...
             'box', [0.30 0.65; -0.30 0.30; 0.15 0.60], ...
             'posTol', 0.02, 'oriTolDeg', 10, ...
             'qDeltaMax', 0.10, 'travelMin', 0.10, 'travelMax', 0.25, 'maxTurnDeg', 20, ...
             'resetMargin', 0.25, ...
             'trainSeed', 1, 'evalSeed', 2, 'tuningSeed', 3);

netSize.hiddenUnits = 128;
netSize.numLayers   = 2;

%% ===================== PART B: Curriculum Definition (300,000 total steps) =====================
stages = [
    struct('name', "Stage 1", 'steps',  50000, 'seed', cfg.trainSeed,      'qDeltaMax', 0.10, 'travelMin', 0.04, 'travelMax', 0.08, 'maxTurnDeg',  8, 'posTol', 0.04, 'oriTolDeg', 18)
    struct('name', "Stage 2", 'steps',  75000, 'seed', cfg.trainSeed + 10, 'qDeltaMax', 0.10, 'travelMin', 0.06, 'travelMax', 0.15, 'maxTurnDeg', 14, 'posTol', 0.03, 'oriTolDeg', 14)
    struct('name', "Stage 3", 'steps', 175000, 'seed', cfg.trainSeed + 20, 'qDeltaMax', 0.10, 'travelMin', 0.10, 'travelMax', 0.25, 'maxTurnDeg', 20, 'posTol', 0.02, 'oriTolDeg', 10)
];
assert(sum([stages.steps]) == 300000, 'Total budget must equal 300,000 steps.');

%% ===================== PART C: Build SAC Agent ([128, 128] Actor & Critics) =====================
tmpEnv  = makeInspectionEnv(cfg, []);
obsInfo = tmpEnv.obsInfo;
actInfo = tmpEnv.actInfo;

rng(cfg.trainSeed);
critic1 = buildCritic(obsInfo, actInfo, netSize.hiddenUnits);
critic2 = buildCritic(obsInfo, actInfo, netSize.hiddenUnits);
actor   = buildActor(obsInfo, actInfo, netSize.hiddenUnits);

agentOpts = rlSACAgentOptions( ...
    'SampleTime', cfg.dt, ...
    'DiscountFactor', 0.99, ...
    'MiniBatchSize', 256, ...
    'ExperienceBufferLength', 50000, ...
    'TargetSmoothFactor', 1e-3, ...
    'TargetUpdateFrequency', 1, ...
    'LearningFrequency', 1, ...
    'MaxMiniBatchPerEpoch', 1, ...
    'NumWarmStartSteps', 1000, ...
    'ResetExperienceBufferBeforeTraining', false);

agentOpts.ActorOptimizerOptions.LearnRate         = 1e-4;
agentOpts.ActorOptimizerOptions.GradientThreshold = 1.0;
for ci = 1:2
    agentOpts.CriticOptimizerOptions(ci).LearnRate         = 3e-4;
    agentOpts.CriticOptimizerOptions(ci).GradientThreshold = 1.0;
end

agent = rlSACAgent(actor, [critic1, critic2], agentOpts);
fprintf('SAC agent created: 2 hidden layers x %d units, LF=1, MaxMB=1, Buf=50k, ResetBuf=false, maxInc=%.3f, total budget = %d steps.\n', ...
    netSize.hiddenUnits, cfg.maxIncrement, sum([stages.steps]));

%% ===================== PART D: Curriculum Training =====================
stageStats   = cell(numel(stages), 1);
stageHistory = cell(numel(stages), 1);
stageTimes   = zeros(numel(stages), 1);

for s = 1:numel(stages)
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
    if s > 1
        agent.AgentOptions.NumWarmStartSteps = 256;
    end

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

    ckptFile = fullfile(ckptDir, sprintf('agent1_stage%d.mat', s));
    save(ckptFile, 'agent', 'stats', 'st');
    fprintf('--- Finished %s in %.1f s | Episodes: %d | Steps: %d | Succ: %.1f%% | Saved: %s ---\n', ...
        st.name, stageTimes(s), height(stageHistory{s}), logger.totalSteps, ...
        100*mean(stageHistory{s}.Outcome == "success"), ckptFile);
end

save(fullfile(ckptDir, 'training_stats.mat'), 'stages', 'stageStats', 'stageHistory', 'stageTimes', 'cfg', 'netSize');

%% ===================== PART E: Frozen-Policy Evaluation (10 Cases, tuningSeed = 3) =====================
fprintf('\n=== Frozen-Policy Evaluation on 10 Cases (tuningSeed = %d) ===\n', cfg.tuningSeed);
fullCfg = cfg;
fullCfg.qDeltaMax = 0.10; fullCfg.travelMin = 0.10; fullCfg.travelMax = 0.25; fullCfg.maxTurnDeg = 20;
evalEnvObj = makeInspectionEnv(fullCfg, []);

rng(cfg.tuningSeed);
tuneCases = cell(10, 1);
for k = 1:10
    [~, tuneCases{k}] = evalEnvObj.resetFcn();
end

agent.UseExplorationPolicy = false; % deterministic mean action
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

save(fullfile(ckptDir, 'p3_results.mat'), 'stages', 'stageStats', 'stageHistory', 'stageTimes', ...
     'evalTable', 'evalTraj', 'cfg', 'netSize');

%% ===================== PART F: Export Figures =====================
% Figure 1: Learning curves per curriculum stage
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
    title(sprintf('%s (%dk steps, %.1f%% succ)', stages(s).name, stages(s).steps/1000, ...
        100*mean(H.Outcome == "success")));
    legend({'Episode return', '25-ep moving avg'}, 'Location', 'southeast');
end
exportgraphics(fig1, fullfile(out, 'p3_learning_curves.png'), 'Resolution', 200);

% Figure 2: 10-case frozen-policy evaluation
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

% Figure 3: Stage-wise outcome breakdown
fig3 = figure('Color', 'w', 'Position', [100 100 760 380]);
try, theme(fig3, 'light'); end
outcomesMat = zeros(3, 4);
for s = 1:3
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
title('Training episode outcomes across curriculum stages (Run 8)');
exportgraphics(fig3, fullfile(out, 'p3_stage_outcomes.png'), 'Resolution', 200);

fprintf('End time: %s\n', char(datetime('now')));
diary off;
copyfile(logFile, fullfile(diagDir, 'run8_final_300k.txt'), 'f');
disp('PROGRESS 3 TRAINING AND EVAL DONE');

%% ===================== Helper Functions =====================
function critic = buildCritic(obsInfo, actInfo, hiddenUnits)
cLG = layerGraph([
    featureInputLayer(obsInfo.Dimension(1), 'Name', 'obs')
    concatenationLayer(1, 2, 'Name', 'cat')
    fullyConnectedLayer(hiddenUnits, 'Name', 'fc1')
    reluLayer('Name', 'relu1')
    fullyConnectedLayer(hiddenUnits, 'Name', 'fc2')
    reluLayer('Name', 'relu2')
    fullyConnectedLayer(1, 'Name', 'q')
]);
cLG = addLayers(cLG, featureInputLayer(actInfo.Dimension(1), 'Name', 'act'));
cLG = connectLayers(cLG, 'act', 'cat/in2');
critic = rlQValueFunction(dlnetwork(cLG), obsInfo, actInfo, ...
    'ObservationInputNames', 'obs', 'ActionInputNames', 'act');
end

function actor = buildActor(obsInfo, actInfo, hiddenUnits)
aLG = layerGraph([
    featureInputLayer(obsInfo.Dimension(1), 'Name', 'obs')
    fullyConnectedLayer(hiddenUnits, 'Name', 'fc1')
    reluLayer('Name', 'relu1')
    fullyConnectedLayer(hiddenUnits, 'Name', 'fc2')
    reluLayer('Name', 'trunk')
]);
aLG = addLayers(aLG, fullyConnectedLayer(actInfo.Dimension(1), 'Name', 'mean_fc'));
aLG = addLayers(aLG, [
    fullyConnectedLayer(actInfo.Dimension(1), 'Name', 'std_fc')
    softplusLayer('Name', 'std_out')
]);
aLG = connectLayers(aLG, 'trunk', 'mean_fc');
aLG = connectLayers(aLG, 'trunk', 'std_fc');
actor = rlContinuousGaussianActor(dlnetwork(aLG), obsInfo, actInfo, ...
    'ActionMeanOutputNames', 'mean_fc', ...
    'ActionStandardDeviationOutputNames', 'std_out', ...
    'ObservationInputNames', 'obs');
end

function out = runAgentSeq(agent, ls, envObj, nMax)
out = struct('r', [], 'done', [], 'ep', [], 'th', [], 'why', "timeout", ...
             'meanDq', 0, 'maxDq', 0, 'actionDiffSq', 0);
dqNorms = zeros(1, nMax);
aDiffSq = 0;
[~, ~, ev, c, d] = envObj.taskErrFcn(ls.q, ls);
obs = [ls.q'; 5.0 * ev'; c'; d'; ls.th; ls.aPrev];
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
    dqNorms(k)  = max(abs(dqApplied));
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
