function progress4_train_td3(runTag, cfgOverrides)
%PROGRESS4_TRAIN_TD3 Train rlTD3Agent on the exact Progress 3/4 Inspection Positioning environment.
%   Strict compliance:
%     - Same makeInspectionEnv.m (Run 8 physics, reward, 24D obs with 5.0*ev', 0.25 rad reset margin)
%     - Fixed maxIncrement = 0.01 rad/step (NO IK inside RL loop)
%     - Same 300,000 total step budget: 50k (seed 1) -> 75k (seed 11) -> 175k (seed 21)
%     - Same [128, 128] ReLU actor & twin critic hidden layer sizes
%
%   Usage:
%     progress4_train_td3()                     % default full 300k Run 1
%     progress4_train_td3('pilot', struct('stageSteps', [5000 0 0]))

if nargin < 1 || isempty(runTag), runTag = 'td3_run1_300k'; end
if nargin < 2, cfgOverrides = struct(); end

set(0, 'DefaultFigureVisible', 'off', 'DefaultFigureColor', 'w', ...
       'DefaultAxesColor', 'w', 'DefaultAxesXColor', 'k', 'DefaultAxesYColor', 'k', 'DefaultTextColor', 'k');

srcDir  = fileparts(mfilename('fullpath'));
rootDir = fileparts(srcDir);
ckptDir = fullfile(rootDir, 'checkpoints');
logDir  = fullfile(rootDir, 'logs');
figDir  = fullfile(rootDir, 'figures');
if ~isfolder(ckptDir), mkdir(ckptDir); end
if ~isfolder(logDir),  mkdir(logDir);  end
if ~isfolder(figDir),  mkdir(figDir);  end

diary off;
logFile = fullfile(logDir, sprintf('%s.txt', runTag));
if isfile(logFile), delete(logFile); end
diary(logFile);

fprintf('=== MCT464 Progress 4: TD3 Curriculum Training (%s) ===\n', runTag);
fprintf('Start time: %s | CPU cores: %d\n', char(datetime('now')), feature('numcores'));
try
    [~, sysMem] = memory;
    fprintf('System RAM: %.2f GB\n', sysMem.PhysicalMemory.Total / 1e9);
catch
end

%% ===================== PART A: Shared Environment Config (Identical to Progress 3 Run 8) =====================
cfg = struct('dt', 0.05, 'maxSteps', 400, 'maxIncrement', 0.01, ...
             'box', [0.30 0.65; -0.30 0.30; 0.15 0.60], ...
             'posTol', 0.02, 'oriTolDeg', 10, ...
             'qDeltaMax', 0.10, 'travelMin', 0.10, 'travelMax', 0.25, 'maxTurnDeg', 20, ...
             'resetMargin', 0.25, ...
             'trainSeed', 1, 'evalSeed', 2, 'tuningSeed', 3);

% Default TD3 hyperparameters (can be overridden cleanly via cfgOverrides)
hp = struct( ...
    'hiddenUnits', 128, ...
    'actorLR', 1e-4, ...
    'criticLR', 3e-4, ...
    'gradThresh', 1.0, ...
    'actorL2', 1e-4, ...
    'criticL2', 1e-4, ...
    'discountFactor', 0.99, ...
    'targetSmoothFactor', 2e-3, ...
    'targetUpdateFreq', 2, ...
    'policyUpdateFreq', 2, ...
    'miniBatchSize', 256, ...
    'bufferLength', 50000, ...
    'learningFreq', 4, ...
    'maxMBPerEpoch', 1, ...
    'warmStartS1', 1000, ...
    'warmStartLater', 256, ...
    'resetBuffer', false, ...
    'targetNoiseStd', 0.15, ...
    'targetNoiseClip', 0.30, ...
    'expStdS1', 0.20, 'expMinS1', 0.05, 'expDecayS1', 2e-5, ...
    'expStdS2', 0.14, 'expMinS2', 0.04, 'expDecayS2', 2e-5, ...
    'expStdS3', 0.10, 'expMinS3', 0.01, 'expDecayS3', 1.5e-5, ...
    'stageSteps', [50000 75000 175000], ...
    'skipEval', false, ...
    'printEvery', 25);

flds = fieldnames(cfgOverrides);
for i = 1:numel(flds)
    hp.(flds{i}) = cfgOverrides.(flds{i});
end

%% ===================== PART B: Curriculum Definition (Identical to Progress 3 Run 8) =====================
stages = [
    struct('name', "Stage 1", 'steps', hp.stageSteps(1), 'seed', cfg.trainSeed,      'qDeltaMax', 0.10, 'travelMin', 0.04, 'travelMax', 0.08, 'maxTurnDeg',  8, 'posTol', 0.04, 'oriTolDeg', 18, 'expStd', hp.expStdS1, 'expMin', hp.expMinS1, 'expDecay', hp.expDecayS1)
    struct('name', "Stage 2", 'steps', hp.stageSteps(2), 'seed', cfg.trainSeed + 10, 'qDeltaMax', 0.10, 'travelMin', 0.06, 'travelMax', 0.15, 'maxTurnDeg', 14, 'posTol', 0.03, 'oriTolDeg', 14, 'expStd', hp.expStdS2, 'expMin', hp.expMinS2, 'expDecay', hp.expDecayS2)
    struct('name', "Stage 3", 'steps', hp.stageSteps(3), 'seed', cfg.trainSeed + 20, 'qDeltaMax', 0.10, 'travelMin', 0.10, 'travelMax', 0.25, 'maxTurnDeg', 20, 'posTol', 0.02, 'oriTolDeg', 10, 'expStd', hp.expStdS3, 'expMin', hp.expMinS3, 'expDecay', hp.expDecayS3)
];
if all(hp.stageSteps > 0)
    assert(sum([stages.steps]) == 300000, 'Full run total budget must equal 300,000 steps.');
end

%% ===================== PART C: Build TD3 Agent (Bounded tanh Actor + Twin Critics) =====================
tmpEnv  = makeInspectionEnv(cfg, []);
obsInfo = tmpEnv.obsInfo;
actInfo = tmpEnv.actInfo;

rng(cfg.trainSeed);
critic1 = buildCritic(obsInfo, actInfo, hp.hiddenUnits);
critic2 = buildCritic(obsInfo, actInfo, hp.hiddenUnits);
actor   = buildTD3Actor(obsInfo, actInfo, hp.hiddenUnits);

agentOpts = rlTD3AgentOptions( ...
    'SampleTime', cfg.dt, ...
    'DiscountFactor', hp.discountFactor, ...
    'MiniBatchSize', hp.miniBatchSize, ...
    'ExperienceBufferLength', hp.bufferLength, ...
    'TargetSmoothFactor', hp.targetSmoothFactor, ...
    'TargetUpdateFrequency', hp.targetUpdateFreq, ...
    'PolicyUpdateFrequency', hp.policyUpdateFreq, ...
    'LearningFrequency', hp.learningFreq, ...
    'MaxMiniBatchPerEpoch', hp.maxMBPerEpoch, ...
    'NumWarmStartSteps', hp.warmStartS1, ...
    'ResetExperienceBufferBeforeTraining', hp.resetBuffer);

agentOpts.ActorOptimizerOptions.LearnRate              = hp.actorLR;
agentOpts.ActorOptimizerOptions.GradientThreshold      = hp.gradThresh;
agentOpts.ActorOptimizerOptions.L2RegularizationFactor = hp.actorL2;
for ci = 1:2
    agentOpts.CriticOptimizerOptions(ci).LearnRate              = hp.criticLR;
    agentOpts.CriticOptimizerOptions(ci).GradientThreshold      = hp.gradThresh;
    agentOpts.CriticOptimizerOptions(ci).L2RegularizationFactor = hp.criticL2;
end

% Target policy smoothing (clipped Gaussian noise inside Bellman target)
agentOpts.TargetPolicySmoothModel.Mean              = 0;
agentOpts.TargetPolicySmoothModel.StandardDeviation = hp.targetNoiseStd;
agentOpts.TargetPolicySmoothModel.StandardDeviationMin = hp.targetNoiseStd;
agentOpts.TargetPolicySmoothModel.StandardDeviationDecayRate = 0;
agentOpts.TargetPolicySmoothModel.LowerLimit        = -hp.targetNoiseClip;
agentOpts.TargetPolicySmoothModel.UpperLimit        =  hp.targetNoiseClip;

% Exploration noise (updated per stage)
agentOpts.ExplorationModel.Mean                       = 0;
agentOpts.ExplorationModel.StandardDeviation          = hp.expStdS1;
agentOpts.ExplorationModel.StandardDeviationMin       = hp.expMinS1;
agentOpts.ExplorationModel.StandardDeviationDecayRate = hp.expDecayS1;
agentOpts.ExplorationModel.LowerLimit                 = -1.0;
agentOpts.ExplorationModel.UpperLimit                 =  1.0;

agent = rlTD3Agent(actor, [critic1, critic2], agentOpts);
fprintf('TD3 agent: 2x%d ReLU (tanh actor), ActorLR=%.1e, CriticLR=%.1e, Tau=%.1e, PolicyFreq=%d, TargetFreq=%d\n', ...
    hp.hiddenUnits, hp.actorLR, hp.criticLR, hp.targetSmoothFactor, hp.policyUpdateFreq, hp.targetUpdateFreq);
fprintf('Buffer=%d, MB=%d, LF=%d, MaxMB=%d, ResetBuf=%d, TargetNoise=(%.2f clip %.2f), TotalBudget=%d\n', ...
    hp.bufferLength, hp.miniBatchSize, hp.learningFreq, hp.maxMBPerEpoch, hp.resetBuffer, ...
    hp.targetNoiseStd, hp.targetNoiseClip, sum([stages.steps]));

%% ===================== PART D: Curriculum Training =====================
stageStats   = cell(numel(stages), 1);
stageHistory = cell(numel(stages), 1);
stageTimes   = zeros(numel(stages), 1);

for s = 1:numel(stages)
    st = stages(s);
    if st.steps <= 0, continue; end
    fprintf('\n--- Starting %s: %d steps | seed=%d | travel=[%.2f, %.2f]m | turn<=%d deg | tol=(%.0f cm, %d deg) | expStd=%.2f->%.2f ---\n', ...
        st.name, st.steps, st.seed, st.travelMin, st.travelMax, st.maxTurnDeg, ...
        100*st.posTol, st.oriTolDeg, st.expStd, st.expMin);

    rng(st.seed);
    logger = ProgressLogger(st.name, st.steps, hp.printEvery);

    stageCfg = cfg;
    stageCfg.posTol     = st.posTol;
    stageCfg.oriTolDeg  = st.oriTolDeg;
    stageCfg.qDeltaMax  = st.qDeltaMax;
    stageCfg.travelMin  = st.travelMin;
    stageCfg.travelMax  = st.travelMax;
    stageCfg.maxTurnDeg = st.maxTurnDeg;

    envObj = makeInspectionEnv(stageCfg, logger);

    % Configure per-stage exploration noise & warm start
    agent.AgentOptions.ExplorationModel.StandardDeviation          = st.expStd;
    agent.AgentOptions.ExplorationModel.StandardDeviationMin       = st.expMin;
    agent.AgentOptions.ExplorationModel.StandardDeviationDecayRate = st.expDecay;
    if s > 1
        agent.AgentOptions.NumWarmStartSteps = hp.warmStartLater;
    end

    trainOpts = rlTrainingOptions( ...
        'MaxEpisodes', 15000, ...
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

    ckptFile = fullfile(ckptDir, sprintf('%s_stage%d.mat', runTag, s));
    save(ckptFile, 'agent', 'stats', 'st', 'hp', 'cfg');
    fprintf('--- Finished %s in %.1f s (%.1f steps/s) | Episodes: %d | Steps: %d | Succ: %.1f%% | Saved: %s ---\n', ...
        st.name, stageTimes(s), logger.totalSteps / max(stageTimes(s), 1e-3), ...
        height(stageHistory{s}), logger.totalSteps, ...
        100*mean(stageHistory{s}.Outcome == "success"), ckptFile);
end

fprintf('\nTotal training wall time: %.1f s (%.1f min)\n', sum(stageTimes), sum(stageTimes)/60);

%% ===================== PART E: Frozen Evaluations (tuningSeed=3 & evalSeed=2) =====================
if ~hp.skipEval
    fullCfg = cfg;
    evalEnvObj = makeInspectionEnv(fullCfg, []);
    agent.UseExplorationPolicy = false;

    % 10 tuning cases (tuningSeed = 3)
    rng(cfg.tuningSeed);
    tuneCases = cell(10, 1);
    for k = 1:10
        [~, tuneCases{k}] = evalEnvObj.resetFcn();
    end
    fprintf('\n=== Frozen TD3 Evaluation on 10 Tuning Cases (tuningSeed = %d) ===\n', cfg.tuningSeed);
    [tuneTable, tuneTraj] = evalRLAgent(agent, tuneCases, evalEnvObj, cfg);
    printSummary(sprintf('%s (10 tune, seed 3)', runTag), tuneTable);

    % 30 unseen eval cases (evalSeed = 2)
    rng(cfg.evalSeed);
    evalCases = cell(30, 1);
    for k = 1:30
        [~, evalCases{k}] = evalEnvObj.resetFcn();
    end
    fprintf('\n=== Frozen TD3 Evaluation on 30 Unseen Cases (evalSeed = %d) ===\n', cfg.evalSeed);
    [evalTable, evalTraj] = evalRLAgent(agent, evalCases, evalEnvObj, cfg);
    printSummary(sprintf('%s (30 eval, seed 2)', runTag), evalTable);

    save(fullfile(ckptDir, sprintf('%s_results.mat', runTag)), ...
        'stages', 'stageStats', 'stageHistory', 'stageTimes', ...
        'tuneTable', 'tuneTraj', 'evalTable', 'evalTraj', 'cfg', 'hp');
else
    save(fullfile(ckptDir, sprintf('%s_results.mat', runTag)), ...
        'stages', 'stageStats', 'stageHistory', 'stageTimes', 'cfg', 'hp');
end

fprintf('End time: %s\n', char(datetime('now')));
diary off;
end

%% ==================== Helper Functions ====================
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

function actor = buildTD3Actor(obsInfo, actInfo, hiddenUnits)
% Bounded deterministic actor with tanh output layer in [-1, 1]
% Prevents unbounded logit saturation observed in SAC Run 1-8.
aNet = [
    featureInputLayer(obsInfo.Dimension(1), 'Name', 'obs')
    fullyConnectedLayer(hiddenUnits, 'Name', 'fc1')
    reluLayer('Name', 'relu1')
    fullyConnectedLayer(hiddenUnits, 'Name', 'fc2')
    reluLayer('Name', 'relu2')
    fullyConnectedLayer(actInfo.Dimension(1), 'Name', 'act_fc')
    tanhLayer('Name', 'act_out')
];
actor = rlContinuousDeterministicActor(dlnetwork(aNet), obsInfo, actInfo, ...
    'ObservationInputNames', 'obs');
end

function [T, trajs] = evalRLAgent(agent, cases, envObj, cfg)
n = numel(cases);
rows  = cell(n, 13);
trajs = cell(n, 1);

for k = 1:n
    ls = cases{k};
    tEp = tic;
    [~, ~, ev, c, d] = envObj.taskErrFcn(ls.q, ls);
    obs = [ls.q'; 5.0 * ev'; c'; d'; ls.th; ls.aPrev];

    rLog  = zeros(1, cfg.maxSteps);
    epLog = zeros(1, cfg.maxSteps);
    thLog = zeros(1, cfg.maxSteps);
    pLog  = zeros(cfg.maxSteps, 3);
    dqInf = zeros(1, cfg.maxSteps);
    dqL2  = zeros(1, cfg.maxSteps);
    aDiffSq = 0;
    why = "timeout";
    stepsTaken = cfg.maxSteps;

    for t = 1:cfg.maxSteps
        actCell = getAction(agent, {obs});
        a = actCell{1};
        aPrevBefore = ls.aPrev;
        [obs, r, isDone, ls] = envObj.stepFcn(a, ls);
        Tcur = getTransform(envObj.ctx.robot, [ls.q envObj.ctx.g envObj.ctx.g], envObj.ctx.ee);
        pLog(t, :) = (Tcur(1:3, 4) + envObj.ctx.off * Tcur(1:3, 3))';
        rLog(t)  = r;
        epLog(t) = ls.ep;
        thLog(t) = rad2deg(ls.th);
        dqApplied = cfg.maxIncrement * ls.aPrev;
        dqInf(t)  = max(abs(dqApplied));
        dqL2(t)   = norm(dqApplied);
        aDiffSq   = aDiffSq + sum((ls.aPrev - aPrevBefore).^2);
        if isDone
            why = ls.outcome;
            stepsTaken = t;
            break
        end
    end
    wallTime = toc(tEp);
    trajs{k} = struct('r', rLog(1:stepsTaken), 'ep', epLog(1:stepsTaken), ...
                      'th', thLog(1:stepsTaken), 'p', pLog(1:stepsTaken, :), ...
                      'why', why, 'pGoal', ls.pGoal);
    rows(k, :) = {k, why, stepsTaken, stepsTaken*cfg.dt, wallTime, sum(rLog(1:stepsTaken)), ...
                  100*epLog(stepsTaken), thLog(stepsTaken), ...
                  mean(dqInf(1:stepsTaken)), max(dqInf(1:stepsTaken)), ...
                  mean(dqL2(1:stepsTaken)), max(dqL2(1:stepsTaken)), aDiffSq};
    fprintf('  Case %2d: %-22s | %3d steps (%5.2fs) | Wall=%.3fs | R=%6.2f | Pos=%5.2f cm | Ori=%5.2f deg | Peak|dq|=%.4f\n', ...
        k, why, stepsTaken, stepsTaken*cfg.dt, wallTime, sum(rLog(1:stepsTaken)), ...
        100*epLog(stepsTaken), thLog(stepsTaken), max(dqInf(1:stepsTaken)));
end

T = cell2table(rows, 'VariableNames', ...
    {'Case','Outcome','Steps','SimTime_s','WallTime_s','Return', ...
     'FinalPosErr_cm','FinalOriErr_deg','MeanDqInf_rad','MaxDqInf_rad', ...
     'MeanDqL2_rad','MaxDqL2_rad','SumActionDiffSq'});
end

function printSummary(label, T)
succ = 100 * mean(T.Outcome == "success");
lim  = 100 * mean(T.Outcome == "failure (joint limit)");
col  = 100 * mean(T.Outcome == "failure (collision)");
to   = 100 * mean(T.Outcome == "timeout");
fprintf('SUMMARY [%s]: Succ=%.1f%% | Lim=%.1f%% | Col=%.1f%% | TO=%.1f%%\n', label, succ, lim, col, to);
fprintf('  Return: %.2f +/- %.2f | PosErr: %.2f +/- %.2f cm | OriErr: %.2f +/- %.2f deg\n', ...
    mean(T.Return), std(T.Return), mean(T.FinalPosErr_cm), std(T.FinalPosErr_cm), ...
    mean(T.FinalOriErr_deg), std(T.FinalOriErr_deg));
fprintf('  Steps: %.1f +/- %.1f | SimTime: %.2f +/- %.2f s | WallTime: %.3f +/- %.3f s\n', ...
    mean(T.Steps), std(T.Steps), mean(T.SimTime_s), std(T.SimTime_s), ...
    mean(T.WallTime_s), std(T.WallTime_s));
fprintf('  Per-joint |dq|: mean=%.4f, peak=%.4f rad | L2 ||dq||: mean=%.4f, peak=%.4f rad | SumActionDiffSq=%.2f\n', ...
    mean(T.MeanDqInf_rad), max(T.MaxDqInf_rad), mean(T.MeanDqL2_rad), max(T.MaxDqL2_rad), mean(T.SumActionDiffSq));
end
