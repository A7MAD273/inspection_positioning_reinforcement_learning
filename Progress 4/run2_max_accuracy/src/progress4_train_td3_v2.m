function progress4_train_td3_v2(runTag, overrides)
%PROGRESS4_TRAIN_TD3_V2 Train redesigned TD3 (Team 8 100%-success recipe) on makeInspectionEnv_v2.
%   Outputs isolated inside Progress 4/run2_max_accuracy/.
%   Preserves ALL strict constraints:
%     - 7-DoF Franka Panda, 0.1034 m TCP offset, 2 cm / 10 deg tolerances
%     - maxIncrement = 0.01 rad/step per joint, NO IK inside RL loop
%     - Exhaustive self-collision check every step
%     - Frozen evaluations on tuningSeed = 3 (10 cases) & evalSeed = 2 (30 cases)

if nargin < 1 || isempty(runTag), runTag = 'td3_run2_100pct'; end
if nargin < 2, overrides = struct(); end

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

fprintf('=== MCT464 Progress 4 (Run 2 Max Accuracy): TD3 v2 (%s) ===\n', runTag);
fprintf('Start time: %s | CPU cores: %d\n', char(datetime('now')), feature('numcores'));

%% ===================== Shared Physical Config =====================
cfg = struct('dt', 0.05, 'maxSteps', 400, 'maxIncrement', 0.01, ...
             'box', [0.30 0.65; -0.30 0.30; 0.15 0.60], ...
             'posTol', 0.02, 'oriTolDeg', 10, ...
             'qDeltaMax', 0.10, 'travelMin', 0.10, 'travelMax', 0.25, 'maxTurnDeg', 20, ...
             'resetSpread', 0.30, 'limitMargin', 0.15, ...
             'posProgW', 50.0, 'oriProgW', 15.0, ...
             'marginW', 0.50, 'effortW', 0.35, 'smoothW', 3.50, 'singW', 0.50, ...
             'timeCost', 0.05, 'succBonus', 100.0, 'failPenalty', 100.0, ...
             'trainSeed', 1, 'evalSeed', 2, 'tuningSeed', 3);

%% ===================== TD3 v2 Hyperparameters (Scaled to 0.01 rad) =====================
hp = struct( ...
    'hiddenUnits', 128, ...
    'actorLR', 1e-4, ...
    'criticLR', 3e-4, ...
    'gradThresh', 1.0, ...
    'actorL2', 2e-3, ... % stronger actor L2 decay prevents pre-tanh logit explosion (+-10 bang-bang)
    'criticL2', 1e-4, ...
    'discountFactor', 0.99, ...
    'targetSmoothFactor', 0.005, ...
    'targetUpdateFreq', 2, ...
    'policyUpdateFreq', 2, ...
    'miniBatchSize', 256, ...
    'bufferLength', 1e6, ...
    'learningFreq', 2, ...
    'maxMBPerEpoch', 1, ...
    'warmStartS1', 1000, ...
    'warmStartLater', 256, ...
    'resetBuffer', false, ...
    'targetNoiseStd', 0.002, ...
    'targetNoiseClip', 0.005, ...
    'expStdS1', 0.003, 'expMinS1', 0.0010, 'expDecayS1', 2e-5, ...
    'expStdS2', 0.002, 'expMinS2', 0.0007, 'expDecayS2', 2e-5, ...
    'expStdS3', 0.0015,'expMinS3', 0.0005, 'expDecayS3', 1.5e-5, ...
    'stageSteps', [80000 60000 160000], ...
    'resumeFrom', '', ...
    'skipEval', false, ...
    'printEvery', 25);

flds = fieldnames(overrides);
for i = 1:numel(flds)
    if isfield(cfg, flds{i})
        cfg.(flds{i}) = overrides.(flds{i});
    else
        hp.(flds{i}) = overrides.(flds{i});
    end
end

%% ===================== Back-Loaded Curriculum =====================
stages = [
    struct('name', "Stage 1", 'steps', hp.stageSteps(1), 'seed', cfg.trainSeed,      'qDeltaMax', 0.06, 'travelMin', 0.01, 'travelMax', 0.05, 'maxTurnDeg',  8, 'posTol', 0.03, 'oriTolDeg', 14, 'expStd', hp.expStdS1, 'expMin', hp.expMinS1, 'expDecay', hp.expDecayS1)
    struct('name', "Stage 2", 'steps', hp.stageSteps(2), 'seed', cfg.trainSeed + 10, 'qDeltaMax', 0.08, 'travelMin', 0.05, 'travelMax', 0.14, 'maxTurnDeg', 14, 'posTol', 0.025,'oriTolDeg', 12, 'expStd', hp.expStdS2, 'expMin', hp.expMinS2, 'expDecay', hp.expDecayS2)
    struct('name', "Stage 3", 'steps', hp.stageSteps(3), 'seed', cfg.trainSeed + 20, 'qDeltaMax', 0.10, 'travelMin', 0.10, 'travelMax', 0.25, 'maxTurnDeg', 20, 'posTol', 0.02, 'oriTolDeg', 10, 'expStd', hp.expStdS3, 'expMin', hp.expMinS3, 'expDecay', hp.expDecayS3)
];

%% ===================== Build or Resume TD3 Agent =====================
tmpEnv  = makeInspectionEnv_v2(cfg, []);
obsInfo = tmpEnv.obsInfo;
actInfo = tmpEnv.actInfo;

if ~isempty(hp.resumeFrom)
    fprintf('Resuming agent & 1M replay buffer from: %s\n', hp.resumeFrom);
    S = load(hp.resumeFrom, 'agent');
    agent = S.agent;
else
    rng(cfg.trainSeed);
    critic1 = buildCritic(obsInfo, actInfo, hp.hiddenUnits);
    critic2 = buildCritic(obsInfo, actInfo, hp.hiddenUnits);
    actor   = buildTD3ActorRad(obsInfo, actInfo, hp.hiddenUnits, cfg.maxIncrement);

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

    % Set StandardDeviationMin BEFORE StandardDeviation to avoid MATLAB warnings
    agentOpts.TargetPolicySmoothModel.Mean                       = 0;
    agentOpts.TargetPolicySmoothModel.StandardDeviationMin       = hp.targetNoiseStd;
    agentOpts.TargetPolicySmoothModel.StandardDeviation          = hp.targetNoiseStd;
    agentOpts.TargetPolicySmoothModel.StandardDeviationDecayRate = 0;
    agentOpts.TargetPolicySmoothModel.LowerLimit                 = -hp.targetNoiseClip;
    agentOpts.TargetPolicySmoothModel.UpperLimit                 =  hp.targetNoiseClip;

    agentOpts.ExplorationModel.Mean                       = 0;
    agentOpts.ExplorationModel.StandardDeviationMin       = hp.expMinS1;
    agentOpts.ExplorationModel.StandardDeviation          = hp.expStdS1;
    agentOpts.ExplorationModel.StandardDeviationDecayRate = hp.expDecayS1;
    agentOpts.ExplorationModel.LowerLimit                 = -cfg.maxIncrement;
    agentOpts.ExplorationModel.UpperLimit                 =  cfg.maxIncrement;

    agent = rlTD3Agent(actor, [critic1, critic2], agentOpts);
end

fprintf('TD3 v2: 2x%d ReLU (tanh->0.01 rad), ActorLR=%.1e, CriticLR=%.1e, Tau=%.3f, PolicyFreq=%d, LF=%d, Buf=%.0e, MB=%d\n', ...
    hp.hiddenUnits, hp.actorLR, hp.criticLR, hp.targetSmoothFactor, hp.policyUpdateFreq, ...
    hp.learningFreq, hp.bufferLength, hp.miniBatchSize);
fprintf('Reward: pos=%.0f, ori=%.0f, time=-%.2f, margin=-%.2f (0.15rad), effort=-%.2f, smooth=-%.2f, sing=-%.2f, term=+%.0f/-%.0f/0\n', ...
    cfg.posProgW, cfg.oriProgW, cfg.timeCost, cfg.marginW, cfg.effortW, cfg.smoothW, cfg.singW, cfg.succBonus, cfg.failPenalty);

%% ===================== Curriculum Training Loop =====================
stageStats   = cell(numel(stages), 1);
stageHistory = cell(numel(stages), 1);
stageTimes   = zeros(numel(stages), 1);

for s = 1:numel(stages)
    st = stages(s);
    if st.steps <= 0, continue; end
    fprintf('\n--- Starting %s: %d steps | seed=%d | travel=[%.2f, %.2f]m | turn<=%d deg | tol=(%.1f cm, %d deg) | expStd=%.4f->%.4f rad ---\n', ...
        st.name, st.steps, st.seed, st.travelMin, st.travelMax, st.maxTurnDeg, ...
        100*st.posTol, st.oriTolDeg, st.expStd, st.expMin);

    rng(st.seed);
    logger = ProgressLogger_v2(st.name, st.steps, hp.printEvery);

    stageCfg = cfg;
    stageCfg.posTol     = st.posTol;
    stageCfg.oriTolDeg  = st.oriTolDeg;
    stageCfg.qDeltaMax  = st.qDeltaMax;
    stageCfg.travelMin  = st.travelMin;
    stageCfg.travelMax  = st.travelMax;
    stageCfg.maxTurnDeg = st.maxTurnDeg;

    envObj = makeInspectionEnv_v2(stageCfg, logger);

    % Always set Min BEFORE Initial std to avoid warnings
    agent.AgentOptions.ExplorationModel.StandardDeviationMin       = st.expMin;
    agent.AgentOptions.ExplorationModel.StandardDeviation          = st.expStd;
    agent.AgentOptions.ExplorationModel.StandardDeviationDecayRate = st.expDecay;
    if s > 1 || ~isempty(hp.resumeFrom)
        agent.AgentOptions.NumWarmStartSteps = hp.warmStartLater;
    end
    agent.AgentOptions.ResetExperienceBufferBeforeTraining = false;

    trainOpts = rlTrainingOptions( ...
        'MaxEpisodes', 25000, ...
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

%% ===================== Frozen Evaluations (tuningSeed=3 & evalSeed=2) =====================
if ~hp.skipEval
    fullCfg = cfg;
    evalEnvObj = makeInspectionEnv_v2(fullCfg, []);
    agent.UseExplorationPolicy = false;

    rng(cfg.tuningSeed);
    tuneCases = cell(10, 1);
    for k = 1:10
        [~, tuneCases{k}] = evalEnvObj.resetFcn();
    end
    fprintf('\n=== Frozen Evaluation on 10 Tuning Cases (tuningSeed = %d, v2 env) ===\n', cfg.tuningSeed);
    [tuneTable, tuneTraj] = evalAgent(agent, tuneCases, evalEnvObj, cfg);
    printSummary(sprintf('%s (10 tune, seed 3)', runTag), tuneTable);

    rng(cfg.evalSeed);
    evalCases = cell(30, 1);
    for k = 1:30
        [~, evalCases{k}] = evalEnvObj.resetFcn();
    end
    fprintf('\n=== Frozen Evaluation on 30 Unseen Cases (evalSeed = %d, v2 env) ===\n', cfg.evalSeed);
    [evalTable, evalTraj] = evalAgent(agent, evalCases, evalEnvObj, cfg);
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

function actor = buildTD3ActorRad(obsInfo, actInfo, hiddenUnits, maxInc)
aNet = [
    featureInputLayer(obsInfo.Dimension(1), 'Name', 'obs')
    fullyConnectedLayer(hiddenUnits, 'Name', 'fc1')
    reluLayer('Name', 'relu1')
    fullyConnectedLayer(hiddenUnits, 'Name', 'fc2')
    reluLayer('Name', 'relu2')
    fullyConnectedLayer(actInfo.Dimension(1), 'Name', 'act_fc')
    tanhLayer('Name', 'act_tanh')
    scalingLayer('Name', 'act_out', 'Scale', maxInc)
];
actor = rlContinuousDeterministicActor(dlnetwork(aNet), obsInfo, actInfo, ...
    'ObservationInputNames', 'obs');
end

function [T, trajs] = evalAgent(agent, cases, envObj, cfg)
n = numel(cases);
rows  = cell(n, 13);
trajs = cell(n, 1);

for k = 1:n
    ls = cases{k};
    tEp = tic;
    [~, ~, ev, c, d] = envObj.taskErrFcn(ls.q, ls);
    obs = envObj.makeObsFcn(ls.q, ev, c, d, ls.th, ls.aPrev);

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
        aPrevNormBefore = ls.aPrev / cfg.maxIncrement;
        [obs, r, isDone, ls] = envObj.stepFcn(a, ls);
        Tcur = getTransform(envObj.ctx.robot, [ls.q envObj.ctx.g envObj.ctx.g], envObj.ctx.ee);
        pLog(t, :) = (Tcur(1:3, 4) + envObj.ctx.off * Tcur(1:3, 3))';
        rLog(t)  = r;
        epLog(t) = ls.ep;
        thLog(t) = rad2deg(ls.th);
        dqApplied = ls.aPrev;
        dqInf(t)  = max(abs(dqApplied));
        dqL2(t)   = norm(dqApplied);
        aNormCur  = ls.aPrev / cfg.maxIncrement;
        aDiffSq   = aDiffSq + sum((aNormCur - aPrevNormBefore).^2);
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
    fprintf('  Case %2d: %-22s | %3d steps (%5.2fs) | Wall=%.3fs | R=%7.2f | Pos=%5.2f cm | Ori=%5.2f deg | Peak|dq|=%.4f\n', ...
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
