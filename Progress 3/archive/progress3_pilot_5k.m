%% MCT464 Progress 3: 5,000-Step Stage 1 Pilot Verification & Per-Step Profiling
set(0, 'DefaultFigureVisible', 'off');
diagDir = fullfile(pwd, 'diagnostic_runs');
if ~isfolder(diagDir), mkdir(diagDir); end
diary off;
pilotLog = fullfile(diagDir, 'run_pilot_5k.txt');
if isfile(pilotLog), delete(pilotLog); end
diary(pilotLog);

fprintf('=== Progress 3: 5,000-Step Pilot Verification ===\n');
fprintf('Start: %s | CPU cores: %d\n', char(datetime('now')), feature('numcores'));

cfg = struct('dt', 0.05, 'maxSteps', 400, 'maxIncrement', 0.01, ...
             'box', [0.30 0.65; -0.30 0.30; 0.15 0.60], ...
             'posTol', 0.04, 'oriTolDeg', 18, ...
             'qDeltaMax', 0.10, 'travelMin', 0.04, 'travelMax', 0.08, 'maxTurnDeg', 8, ...
             'resetMargin', 0.25, 'trainSeed', 1);

logger = ProgressLogger("Pilot-S1", 5000, 10);
envObj = makeInspectionEnv(cfg, logger);

% 1. Micro-profile 200 envStep calls (kinematics + checkCollision)
[~, ls0] = envObj.resetFcn();
lsTmp = ls0;
tStep = tic;
for k = 1:200
    [~, ~, isD, lsTmp] = envObj.stepFcn(zeros(7,1), lsTmp);
    if isD, [~, lsTmp] = envObj.resetFcn(); end
end
dtEnv200 = toc(tStep);
fprintf('Env-only 200 steps (incl. checkCollision): %.3f s (%.2f ms/step)\n', dtEnv200, 1000*dtEnv200/200);

% 2. Build SAC agent ([128, 128]) with LearningFrequency = 4
obsInfo = envObj.obsInfo; actInfo = envObj.actInfo;
rng(cfg.trainSeed);

cLG = layerGraph([featureInputLayer(24,'Name','obs'); concatenationLayer(1,2,'Name','cat'); ...
    fullyConnectedLayer(128); reluLayer; fullyConnectedLayer(128); reluLayer; fullyConnectedLayer(1,'Name','q')]);
cLG = addLayers(cLG, featureInputLayer(7,'Name','act'));
cLG = connectLayers(cLG, 'act', 'cat/in2');
critic1 = rlQValueFunction(dlnetwork(cLG), obsInfo, actInfo, 'ObservationInputNames', 'obs', 'ActionInputNames', 'act');
critic2 = rlQValueFunction(dlnetwork(cLG), obsInfo, actInfo, 'ObservationInputNames', 'obs', 'ActionInputNames', 'act');

aLG = layerGraph([featureInputLayer(24,'Name','obs'); fullyConnectedLayer(128); reluLayer; ...
    fullyConnectedLayer(128); reluLayer('Name','trunk')]);
aLG = addLayers(aLG, fullyConnectedLayer(7,'Name','mean_fc'));
aLG = addLayers(aLG, [fullyConnectedLayer(7,'Name','std_fc'); softplusLayer('Name','std_out')]);
aLG = connectLayers(aLG, 'trunk', 'mean_fc');
aLG = connectLayers(aLG, 'trunk', 'std_fc');
actor = rlContinuousGaussianActor(dlnetwork(aLG), obsInfo, actInfo, ...
    'ActionMeanOutputNames', 'mean_fc', 'ActionStandardDeviationOutputNames', 'std_out', 'ObservationInputNames', 'obs');

agentOpts = rlSACAgentOptions( ...
    'SampleTime', cfg.dt, ...
    'DiscountFactor', 0.99, ...
    'MiniBatchSize', 256, ...
    'ExperienceBufferLength', 1e5, ...
    'TargetSmoothFactor', 1e-3, ...
    'TargetUpdateFrequency', 1, ...
    'LearningFrequency', 4, ...
    'NumWarmStartSteps', 2000, ...
    'ResetExperienceBufferBeforeTraining', false);
agentOpts.ActorOptimizerOptions.LearnRate = 1e-4;
agentOpts.ActorOptimizerOptions.GradientThreshold = 1.0;
for ci = 1:2
    agentOpts.CriticOptimizerOptions(ci).LearnRate = 3e-4;
    agentOpts.CriticOptimizerOptions(ci).GradientThreshold = 1.0;
end
agent = rlSACAgent(actor, [critic1, critic2], agentOpts);

% Reset logger after micro-profile
logger.resetStage("Pilot-S1", 5000);
rng(cfg.trainSeed);

trainOpts = rlTrainingOptions( ...
    'MaxEpisodes', 1000, ...
    'MaxStepsPerEpisode', cfg.maxSteps, ...
    'StopTrainingCriteria', 'GlobalStepCount', ...
    'StopTrainingValue', 5000, ...
    'UseParallel', false, ...
    'Verbose', false, ...
    'Plots', 'none');

t0 = tic;
stats = train(agent, envObj.env, trainOpts);
dtPilot = toc(t0);
H = logger.getHistoryTable();
fprintf('Pilot finished: %d steps (%d episodes) in %.2f s -> %.1f steps/s\n', ...
    logger.totalSteps, height(H), dtPilot, logger.totalSteps / dtPilot);
fprintf('Projected 300,000 steps: %.1f min\n', (300000 / (logger.totalSteps / dtPilot)) / 60);
fprintf('Pilot Outcomes: Succ=%.1f%% | LimFail=%d | ColFail=%d | Timeout=%d\n', ...
    100*mean(H.Outcome=="success"), sum(H.Outcome=="failure (joint limit)"), ...
    sum(H.Outcome=="failure (collision)"), sum(H.Outcome=="timeout"));
diary off;
