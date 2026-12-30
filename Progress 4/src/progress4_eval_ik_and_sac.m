%% MCT464 Progress 4: Adapted IK Baseline & Progress 3 SAC Evaluation (evalSeed = 2, 30 unseen cases)
% Evaluates:
%   1) Adapted IK Controller (Robotics System Toolbox inverseKinematics, clipped to 0.01 rad/step per joint)
%   2) Frozen Progress 3 SAC Agent (agent1_stage3.mat, UseExplorationPolicy = false)
% on the EXACT same 30 unseen evaluation cases (evalSeed = 2) and 10 tuning cases (tuningSeed = 3).

set(0, 'DefaultFigureVisible', 'off', 'DefaultFigureColor', 'w', ...
       'DefaultAxesColor', 'w', 'DefaultAxesXColor', 'k', 'DefaultAxesYColor', 'k', 'DefaultTextColor', 'k');

srcDir  = fileparts(mfilename('fullpath'));
rootDir = fileparts(srcDir);
projDir = fileparts(rootDir);
ckptDir = fullfile(rootDir, 'checkpoints');
logDir  = fullfile(rootDir, 'logs');
if ~isfolder(ckptDir), mkdir(ckptDir); end
if ~isfolder(logDir),  mkdir(logDir);  end

diary off;
logFile = fullfile(logDir, 'eval_ik_and_sac.txt');
if isfile(logFile), delete(logFile); end
diary(logFile);

fprintf('=== MCT464 Progress 4: Adapted IK & SAC Evaluation ===\n');
fprintf('Start time: %s | CPU cores: %d\n', char(datetime('now')), feature('numcores'));

cfg = struct('dt', 0.05, 'maxSteps', 400, 'maxIncrement', 0.01, ...
             'box', [0.30 0.65; -0.30 0.30; 0.15 0.60], ...
             'posTol', 0.02, 'oriTolDeg', 10, ...
             'qDeltaMax', 0.10, 'travelMin', 0.10, 'travelMax', 0.25, 'maxTurnDeg', 20, ...
             'resetMargin', 0.25, ...
             'trainSeed', 1, 'evalSeed', 2, 'tuningSeed', 3);

envObj = makeInspectionEnv(cfg, []);

%% Generate exact 30 unseen evaluation cases (evalSeed = 2)
rng(cfg.evalSeed);
evalCases = cell(30, 1);
for k = 1:30
    [~, evalCases{k}] = envObj.resetFcn();
end
fprintf('Generated 30 unseen evaluation cases with evalSeed = %d.\n', cfg.evalSeed);

%% Generate exact 10 tuning cases (tuningSeed = 3)
rng(cfg.tuningSeed);
tuneCases = cell(10, 1);
for k = 1:10
    [~, tuneCases{k}] = envObj.resetFcn();
end
fprintf('Generated 10 tuning cases with tuningSeed = %d.\n', cfg.tuningSeed);

%% 1) Adapted IK Controller (roll-free camera pointing + TCP position)
% Note: IK is strictly used here as a separate evaluation baseline (NEVER inside RL loop).
fprintf('\n--- Evaluating Adapted IK Controller on 30 Unseen Cases (evalSeed = 2) ---\n');
ik = inverseKinematics('RigidBodyTree', envObj.ctx.robot);
ik.SolverParameters.AllowRandomRestart = false;
ik.SolverParameters.MaxIterations = 100;
weights = [1.0 1.0 0.0 1.0 1.0 1.0]; % unrestricted camera roll (z-axis rotation)

[ikEvalTable, ikEvalTraj] = evalIK(ik, weights, evalCases, envObj, cfg);
printSummary('Adapted IK (30 eval cases, seed 2)', ikEvalTable);

fprintf('\n--- Evaluating Adapted IK Controller on 10 Tuning Cases (tuningSeed = 3) ---\n');
[ikTuneTable, ikTuneTraj] = evalIK(ik, weights, tuneCases, envObj, cfg);
printSummary('Adapted IK (10 tune cases, seed 3)', ikTuneTable);

%% 2) Frozen Progress 3 SAC Agent on 30 Unseen Cases (evalSeed = 2)
sacPath = fullfile(projDir, 'Progress 3', 'checkpoints', 'agent1_stage3.mat');
fprintf('\n--- Evaluating Frozen Progress 3 SAC on 30 Unseen Cases (evalSeed = 2) ---\n');
fprintf('Loading SAC checkpoint: %s\n', sacPath);
S = load(sacPath, 'agent');
sacAgent = S.agent;
sacAgent.UseExplorationPolicy = false;

[sacEvalTable, sacEvalTraj] = evalRLAgent(sacAgent, evalCases, envObj, cfg);
printSummary('Progress 3 SAC (30 eval cases, seed 2)', sacEvalTable);

%% Save results
save(fullfile(ckptDir, 'ik_and_sac_eval.mat'), ...
    'cfg', 'evalCases', 'tuneCases', ...
    'ikEvalTable', 'ikEvalTraj', 'ikTuneTable', 'ikTuneTraj', ...
    'sacEvalTable', 'sacEvalTraj');

fprintf('\nSaved results to %s\n', fullfile(ckptDir, 'ik_and_sac_eval.mat'));
fprintf('End time: %s\n', char(datetime('now')));
diary off;

%% ==================== Helper Functions ====================
function [T, trajs] = evalIK(ik, weights, cases, envObj, cfg)
n = numel(cases);
rows  = cell(n, 13);
trajs = cell(n, 1);

for k = 1:n
    ls = cases{k};
    tEp = tic;
    % Solve IK ONCE per target pose (or closed-loop per step) — here compute full target T
    % Camera TCP = p_hand + off * z_hand, so hand origin = pGoal - off * dGoal, z_hand = dGoal.
    % Build orthonormal frame whose z-axis is dGoal and x-axis is closest to initial hand x-axis.
    T0 = getTransform(envObj.ctx.robot, [ls.q envObj.ctx.g envObj.ctx.g], envObj.ctx.ee);
    zDes = ls.dGoal(:);
    zDes = zDes / norm(zDes);
    xRef = T0(1:3, 1);
    xDes = xRef - dot(xRef, zDes) * zDes;
    if norm(xDes) < 1e-6
        xRef = [1; 0; 0];
        xDes = xRef - dot(xRef, zDes) * zDes;
    end
    xDes = xDes / norm(xDes);
    yDes = cross(zDes, xDes);
    Tdes = eye(4);
    Tdes(1:3, 1:3) = [xDes, yDes, zDes];
    Tdes(1:3, 4)   = ls.pGoal(:) - envObj.ctx.off * zDes;

    qSol = ik(envObj.ctx.ee, Tdes, weights, [ls.q envObj.ctx.g envObj.ctx.g]);
    qTarget = qSol(1:7);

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
        dqRaw = qTarget - ls.q;
        a = dqRaw(:) / cfg.maxIncrement;
        aPrevBefore = ls.aPrev;
        [~, r, isDone, ls] = envObj.stepFcn(a, ls);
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
