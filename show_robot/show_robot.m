function show_robot(agentName, showCases)
%SHOW_ROBOT  Watch the trained agents move the Panda and see who succeeds.
%   show_robot               runs all three, one after another, then prints a summary
%   show_robot('sac')        SAC      (the agent in the Progress 4 report)
%   show_robot('old')        TD3 old  (Run 1, the agent in the Progress 4 report)
%   show_robot('new')        TD3 new  (Run 2, the improved version)
%   show_robot('new', 1:10)  choose which of the 30 cases are animated
%
% No training, no IK. The robot is moved only by the saved (frozen) agents.
% Readings are saved next to this file: readings_*.txt and summary.txt

if nargin < 1 || isempty(agentName), agentName = 'all'; end
if nargin < 2, showCases = []; end
agentName = lower(char(agentName));
if ~strcmp(agentName, 'all')
    runAgent(agentName, showCases);
    return
end

names  = {'sac', 'old', 'new'};
labels = {'SAC (report)', 'TD3 old (report)', 'TD3 new (Run 2)'};
lines  = strings(1, 3);
for i = 1:3
    try
        r = runAgent(names{i}, showCases);
        lines(i) = sprintf('%-18s SUCCESS %2d of 30 | joint limit %2d | collision %2d | timeout %2d | %6.2f cm | %6.2f deg', ...
            labels{i}, r.succ, r.lim, r.col, r.to, r.pos, r.ori);
    catch err
        diary off;
        lines(i) = sprintf('%-18s ERROR: %s', labels{i}, err.message);
        fprintf(2, '%s\n', lines(i));
    end
end
here = fileparts(mfilename('fullpath'));
fid  = fopen(fullfile(here, 'summary.txt'), 'w');
fprintf('\n==================== SUMMARY ====================\n');
for i = 1:3, fprintf('%s\n', lines(i));  fprintf(fid, '%s\n', lines(i)); end
fprintf('=================================================\n');
fclose(fid);
end

%% ===================== One agent: readings + animation =====================
function res = runAgent(agentName, showCases)
%% 1) Pick the files (nothing in progress3 / progress4 is changed)
here = fileparts(mfilename('fullpath'));
p4   = fullfile(fileparts(here), 'progress4');
if ~isfolder(p4), p4 = fullfile(fileparts(here), 'Progress 4'); end   % folder name used in the GitHub repository
run2 = fullfile(p4, 'run2_max_accuracy');
switch agentName
    case 'sac'
        srcDir    = fullfile(p4, 'src');
        agentFile = fullfile(here, 'sac_agent.mat');     % copy of agent1_stage3.mat (SAC Run 8 of the report)
        savedCsv  = fullfile(p4, 'checkpoints', 'eval30_sac.csv');
        envName   = 'makeInspectionEnv';     defCases = [1 5 19];
    case 'old'
        srcDir    = fullfile(p4, 'src');
        agentFile = fullfile(p4, 'checkpoints', 'td3_run1_300k_stage3.mat');
        savedCsv  = fullfile(p4, 'checkpoints', 'eval30_td3.csv');
        envName   = 'makeInspectionEnv';     defCases = [1 2 3];
    case 'new'
        srcDir    = fullfile(run2, 'src');
        agentFile = fullfile(run2, 'checkpoints', 'td3_run2_100pct_stage3.mat');
        savedCsv  = fullfile(run2, 'checkpoints', 'td3_run2_100pct_eval30.csv');
        envName   = 'makeInspectionEnv_v2';  defCases = 1:5;
    otherwise
        error('Use show_robot, show_robot(''sac''), show_robot(''old'') or show_robot(''new'').');
end
if isempty(showCases), showCases = defCases; end
assert(isfile(agentFile), 'Agent file not found: %s', agentFile);
addpath(srcDir);
assert(strcmpi(fileparts(which(envName)), srcDir), ...
    'MATLAB is using another copy of %s:\n%s\nType  cd(''%s'')  and run again.', envName, which(envName), here);

logFile = fullfile(here, ['readings_' agentName '.txt']);
diary off;
if isfile(logFile), delete(logFile); end
diary(logFile);
stopDiary = onCleanup(@() diary('off'));

fprintf('\n=== SHOW ROBOT: %s ===\n', upper(agentName));
fprintf('Time: %s | MATLAB %s\n', char(datetime('now')), version);
fprintf('Agent file: %s\n', agentFile);

S     = load(agentFile);
agent = S.agent;
if isfield(S, 'cfg')
    cfg = S.cfg;
else                                         % the SAC file has no cfg: same values as progress4_eval_ik_and_sac.m
    cfg = struct('dt', 0.05, 'maxSteps', 400, 'maxIncrement', 0.01, ...
                 'box', [0.30 0.65; -0.30 0.30; 0.15 0.60], 'posTol', 0.02, 'oriTolDeg', 10, ...
                 'qDeltaMax', 0.10, 'travelMin', 0.10, 'travelMax', 0.25, 'maxTurnDeg', 20, 'resetMargin', 0.25, ...
                 'trainSeed', 1, 'evalSeed', 2, 'tuningSeed', 3);
end
agent.UseExplorationPolicy = false;          % frozen policy, no exploration noise
makeEnv = str2func(envName);
E     = makeEnv(cfg, []);
fprintf('Agent type: %s\n', class(agent));
fprintf('Rules: %.1f cm, %.0f deg, max %.3f rad per joint per step, max %d steps\n\n', ...
    100*cfg.posTol, cfg.oriTolDeg, cfg.maxIncrement, cfg.maxSteps);

%% 2) Run the 30 unseen test cases and print the readings
rng(cfg.evalSeed);
nCases = 30;
cases  = cell(nCases, 1);
for k = 1:nCases, [~, cases{k}] = E.resetFcn(); end

runs    = cell(nCases, 1);
outcome = strings(nCases, 1);
steps   = zeros(nCases, 1);
posErr  = zeros(nCases, 1);
oriErr  = zeros(nCases, 1);
maxDq   = zeros(nCases, 1);
checkOk = false(nCases, 1);
fprintf('Case | Result                  | Steps | Pos start -> end (cm) | Angle start -> end (deg) | max|dq| | Check\n');
for k = 1:nCases
    R = runCase(agent, E, cfg, cases{k}, agentName);
    runs{k} = R;  outcome(k) = R.outcome;  steps(k) = R.n;
    posErr(k) = R.pos(end);  oriErr(k) = R.ang(end);
    maxDq(k)  = max(max(abs(diff(R.q, 1, 1))));
    % Second check from the joint angles only: does the final pose really satisfy the rules?
    inTol   = posErr(k) <= 100*cfg.posTol && oriErr(k) <= cfg.oriTolDeg;
    inLim   = all(all(R.q >= E.ctx.limLo & R.q <= E.ctx.limHi));
    if R.outcome == "success", good = inTol && inLim; else, good = ~inTol || R.outcome == "failure (collision)"; end
    checkOk(k) = good && maxDq(k) <= cfg.maxIncrement + 1e-9;
    if checkOk(k), word = 'ok'; else, word = 'MISMATCH'; end
    fprintf('%4d | %-23s | %5d | %8.2f -> %6.2f    | %9.2f -> %6.2f      | %.4f  | %s\n', ...
        k, R.outcome, R.n, R.pos(1), R.pos(end), R.ang(1), R.ang(end), maxDq(k), word);
end

nSucc = sum(outcome == "success");
fprintf('\n---------------- RESULT ----------------\n');
fprintf('SUCCESS: %d of %d cases (%.1f %%)\n', nSucc, nCases, 100*nSucc/nCases);
fprintf('Joint limit: %d | Collision: %d | Timeout: %d\n', sum(outcome == "failure (joint limit)"), ...
    sum(outcome == "failure (collision)"), sum(outcome == "timeout"));
fprintf('Mean final position error: %.2f cm | mean final pointing error: %.2f deg | mean steps: %.1f\n', ...
    mean(posErr), mean(oriErr), mean(steps));
fprintf('Second check agrees in %d of %d cases\n', sum(checkOk), nCases);
try
    old = readtable(savedCsv, 'TextType', 'string');
    fprintf('Same result as the saved file in %d of %d cases\n', sum(old.Outcome == outcome), nCases);
catch err
    fprintf('Could not compare with the saved file: %s\n', err.message);
end
fprintf('----------------------------------------\n');
res = struct('succ', nSucc, 'lim', sum(outcome == "failure (joint limit)"), 'col', sum(outcome == "failure (collision)"), ...
             'to', sum(outcome == "timeout"), 'pos', mean(posErr), 'ori', mean(oriErr));
writetable(table((1:nCases)', outcome, steps, posErr, oriErr, maxDq, checkOk, 'VariableNames', ...
    {'Case', 'Outcome', 'Steps', 'PosErr_cm', 'OriErr_deg', 'MaxDq_rad', 'CheckOk'}), ...
    fullfile(here, ['readings_' agentName '.csv']));

%% 3) Show the robot moving
showCases = showCases(showCases >= 1 & showCases <= nCases);
if ~isempty(showCases)
    fprintf('\nShowing cases %s ...\n', mat2str(showCases));
    try
        fig = figure('Name', ['Panda - ' upper(agentName)], 'Color', 'w', ...
                     'Position', [120 80 960 680], 'Visible', 'on');
        try, theme(fig, 'light'); catch, end
        for k = showCases(:)'
            if ~isvalid(fig), break, end
            animateCase(fig, E, cases{k}, runs{k}, k, agentName);
            exportgraphics(fig, fullfile(here, sprintf('%s_case%02d.png', agentName, k)), 'Resolution', 110);
            pause(1.5);
        end
        fprintf('Animation finished.\n');
        if isvalid(fig), close(fig); end
    catch err
        fprintf('Animation stopped: %s\n', err.message);
    end
end
fprintf('Readings saved in: %s\n', logFile);
end

%% ===================== Local functions =====================
function R = runCase(agent, E, cfg, ls, agentName)
% Runs one episode with the frozen agent and keeps the joint angles of every step.
goal = ls;
q = zeros(cfg.maxSteps + 1, 7);  q(1, :) = ls.q;
R.outcome = "timeout";  R.n = cfg.maxSteps;
[~, ~, ev, c, d] = E.taskErrFcn(ls.q, ls);
if strcmp(agentName, 'new')
    obs = E.makeObsFcn(ls.q, ev, c, d, ls.th, ls.aPrev);
else
    obs = [ls.q'; 5.0 * ev'; c'; d'; ls.th; ls.aPrev];
end
for t = 1:cfg.maxSteps
    act = getAction(agent, {obs});
    [obs, ~, isDone, ls] = E.stepFcn(act{1}, ls);
    q(t + 1, :) = ls.q;
    if isDone
        R.outcome = ls.outcome;  R.n = t;
        break
    end
end
R.q   = q(1:R.n + 1, :);
R.pos = zeros(R.n + 1, 1);  R.ang = zeros(R.n + 1, 1);  R.p = zeros(R.n + 1, 3);  R.c = zeros(R.n + 1, 3);
for i = 1:R.n + 1
    [p, c] = cameraPose(E, R.q(i, :));
    toObj  = goal.object - p;
    R.p(i, :) = p;  R.c(i, :) = c;
    R.pos(i)  = 100 * norm(goal.pGoal - p);
    R.ang(i)  = acosd(max(-1, min(1, dot(c, toObj / norm(toObj)))));
end
end

function [p, c] = cameraPose(E, q)
T = getTransform(E.ctx.robot, [q E.ctx.g E.ctx.g], E.ctx.ee);
p = (T(1:3, 4) + E.ctx.off * T(1:3, 3))';
c = T(1:3, 3)';
end

function animateCase(fig, E, ls, R, k, agentName)
clf(fig);
ax = axes('Parent', fig);
g  = E.ctx.g;  robot = E.ctx.robot;
show(robot, [R.q(1, :) g g], 'Parent', ax, 'PreservePlot', false, 'FastUpdate', true, 'Collisions', 'off', 'Frames', 'off');
hold(ax, 'on');  grid(ax, 'on');  view(ax, 135, 22);
xlim(ax, [-0.6 1.0]);  ylim(ax, [-0.8 0.8]);  zlim(ax, [0 1.2]);
xlabel(ax, 'X (m)');  ylabel(ax, 'Y (m)');  zlabel(ax, 'Z (m)');
h1 = plot3(ax, ls.pGoal(1), ls.pGoal(2), ls.pGoal(3), 'p', 'MarkerSize', 15, 'MarkerFaceColor', [0.1 0.7 0.2], 'MarkerEdgeColor', 'k');
h2 = plot3(ax, ls.object(1), ls.object(2), ls.object(3), 'o', 'MarkerSize', 11, 'MarkerFaceColor', [0.9 0.2 0.2], 'MarkerEdgeColor', 'k');
h3 = plot3(ax, R.p(1, 1), R.p(1, 2), R.p(1, 3), '-', 'Color', [0.05 0.45 0.85], 'LineWidth', 2.4);
h4 = quiver3(ax, R.p(1, 1), R.p(1, 2), R.p(1, 3), 0.3*R.c(1, 1), 0.3*R.c(1, 2), 0.3*R.c(1, 3), 0, ...
    'Color', [0 0.65 0.95], 'LineWidth', 2.2, 'MaxHeadSize', 0.4);
legend(ax, [h1 h2 h3 h4], {'Target position', 'Object', 'Camera path', 'Camera direction'}, 'Location', 'northeast', 'AutoUpdate', 'off');
if R.n <= 40, sub = 6; stride = 1; else, sub = 1; stride = ceil(R.n / 80); end   % long episodes: fewer frames
trail = R.p(1, :);
for t = 1:stride:R.n
    t2 = min(t + stride, R.n + 1);
    for s = 1:sub
        if ~isvalid(fig), return, end
        w = s / sub;
        qNow = (1 - w) * R.q(t, :) + w * R.q(t2, :);
        [p, c] = cameraPose(E, qNow);
        trail = [trail; p]; %#ok<AGROW>
        show(robot, [qNow g g], 'Parent', ax, 'PreservePlot', false, 'FastUpdate', true, 'Collisions', 'off', 'Frames', 'off');
        set(h3, 'XData', trail(:, 1), 'YData', trail(:, 2), 'ZData', trail(:, 3));
        set(h4, 'XData', p(1), 'YData', p(2), 'ZData', p(3), 'UData', 0.3*c(1), 'VData', 0.3*c(2), 'WData', 0.3*c(3));
        title(ax, sprintf('%s agent | Case %d | step %d of %d | %.1f cm | %.1f deg', upper(agentName), k, t2 - 1, R.n, ...
            (1 - w)*R.pos(t) + w*R.pos(t2), (1 - w)*R.ang(t) + w*R.ang(t2)), 'FontSize', 12);
        drawnow;  pause(0.03);
    end
end
if R.outcome == "success", col = [0.05 0.55 0.15]; else, col = [0.8 0.1 0.1]; end
title(ax, sprintf('%s agent | Case %d | %s | %.2f cm | %.2f deg | %d steps', upper(agentName), k, upper(char(R.outcome)), ...
    R.pos(end), R.ang(end), R.n), 'FontSize', 13, 'FontWeight', 'bold', 'Color', col);
drawnow;
end
