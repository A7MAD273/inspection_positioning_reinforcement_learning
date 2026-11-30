%% MCT464 Project - Progress 2: Environment implemented and validated
% Team 9, task: Inspection positioning.
% PART A = setup taken from Progress 1 (unchanged).  PART B = NEW in Progress 2.

%% ===================== PART A: setup from Progress 1 =====================
cfg = struct('dt', 0.05, 'maxSteps', 400, 'maxIncrement', 0.01, 'box', [0.30 0.65; -0.30 0.30; 0.15 0.60], ...
             'posTol', 0.02, 'oriTolDeg', 10, 'trainSeed', 1, 'evalSeed', 2);
robot  = loadrobot('frankaEmikaPanda', 'DataFormat', 'row');
qReady = [0 -0.785 0 -2.356 0 1.571 0.785];
g = 0.04;                                                                 % fixed gripper opening
lim = cell2mat(cellfun(@(b) b.Joint.PositionLimits, robot.Bodies(1:7)', 'UniformOutput', false));   % 7 x 2
[~, sep] = checkCollision(robot, [qReady g g], 'SkippedSelfCollisions', 'adjacent', 'Exhaustive', 'on');
ctx = struct('robot', robot, 'ee', 'panda_hand', 'off', 0.1034, 'g', g, 'lim', lim, 'ign', isnan(sep), 'cfg', cfg);

%% ===================== PART B: NEW IN PROGRESS 2 =====================
out = fullfile(pwd, 'figures');  if ~isfolder(out), mkdir(out), end      % output folder next to this script
diary off; logFile = fullfile(out, 'p2_output.txt'); if isfile(logFile), delete(logFile), end
diary(logFile)

%% B1. Environment (rlFunctionEnv): 24 observations, 7 actions, step and reset functions
obsInfo = rlNumericSpec([24 1]);  obsInfo.Name = 'observation';
actInfo = rlNumericSpec([7 1], 'LowerLimit', -1, 'UpperLimit', 1);  actInfo.Name = 'joint increments';
env = rlFunctionEnv(obsInfo, actInfo, @(a, ls) envStep(a, ls, ctx), @() envReset(ctx))
validateEnvironment(env);  disp('validateEnvironment: passed')

%% B2. Validation 1: 20 resets (training seed)
rng(cfg.trainSeed)
inLim = @(q) all(q' >= lim(:,1) & q' <= lim(:,2));
R = zeros(20, 11);
for k = 1:20
    [~, ls] = envReset(ctx);
    [p0, c0] = tcp(ctx, ls.q);
    R(k, :) = [k, inLim(ls.q), ~collides(ctx, ls.q), inBox(p0, cfg.box), ...                    % start
               inLim(ls.qGoal), ~collides(ctx, ls.qGoal), inBox(ls.pGoal, cfg.box), ...         % target
               norm(ls.pGoal - p0), acosd(min(1, dot(c0, ls.dGoal))), taskErr(ctx, ls.qGoal, ls), rad2deg(ls.th)];
end
resets = array2table(R, 'VariableNames', {'Reset', 'StartInLimits', 'StartNoColl', 'StartTCPinBox', 'GoalInLimits', ...
                     'GoalNoColl', 'GoalTCPinBox', 'Travel_m', 'CameraTurn_deg', 'PosErrAtGoal_m', 'PointErr0_deg'})
allResetsValid = all(R(:,2:7), 'all') && all(R(:,8) >= 0.10 & R(:,8) <= 0.25) && all(R(:,9) <= 20) && all(R(:,10) < 1e-9)

%% B2. Validation 2: clipping of the joint increments
[~, ls] = envReset(ctx);
aBig = [3; -3; 0.5; 0; -0.2; 2; -10];                  % requested actions, some outside [-1, 1]
[~, ~, ~, ls1] = envStep(aBig, ls, ctx);
clipping = table(aBig, 0.01 * aBig, (ls1.q - ls.q)', 'VariableNames', {'a_requested', 'dq_requested', 'dq_applied'})
maxAbsDq = max(abs(ls1.q - ls.q))                     % must be <= 0.01 rad

%% B3. Hand-constructed action sequences (also test the joint-limit and collision terminations)
[~, ls0] = envReset(ctx);
[~, jl] = min(min(ls0.q' - lim(:,1), lim(:,2) - ls0.q'));               % joint closest to a limit
dirL = 2 * ((lim(jl,2) - ls0.q(jl)) < (ls0.q(jl) - lim(jl,1))) - 1;      % +1 = towards the upper limit
rng(5); qc = qReady; while ~collides(ctx, qc), qc = randomConfiguration(robot); qc = qc(1:7); end   % a colliding pose
seq = {@(ls) (ls.qGoal - ls.q)' / cfg.maxIncrement, ...                   % S1: move to the goal (clipped)
       @(ls) zeros(7, 1), ...                                             % S2: stand still
       @(ls) dirL * ((1:7)' == jl), ...                                   % S3: drive one joint into its limit
       @(ls) (qc - ls.q)' / cfg.maxIncrement};                            % S4: drive into a self-collision
names = ["S1 move to goal"; "S2 stand still"; sprintf("S3 joint %d into its limit", jl); "S4 into self-collision"];
nMax = {1000, cfg.maxSteps, 1000, 1000};                                % S2 stops at the 400-step timeout
S = cellfun(@(f, n) runSeq(f, ls0, ctx, n), seq, nMax, 'UniformOutput', false);
sequences = table(names, string(cellfun(@(s) char(s.why), S, 'UniformOutput', false))', cellfun(@(s) numel(s.r), S)', cellfun(@(s) sum(s.r), S)', ...
    cellfun(@(s) s.r(end), S)', 'VariableNames', {'Sequence', 'Outcome', 'Steps', 'Return', 'LastReward'})
qEnd = S{3}.ls.q(jl);  fprintf('S3 output: joint %d = %.4f rad, limits [%.4f, %.4f] -> IsDone = %d, r = %.2f\n', ...
    jl, qEnd, lim(jl,1), lim(jl,2), S{3}.done(end), S{3}.r(end));
[~, sepEnd] = checkCollision(robot, [S{4}.ls.q g g], 'SkippedSelfCollisions', 'adjacent', 'Exhaustive', 'on');
[ib, jb] = find(triu(isnan(sepEnd) & ~ctx.ign), 1);  bn = [robot.BodyNames, {robot.BaseName}];
fprintf('S4 output: self-collision %s - %s -> IsDone = %d, r = %.2f\n', bn{ib}, bn{jb}, S{4}.done(end), S{4}.r(end));

fig1 = figure('Color', 'w', 'Position', [100 100 1100 650]);  try, theme(fig1, 'light'); end;  tiledlayout(2, 2, 'TileSpacing', 'compact');
for i = 1:4
    nexttile; n = numel(S{i}.r);
    yyaxis left;  plot(1:n, S{i}.r, 'k-', 'LineWidth', 1.2); ylabel('reward r_k')
    yyaxis right; stairs(1:n, S{i}.done, 'k--', 'LineWidth', 1.5); ylim([-0.1 1.3]); ylabel('IsDone')
    ax = gca; ax.YAxis(1).Color = 'k'; ax.YAxis(2).Color = 'k'; grid on; xlabel('step')
    title(sprintf('%s: %s (%d steps)', names(i), S{i}.why, n))
end
exportgraphics(fig1, fullfile(out, 'p2_sequences.png'), 'Resolution', 200)

fig2 = figure('Color', 'w', 'Position', [100 100 700 320]);  try, theme(fig2, 'light'); end;  n = numel(S{1}.r);
yyaxis left;  plot(1:n, 100 * S{1}.ep, 'k-o', 'LineWidth', 1.3); yline(2, 'k:'); ylabel('position error (cm)')
yyaxis right; plot(1:n, S{1}.th, 'k--s', 'LineWidth', 1.3); yline(10, 'k-.'); ylabel('pointing error (deg)')
ax = gca; ax.YAxis(1).Color = 'k'; ax.YAxis(2).Color = 'k'; grid on; xlabel('step')
title('S1: task errors and the success tolerances (2 cm, 10°)')
exportgraphics(fig2, fullfile(out, 'p2_S1_errors.png'), 'Resolution', 200)

%% B4. Random-policy baseline on the 30 evaluation cases (evaluation seed)
fprintf('Baseline seeds: 30 cases rng(%d) (evalSeed), random actions rng(%d)\n', cfg.evalSeed, cfg.evalSeed + 100);
rng(cfg.evalSeed);  cases = cell(30, 1);
for k = 1:30, [~, cases{k}] = envReset(ctx); end                         % the 30 fixed evaluation cases
rng(cfg.evalSeed + 100);  B = zeros(30, 5);
for k = 1:30
    o = runSeq(@(ls) 2 * rand(7, 1) - 1, cases{k}, ctx, cfg.maxSteps);  % uniform random actions in [-1, 1]
    B(k, :) = [o.why == "success", startsWith(o.why, "failure"), numel(o.r), sum(o.r), 100 * o.ep(end)];
    fprintf('case %2d: %-22s %3d steps, return %7.2f\n', k, o.why, numel(o.r), sum(o.r));
end
baseline = table(100 * mean(B(:,1)), 100 * mean(B(:,2)), 100 * mean(~B(:,1) & ~B(:,2)), mean(B(:,4)), std(B(:,4)), ...
    min(B(:,4)), max(B(:,4)), mean(B(:,5)), 'VariableNames', {'Success_pct', 'Failure_pct', 'Timeout_pct', ...
    'MeanReturn', 'StdReturn', 'MinReturn', 'MaxReturn', 'MeanFinalPosErr_cm'})

fig3 = figure('Color', 'w', 'Position', [100 100 900 320]);  try, theme(fig3, 'light'); end;  tiledlayout(1, 2, 'TileSpacing', 'compact');
nexttile; bar(B(:,4), 'FaceColor', [0.6 0.6 0.6]); grid on; xlabel('evaluation case'); ylabel('return'); title('Random policy: return per case')
nexttile; bar(B(:,5), 'FaceColor', [0.6 0.6 0.6]); grid on; xlabel('evaluation case'); ylabel('final position error (cm)'); title('Random policy: final position error')
exportgraphics(fig3, fullfile(out, 'p2_baseline.png'), 'Resolution', 200)
save(fullfile(out, 'p2_results.mat'), 'resets', 'clipping', 'sequences', 'S', 'B', 'baseline')
diary off; disp('PROGRESS 2 DONE')

%% ===================== Helper functions =====================
% --- from Progress 1 ---
function [p, c] = tcp(ctx, q7)                     % TCP position p and camera axis c (FK)
T = getTransform(ctx.robot, [q7 ctx.g ctx.g], ctx.ee);
p = (T(1:3,4) + ctx.off * T(1:3,3))';  c = T(1:3,3)';
end

function hit = collides(ctx, q7)                   % self-collision, ignoring the contacts of the ready pose
[~, sep] = checkCollision(ctx.robot, [q7 ctx.g ctx.g], 'SkippedSelfCollisions', 'adjacent', 'Exhaustive', 'on');
hit = any(isnan(sep(~ctx.ign)));
end

function in = inBox(p, box)
in = all(p' >= box(:,1) & p' <= box(:,2));
end

% --- NEW in Progress 2 ---
function [obs, ls] = envReset(ctx)
% New case: random start at rest (TCP in box, no collision) and a reachable goal near it.
lim = ctx.lim;
while true
    q0 = randomConfiguration(ctx.robot);  q0 = q0(1:7);
    [p0, c0] = tcp(ctx, q0);
    if ~inBox(p0, ctx.cfg.box) || collides(ctx, q0), continue, end
    for t = 1:500                                  % goal configuration q0 +/- 0.3 rad per joint
        qg = q0 + 0.3 * (2 * rand(1, 7) - 1);
        [pg, dg] = tcp(ctx, qg);
        travel = norm(pg - p0);
        if all(qg' >= lim(:,1) & qg' <= lim(:,2)) && inBox(pg, ctx.cfg.box) && travel >= 0.10 && travel <= 0.25 ...
                && acosd(min(1, dot(c0, dg))) <= 20 && ~collides(ctx, qg)
            ls = struct('q', q0, 'qGoal', qg, 'pGoal', pg, 'dGoal', dg, 'object', pg + 0.3 * dg, ...
                        'aPrev', zeros(7, 1), 'steps', 0, 'outcome', "running", 'ep', 0, 'th', 0);
            [ls.ep, ls.th] = taskErr(ctx, q0, ls);
            obs = observe(ctx, ls);
            return
        end
    end
end
end

function [obs, r, isDone, ls] = envStep(a, ls, ctx)
% One step: clip, move the joints, FK, errors, reward, success/failure.
cfg = ctx.cfg;
dq = max(min(cfg.maxIncrement * a(:), cfg.maxIncrement), -cfg.maxIncrement);   % clipping to +/- 0.01 rad
an = dq / cfg.maxIncrement;                                                     % applied action
ls.q = ls.q + dq';  ls.steps = ls.steps + 1;
epPrev = ls.ep;  thPrev = ls.th;
[ls.ep, ls.th] = taskErr(ctx, ls.q, ls);
outLim = any(ls.q' < ctx.lim(:,1) | ls.q' > ctx.lim(:,2));
failure = outLim || collides(ctx, ls.q);
success = ~failure && ls.ep <= cfg.posTol && rad2deg(ls.th) <= cfg.oriTolDeg;
r = 10 * (epPrev - ls.ep) + (thPrev - ls.th) - 0.01 - 0.0005 * sum((an - ls.aPrev).^2) + 10 * success - 10 * failure;
ls.aPrev = an;
isDone = success || failure;                       % the 400-step timeout is set by MaxStepsPerEpisode
if success, ls.outcome = "success"; elseif outLim, ls.outcome = "failure (joint limit)";
elseif failure, ls.outcome = "failure (collision)"; end
obs = observe(ctx, ls);
end

function [ep, th, ev, c, d] = taskErr(ctx, q7, ls)
[p, c] = tcp(ctx, q7);
ev = ls.pGoal - p;  ep = norm(ev);                 % position error
d = (ls.object - p) / norm(ls.object - p);         % direction to the object
th = acos(max(-1, min(1, dot(c, d))));             % pointing error, rad
end

function obs = observe(ctx, ls)                    % 24 x 1: q, e_p, c, d, theta, previous action
[~, ~, ev, c, d] = taskErr(ctx, ls.q, ls);
obs = [ls.q'; ev'; c'; d'; ls.th; ls.aPrev];
end

function out = runSeq(policy, ls, ctx, nMax)       % runs an action sequence and records r, IsDone, errors
out = struct('r', [], 'done', [], 'ep', [], 'th', [], 'why', "timeout");
for k = 1:nMax
    [~, r, isDone, ls] = envStep(policy(ls), ls, ctx);
    out.r(k) = r;  out.done(k) = isDone;  out.ep(k) = ls.ep;  out.th(k) = rad2deg(ls.th);
    if isDone, out.why = ls.outcome; break, end
end
out.ls = ls;                                       % final task state
end
