function envObj = makeInspectionEnv(cfg, logger)
%MAKEINSPECTIONENV Build the Progress 3/4 Franka Panda inspection-positioning rlFunctionEnv.
%   Carries the exact Progress 2 physics, dt=0.05s, maxSteps=400, checkCollision on every step,
%   0.25 rad safe reset margin, and refined reward (3.0x pointing weight + joint-limit proximity penalty).

if nargin < 2, logger = []; end

robot  = loadrobot('frankaEmikaPanda', 'DataFormat', 'row');
qReady = [0 -0.785 0 -2.356 0 1.571 0.785];
g      = 0.04;
lim    = cell2mat(cellfun(@(b) b.Joint.PositionLimits, robot.Bodies(1:7)', 'UniformOutput', false));
[~, sep] = checkCollision(robot, [qReady g g], 'SkippedSelfCollisions', 'adjacent', 'Exhaustive', 'on');
notIgn = ~isnan(sep);

if ~isfield(cfg, 'boxLo'), cfg.boxLo = cfg.box(:,1)'; end
if ~isfield(cfg, 'boxHi'), cfg.boxHi = cfg.box(:,2)'; end
if ~isfield(cfg, 'resetMargin'), cfg.resetMargin = 0.25; end

ctx = struct('robot', robot, 'ee', 'panda_hand', 'off', 0.1034, 'g', g, ...
             'limLo', lim(:,1)', 'limHi', lim(:,2)', 'notIgn', notIgn, ...
             'cfg', cfg, 'logger', logger);

obsInfo = rlNumericSpec([24 1]); obsInfo.Name = 'observation';
actInfo = rlNumericSpec([7 1], 'LowerLimit', -1, 'UpperLimit', 1); actInfo.Name = 'joint increments';

env = rlFunctionEnv(obsInfo, actInfo, @(a, ls) envStep(a, ls, ctx), @() envReset(ctx));

envObj = struct('env', env, 'ctx', ctx, 'obsInfo', obsInfo, 'actInfo', actInfo, ...
                'resetFcn', @() envReset(ctx), 'stepFcn', @(a, ls) envStep(a, ls, ctx), ...
                'taskErrFcn', @(q7, ls) taskErr(ctx, q7, ls));
end

function [p, c] = tcp(ctx, q7)
T = getTransform(ctx.robot, [q7 ctx.g ctx.g], ctx.ee);
p = (T(1:3,4) + ctx.off * T(1:3,3))';
c = T(1:3,3)';
end

function hit = collides(ctx, q7)
[~, sep] = checkCollision(ctx.robot, [q7 ctx.g ctx.g], 'SkippedSelfCollisions', 'adjacent', 'Exhaustive', 'on');
hit = any(isnan(sep(ctx.notIgn)));
end

function [obs, ls] = envReset(ctx)
cfg = ctx.cfg;
m   = cfg.resetMargin;
safeLo = ctx.limLo + m;
safeHi = ctx.limHi - m;
while true
    q0 = randomConfiguration(ctx.robot); q0 = q0(1:7);
    if any(q0 < safeLo | q0 > safeHi), continue, end
    [p0, c0] = tcp(ctx, q0);
    if any(p0 < cfg.boxLo | p0 > cfg.boxHi) || collides(ctx, q0), continue, end
    for t = 1:500
        qg = q0 + cfg.qDeltaMax * (2 * rand(1, 7) - 1);
        if any(qg < safeLo | qg > safeHi), continue, end
        [pg, dg] = tcp(ctx, qg);
        travel = norm(pg - p0);
        if all(pg >= cfg.boxLo & pg <= cfg.boxHi) ...
                && travel >= cfg.travelMin && travel <= cfg.travelMax ...
                && acosd(min(1, dot(c0, dg))) <= cfg.maxTurnDeg && ~collides(ctx, qg)
            ls = struct('q', q0, 'qGoal', qg, 'pGoal', pg, 'dGoal', dg, 'object', pg + 0.3 * dg, ...
                        'aPrev', zeros(7, 1), 'steps', 0, 'outcome', "running", 'ep', 0, 'th', 0);
            [ls.ep, ls.th, ev, c, d] = taskErr(ctx, q0, ls);
            obs = [q0'; 5.0 * ev'; c'; d'; ls.th; ls.aPrev];
            return
        end
    end
end
end

function [obs, r, isDone, ls] = envStep(a, ls, ctx)
cfg = ctx.cfg;
dq = max(min(cfg.maxIncrement * a(:), cfg.maxIncrement), -cfg.maxIncrement);
an = dq / cfg.maxIncrement;
ls.q = ls.q + dq';
ls.steps = ls.steps + 1;
epPrev = ls.ep;
thPrev = ls.th;
[ls.ep, ls.th, ev, c, d] = taskErr(ctx, ls.q, ls);
outLim  = any(ls.q < ctx.limLo | ls.q > ctx.limHi);
failure = outLim || collides(ctx, ls.q);
success = ~failure && ls.ep <= cfg.posTol && rad2deg(ls.th) <= cfg.oriTolDeg;

marginToLim = min(ls.q - ctx.limLo, ctx.limHi - ls.q);
limPenalty  = -0.05 * mean((max(0, 0.15 - marginToLim) / 0.15).^2);

r = 15.0 * (epPrev - ls.ep) + 5.0 * (thPrev - ls.th) ...
    - 0.02 - 0.0005 * sum((an - ls.aPrev).^2) + limPenalty ...
    + 25.0 * success - 25.0 * failure;

ls.aPrev = an;
isDone = success || failure;
if success
    ls.outcome = "success";
elseif outLim
    ls.outcome = "failure (joint limit)";
elseif failure
    ls.outcome = "failure (collision)";
end
obs = [ls.q'; 5.0 * ev'; c'; d'; ls.th; an];
if ~isempty(ctx.logger)
    ctx.logger.onStep(r, isDone, ls, cfg.maxSteps);
end
end

function [ep, th, ev, c, d] = taskErr(ctx, q7, ls)
[p, c] = tcp(ctx, q7);
ev = ls.pGoal - p;
ep = norm(ev);
d = (ls.object - p) / norm(ls.object - p);
th = acos(max(-1, min(1, dot(c, d))));
end
