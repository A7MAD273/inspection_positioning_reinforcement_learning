function envObj = makeInspectionEnv_v2(cfg, logger)
%MAKEINSPECTIONENV_V2 Redesign for near-100% Inspection Positioning (Team 8 recipe).
%   Preserves ALL strict project constraints:
%     - 7-DoF Franka Emika Panda, 0.1034 m camera TCP offset
%     - 2 cm position tolerance & 10 deg pointing tolerance
%     - maxIncrement = 0.01 rad/step per joint (direct radian action space)
%     - Per-step checkCollision(..., 'Exhaustive', 'on')
%     - Pure model-free RL (NO IK inside RL loop)
%
%   Key upgrades over v1 (makeInspectionEnv.m):
%     1) Natural reset pose: q0 = qReady + U(-0.3, 0.3) rad, valid & collision-free
%     2) Balanced 25D observation scaled near [-1, 1] (zero duplicates, sees limit proximity)
%     3) 10-term anti-chatter, anti-limit, anti-singularity reward (+100 / -100 / 0 terminal)
%     4) Unsafe move rejection (stays at last safe pose on joint-limit or collision violation)

if nargin < 2, logger = []; end

robot  = loadrobot('frankaEmikaPanda', 'DataFormat', 'row');
qReady = [0 -0.785 0 -2.356 0 1.571 0.785];
g      = 0.04;
lim    = cell2mat(cellfun(@(b) b.Joint.PositionLimits, robot.Bodies(1:7)', 'UniformOutput', false));
[~, sep] = checkCollision(robot, [qReady g g], 'SkippedSelfCollisions', 'adjacent', 'Exhaustive', 'on');
notIgn = ~isnan(sep);

if ~isfield(cfg, 'boxLo'),       cfg.boxLo = cfg.box(:,1)'; end
if ~isfield(cfg, 'boxHi'),       cfg.boxHi = cfg.box(:,2)'; end
if ~isfield(cfg, 'resetSpread'), cfg.resetSpread = 0.30; end
if ~isfield(cfg, 'limitMargin'), cfg.limitMargin = 0.15; end
if ~isfield(cfg, 'posProgW'),    cfg.posProgW    = 50.0; end
if ~isfield(cfg, 'oriProgW'),    cfg.oriProgW    = 15.0; end
if ~isfield(cfg, 'marginW'),     cfg.marginW     = 0.50; end
if ~isfield(cfg, 'effortW'),     cfg.effortW     = 0.35; end % anti-saturation effort weight (prevents +-10 pre-tanh logits)
if ~isfield(cfg, 'smoothW'),     cfg.smoothW     = 3.50; end % anti-jitter smoothness weight (3.50*4/7 = 2.0/flip > +1.05/step terminal urgency)
if ~isfield(cfg, 'singW'),       cfg.singW       = 0.50; end
if ~isfield(cfg, 'timeCost'),    cfg.timeCost    = 0.05; end
if ~isfield(cfg, 'succBonus'),   cfg.succBonus   = 100.0; end
if ~isfield(cfg, 'failPenalty'), cfg.failPenalty = 100.0; end
if ~isfield(cfg, 'qReady'),      cfg.qReady      = qReady; end

ctx = struct('robot', robot, 'ee', 'panda_hand', 'off', 0.1034, 'g', g, ...
             'qReady', cfg.qReady, ...
             'limLo', lim(:,1)', 'limHi', lim(:,2)', 'limSpan', (lim(:,2) - lim(:,1))', ...
             'notIgn', notIgn, 'cfg', cfg, 'logger', logger);

obsInfo = rlNumericSpec([25 1]);
obsInfo.Name = 'observation_v2';

% Direct radian joint-increment action space [-0.01, +0.01] rad/step
actInfo = rlNumericSpec([7 1], 'LowerLimit', -cfg.maxIncrement, 'UpperLimit', cfg.maxIncrement);
actInfo.Name = 'joint_increments_rad';

env = rlFunctionEnv(obsInfo, actInfo, @(a, ls) envStep(a, ls, ctx), @() envReset(ctx));

envObj = struct('env', env, 'ctx', ctx, 'obsInfo', obsInfo, 'actInfo', actInfo, ...
                'resetFcn', @() envReset(ctx), 'stepFcn', @(a, ls) envStep(a, ls, ctx), ...
                'taskErrFcn', @(q7, ls) taskErr(ctx, q7, ls), ...
                'makeObsFcn', @(q7, ev, c, d, th, aPrev) makeObs(ctx, q7, ev, c, d, th, aPrev));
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

function obs = makeObs(ctx, q7, ev, c, d, th, aPrev)
% Every entry scaled near [-1, 1], zero duplicates
qNorm      = 2.0 * (q7 - ctx.limLo) ./ ctx.limSpan - 1.0;        % 7D in [-1, 1] (encodes limit distance!)
aPrevNorm  = aPrev(:)' / ctx.cfg.maxIncrement;                   % 7D in [-1, 1]
ePosScaled = max(-2.0, min(2.0, ev / 0.10));                     % 3D ~[-1, 1]
distScaled = min(2.0, norm(ev) / 0.10);                          % 1D [0, 2]
oriScaled  = min(3.0, th / deg2rad(20.0));                       % 1D [0, 3]
obs = [qNorm'; aPrevNorm'; ePosScaled'; distScaled; c'; d'; oriScaled];
end

function [obs, ls] = envReset(ctx)
cfg = ctx.cfg;
m   = max(cfg.limitMargin, 0.20); % guarantee safe spawn away from hard limits
safeLo = ctx.limLo + m;
safeHi = ctx.limHi - m;
spread = cfg.resetSpread;

for outer = 1:5000
    % Natural start pose around ready configuration
    q0 = ctx.qReady + spread * (2 * rand(1, 7) - 1);
    if any(q0 < safeLo | q0 > safeHi), continue, end
    [p0, c0] = tcp(ctx, q0);
    if any(p0 < cfg.boxLo | p0 > cfg.boxHi) || collides(ctx, q0), continue, end

    for t = 1:250
        qg = q0 + cfg.qDeltaMax * (2 * rand(1, 7) - 1);
        if any(qg < safeLo | qg > safeHi), continue, end
        [pg, dg] = tcp(ctx, qg);
        travel = norm(pg - p0);
        turnDeg = acosd(max(-1, min(1, dot(c0, dg))));
        if all(pg >= cfg.boxLo & pg <= cfg.boxHi) ...
                && travel >= cfg.travelMin && travel <= cfg.travelMax ...
                && turnDeg <= cfg.maxTurnDeg && ~collides(ctx, qg)
            ls = struct('q', q0, 'qGoal', qg, 'pGoal', pg, 'dGoal', dg, ...
                        'object', pg + 0.3 * dg, 'aPrev', zeros(7, 1), ...
                        'steps', 0, 'outcome', "running", 'ep', 0, 'th', 0);
            [ls.ep, ls.th, ev, c, d] = taskErr(ctx, q0, ls);
            obs = makeObs(ctx, q0, ev, c, d, ls.th, ls.aPrev);
            return
        end
    end
end
error('envReset failed to sample a valid collision-free start/goal pair.');
end

function [obs, r, isDone, ls] = envStep(a, ls, ctx)
cfg = ctx.cfg;
maxInc = cfg.maxIncrement;

% Clip each joint increment strictly to [-maxInc, +maxInc] rad
aClip = max(min(a(:), maxInc), -maxInc);
qPrev = ls.q;
qCand = qPrev + aClip';
ls.steps = ls.steps + 1;

epPrev = ls.ep;
thPrev = ls.th;

% Check hard joint limits & exhaustive self-collision BEFORE committing move
outLim  = any(qCand < ctx.limLo | qCand > ctx.limHi);
inCol   = false;
if ~outLim
    inCol = collides(ctx, qCand);
end
failure = outLim || inCol;

if failure
    % Reject unsafe move: stay at last safe pose and terminate episode with -100
    ls.q = qPrev;
else
    ls.q = qCand;
end

[ls.ep, ls.th, ev, c, d] = taskErr(ctx, ls.q, ls);
success = ~failure && ls.ep <= cfg.posTol && rad2deg(ls.th) <= cfg.oriTolDeg;

% 1) Position progress (capped so policy doesn't rush wildly)
rPos = max(-2.0, min(2.0, cfg.posProgW * (epPrev - ls.ep)));

% 2) Orientation progress (capped)
rOri = max(-1.5, min(1.5, cfg.oriProgW * (thPrev - ls.th)));

% 3) Time cost (every step, so hovering is never free)
rTime = -cfg.timeCost;

% 4) Soft joint-margin barrier (starts penalizing at margin = 0.15 rad)
mg = cfg.limitMargin;
dLo = max(0, (ctx.limLo + mg - ls.q) / mg);
dHi = max(0, (ls.q - (ctx.limHi - mg)) / mg);
rMargin = -cfg.marginW * sum(dLo.^2 + dHi.^2);

% 5) Effort cost (prevents tanh saturation & bang-bang)
rEffort = -cfg.effortW * mean((aClip / maxInc).^2);

% 6) Smoothness cost (penalizes rapid sign flips / chatter)
rSmooth = -cfg.smoothW * mean(((aClip - ls.aPrev) / maxInc).^2);

% 7) Singularity penalty (minimum singular value of 6x7 arm Jacobian)
J = geometricJacobian(ctx.robot, [ls.q ctx.g ctx.g], ctx.ee);
sigmaMin = min(svd(J(:, 1:7)));
rSing = -cfg.singW * max(0, 1.0 - sigmaMin / 0.05)^2;

% 8-10) Terminal reward (+100 success, -100 fail, 0 timeout)
rTerm = 0.0;
if success
    rTerm = cfg.succBonus;
    ls.outcome = "success";
elseif outLim
    rTerm = -cfg.failPenalty;
    ls.outcome = "failure (joint limit)";
elseif inCol
    rTerm = -cfg.failPenalty;
    ls.outcome = "failure (collision)";
end

r = rPos + rOri + rTime + rMargin + rEffort + rSmooth + rSing + rTerm;

ls.aPrev = aClip;
isDone = success || failure;
obs = makeObs(ctx, ls.q, ev, c, d, ls.th, aClip);

if ~isempty(ctx.logger)
    ctx.logger.onStep(r, isDone, ls, cfg.maxSteps);
end
end

function [ep, th, ev, c, d] = taskErr(ctx, q7, ls)
[p, c] = tcp(ctx, q7);
ev = ls.pGoal - p;
ep = norm(ev);
objVec = ls.object - p;
d = objVec / norm(objVec);
th = acos(max(-1, min(1, dot(c, d))));
end
