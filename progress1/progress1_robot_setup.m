%% MCT464 Project - Progress 1: Robot setup and forward kinematics
% Team 9, task: Inspection positioning. Follows panda_rl_starter_code.m (sections A, B, C).

%% (A) Fixed settings
cfg.dt           = 0.05;                                 % s, time step
cfg.maxSteps     = 400;                                  % steps per episode (20 s)
cfg.maxIncrement = 0.01;                                 % rad, max joint increment per step
cfg.box          = [0.30 0.65; -0.30 0.30; 0.15 0.60];   % workspace box [min max] for x; y; z (m)
cfg.posTol       = 0.02;                                 % m, position tolerance
cfg.oriTolDeg    = 10;                                   % deg, pointing tolerance
cfg.trainSeed    = 1;
cfg.evalSeed     = 2;

%% (B) Common network size
netSize.hiddenUnits = 128;
netSize.numLayers   = 2;

%% (C) Robot
robot  = loadrobot('frankaEmikaPanda', 'DataFormat', 'row');   % 7 arm joints + 2 finger joints
eeName = 'panda_hand';                                          % last body of the model
tcpOffset = 0.1034;                                             % m, panda_hand -> TCP along z (camera point)
qReady = [0 -0.785 0 -2.356 0 1.571 0.785];                     % home (ready) pose
g      = 0.04;                                                  % fixed gripper opening
showdetails(robot);
nJoints = numel(homeConfiguration(robot))                       % 9 = 7 arm + 2 fingers
pandaLimits = jointLimitTable(robot)

%% Self-collision rule: ignore the mesh contacts that already exist in the ready pose
[~, sepReady] = checkCollision(robot, fullConfig(qReady, g), 'SkippedSelfCollisions', 'adjacent', 'Exhaustive', 'on');
ignorePairs = isnan(sepReady);
names = [robot.BodyNames, {robot.BaseName}];
[i, j] = find(triu(ignorePairs));
ignoredPairs = table(string(names(i))', string(names(j))', 'VariableNames', {'Body1', 'Body2'})
collisionAtReady = checkArmCollision(robot, fullConfig(qReady, g), ignorePairs)   % must be 0

%% Home and task start configurations
qHome = qReady;
rng(cfg.trainSeed)
for attempt = 1:5000                                    % random start: hand in the box, no collision
    q = randomConfiguration(robot);  q = q(1:7);
    p = tform2trvec(tcpTransform(robot, fullConfig(q, g), eeName, tcpOffset));   % TCP position
    if all(p' >= cfg.box(:,1) & p' <= cfg.box(:,2)) && ~checkArmCollision(robot, fullConfig(q, g), ignorePairs)
        qStart = q;  break
    end
end
attempt

%% Forward kinematics
T_home  = tcpTransform(robot, fullConfig(qHome,  g), eeName, tcpOffset)     % TCP (end-effector) pose
T_start = tcpTransform(robot, fullConfig(qStart, g), eeName, tcpOffset)
fkTable = table(["Home"; "Task start"], rad2deg([qHome; qStart]), ...
    [tform2trvec(T_home); tform2trvec(T_start)], ...
    rad2deg([rotm2eul(T_home(1:3,1:3), 'ZYX'); rotm2eul(T_start(1:3,1:3), 'ZYX')]), ...
    [T_home(1:3,3)'; T_start(1:3,3)'], ...                % camera axis = z axis of the TCP frame
    'VariableNames', {'Config', 'q_deg', 'Position_m', 'YawPitchRoll_deg', 'CameraAxis'})
handHome = tform2trvec(getTransform(robot, fullConfig(qHome, g), eeName))   % check: panda_hand 0.1034 m behind the TCP

%% Figure
fig = figure('Color', 'w', 'Position', [100 100 1200 560]);
try, theme(fig, 'light'); end
drawScene(subplot(1,2,1), robot, fullConfig(qHome,  g), eeName, tcpOffset, cfg.box, 'Home (qReady)');
drawScene(subplot(1,2,2), robot, fullConfig(qStart, g), eeName, tcpOffset, cfg.box, 'Task start (trainSeed = 1)');
exportgraphics(fig, 'panda_fk.png', 'Resolution', 200)

%% Helper functions
function q = fullConfig(q7, g)
q = [q7, g, g];                                           % 7 arm joints + fixed fingers
end

function T = tcpTransform(robot, q, eeName, tcpOffset)
Toff = eye(4);  Toff(3,4) = tcpOffset;                  % fixed offset along z of panda_hand
T = getTransform(robot, q, eeName) * Toff;
end

function collided = checkArmCollision(robot, q, ignorePairs)
[~, sep] = checkCollision(robot, q, 'SkippedSelfCollisions', 'adjacent', 'Exhaustive', 'on');
collided = any(isnan(sep(~ignorePairs)));                % NaN = contact
end

function drawScene(ax, robot, q, eeName, tcpOffset, box, ttl)
show(robot, q, 'Parent', ax, 'Frames', 'off', 'PreservePlot', false); hold(ax, 'on')
T = tcpTransform(robot, q, eeName, tcpOffset);  p = T(1:3,4)';  c = T(1:3,3)';   % TCP frame
plotTransforms(p, rotm2quat(T(1:3,1:3)), 'FrameSize', 0.12, 'Parent', ax)
quiver3(ax, p(1), p(2), p(3), 0.3*c(1), 0.3*c(2), 0.3*c(3), 'AutoScale', 'off', ...
    'Color', 'k', 'LineWidth', 2.5, 'MaxHeadSize', 0.8)  % camera axis
text(ax, p(1), p(2), p(3) + 0.09, 'TCP (camera)', 'FontWeight', 'bold')
[X, Y, Z] = ndgrid(box(1,:), box(2,:), box(3,:));  V = [X(:) Y(:) Z(:)];
E = [1 2; 3 4; 5 6; 7 8; 1 3; 2 4; 5 7; 6 8; 1 5; 2 6; 3 7; 4 8];
for e = 1:12, plot3(ax, V(E(e,:),1), V(E(e,:),2), V(E(e,:),3), 'k--'), end
view(ax, 135, 20); axis(ax, [-0.25 0.85 -0.55 0.55 0 1.05]); daspect(ax, [1 1 1])
title(ax, ttl); ax.Toolbar.Visible = 'off';
end

function tbl = jointLimitTable(robot)
names = strings(0,1); lo = []; hi = [];
for k = 1:numel(robot.Bodies)
    jnt = robot.Bodies{k}.Joint;
    if ~strcmp(jnt.Type, 'fixed')
        names(end+1,1) = string(jnt.Name); lo(end+1,1) = jnt.PositionLimits(1); hi(end+1,1) = jnt.PositionLimits(2); %#ok<AGROW>
    end
end
tbl = table(names, lo, hi, 'VariableNames', {'Joint', 'Lower', 'Upper'});
end
