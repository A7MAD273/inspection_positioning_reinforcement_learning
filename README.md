# Inspection Positioning with Reinforcement Learning (Franka Emika Panda, MATLAB)

MCT464 Selected Topics in Robotics & AI, Ain Shams University, Fall 2026. **Team 9.**

The robot moves a virtual tool-mounted camera to an inspection point and points it at an object.
A case is solved when the camera is within **2 cm** and **10°** of the target, with at most 0.01 rad per joint per step,
no joint-limit violation and no self-collision.

![Improved TD3 agent, case 1](show_robot/new_case01.png)

## Results

| Controller | Success (30 unseen cases) | Position error | Pointing error |
|---|---|---|---|
| SAC (Run 8) | 1 / 30 | 28.96 ± 16.14 cm | 56.00 ± 34.49° |
| TD3 (Progress 4, Run 1) | 3 / 30 | 23.26 ± 21.64 cm | 45.77 ± 35.35° |
| Adapted IK | 30 / 30 | 1.54 ± 0.27 cm | 4.22 ± 1.62° |
| **Improved TD3 (Run 2)** * | **30 / 30** | **1.47 ± 0.23 cm** | **3.23 ± 1.41°** |

SAC, TD3 Run 1 and IK share the same environment, reward and test cases.

The Progress 3 report ends with SAC Run 7 (0.015 rad per step). SAC was then retrained as Run 8 with the fixed limit of
0.01 rad per step. The code and checkpoints in `Progress 3/` and all SAC results above are from Run 8.

\* Run 2 uses a different start region, observation and reward, so its 30 cases differ and it is not directly comparable with
the other rows. SAC has not yet been retrained in that environment. The source files call this redesign the "Team 8 recipe";
the approach is credited to Team 8.

## Folders

| Path | Content |
|---|---|
| `progress1/` | Robot setup and forward kinematics |
| `main.m`, `figures/` | Progress 2: environment and validation |
| `Progress 3/` | SAC training, logs of all runs, checkpoints |
| `Progress 4/` | TD3 training, IK controller, comparison on 30 cases |
| `Progress 4/run2_max_accuracy/` | Improved TD3 agent (Run 2) |
| `show_robot/` | Animation and readings of the trained agents |
| `reports/` | Progress reports (PDF) |

## See the robot move

MATLAB R2026b with Robotics System Toolbox and Reinforcement Learning Toolbox. No training is needed:

```matlab
cd show_robot
show_robot          % SAC, TD3 Run 1 and TD3 Run 2, one after another
show_robot('new')   % improved TD3 only
```

## Run the experiments

```matlab
addpath('Progress 4/src')
progress4_train_td3()            % TD3 Run 1, 300,000 steps
progress4_eval_ik_and_sac        % IK and frozen SAC on the 30 cases
progress4_plot_and_compare()     % figures and CSV tables

addpath('Progress 4/run2_max_accuracy/src')
progress4_train_td3_v2()         % improved TD3, 300,000 steps
```

Run 2 was trained with effort and smoothness weights 0.20 and 0.05 (see its log); the source file now contains later values.
