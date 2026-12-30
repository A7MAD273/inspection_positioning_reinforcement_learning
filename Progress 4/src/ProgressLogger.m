classdef ProgressLogger < handle
    %PROGRESSLOGGER Preallocated handle logger for tracking RL episodes and printing progress.
    properties
        stageName (1,1) string = "Stage 1"
        stageTargetSteps (1,1) double = 75000
        totalSteps (1,1) double = 0
        epCount (1,1) double = 0
        epReward (1,1) double = 0
        maxCap (1,1) double = 30000
        epNum (:,1) double
        epSteps (:,1) double
        epCumSteps (:,1) double
        epOutcome (:,1) string
        epReturn (:,1) double
        epPosErr (:,1) double
        epOriErr (:,1) double
        tStart uint64
        printEveryEpisodes (1,1) double = 25
    end

    methods
        function obj = ProgressLogger(stageName, stageTargetSteps, printEveryEpisodes)
            if nargin >= 1, obj.stageName = stageName; end
            if nargin >= 2, obj.stageTargetSteps = stageTargetSteps; end
            if nargin >= 3, obj.printEveryEpisodes = printEveryEpisodes; end
            obj.resetStage(stageName, stageTargetSteps);
        end

        function resetStage(obj, stageName, stageTargetSteps)
            obj.stageName = stageName;
            obj.stageTargetSteps = stageTargetSteps;
            obj.totalSteps = 0;
            obj.epCount = 0;
            obj.epReward = 0;
            obj.tStart = tic;
            n = obj.maxCap;
            obj.epNum      = zeros(n, 1);
            obj.epSteps    = zeros(n, 1);
            obj.epCumSteps = zeros(n, 1);
            obj.epOutcome  = strings(n, 1);
            obj.epReturn   = zeros(n, 1);
            obj.epPosErr   = zeros(n, 1);
            obj.epOriErr   = zeros(n, 1);
        end

        function onStep(obj, r, isDone, ls, maxSteps)
            obj.totalSteps = obj.totalSteps + 1;
            obj.epReward = obj.epReward + r;
            if isDone || ls.steps >= maxSteps
                obj.epCount = obj.epCount + 1;
                idx = obj.epCount;
                outcome = string(ls.outcome);
                if ~isDone && ls.steps >= maxSteps
                    outcome = "timeout";
                end
                obj.epNum(idx)      = idx;
                obj.epSteps(idx)    = ls.steps;
                obj.epCumSteps(idx) = obj.totalSteps;
                obj.epOutcome(idx)  = outcome;
                obj.epReturn(idx)   = obj.epReward;
                obj.epPosErr(idx)   = 100 * ls.ep;
                obj.epOriErr(idx)   = rad2deg(ls.th);
                obj.epReward = 0;

                if mod(idx, obj.printEveryEpisodes) == 0 || obj.totalSteps >= obj.stageTargetSteps
                    w = max(1, idx - obj.printEveryEpisodes + 1):idx;
                    avgR    = mean(obj.epReturn(w));
                    succPct = 100 * mean(obj.epOutcome(w) == "success");
                    nLim    = sum(obj.epOutcome(w) == "failure (joint limit)");
                    nCol    = sum(obj.epOutcome(w) == "failure (collision)");
                    nTo     = sum(obj.epOutcome(w) == "timeout");
                    avgPos  = mean(obj.epPosErr(w));
                    avgOri  = mean(obj.epOriErr(w));
                    fprintf('[%s | Steps %6d/%6d | Ep %4d] AvgR: %6.2f | Succ: %5.1f%% | Lim:%2d Col:%2d TO:%2d | Pos:%.1fcm Ori:%.1fdeg | %.0fs\n', ...
                        obj.stageName, obj.totalSteps, obj.stageTargetSteps, idx, ...
                        avgR, succPct, nLim, nCol, nTo, avgPos, avgOri, toc(obj.tStart));
                end
            end
        end

        function T = getHistoryTable(obj)
            n = obj.epCount;
            T = table(obj.epNum(1:n), obj.epSteps(1:n), obj.epCumSteps(1:n), obj.epOutcome(1:n), ...
                      obj.epReturn(1:n), obj.epPosErr(1:n), obj.epOriErr(1:n), ...
                'VariableNames', {'Episode','Steps','CumSteps','Outcome','Return','FinalPosErr_cm','FinalOriErr_deg'});
        end
    end
end
