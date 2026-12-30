%% Generate multi-run failure-mode comparison figure from preserved diagnostic logs (Runs 1-8)
set(0, 'DefaultFigureVisible', 'off', 'DefaultFigureColor', 'w', ...
       'DefaultAxesColor', 'w', 'DefaultAxesXColor', 'k', 'DefaultAxesYColor', 'k', 'DefaultTextColor', 'k');
rootDir = fileparts(fileparts(mfilename('fullpath')));
diagDir = fullfile(rootDir, 'diagnostic_runs');
out     = fullfile(rootDir, 'figures');

files = {
    'run1_baseline_collapse.txt',               'Run 1: Baseline Collapse';
    'run2_oscillation_limits.txt',              'Run 2: Oscillation & Limits';
    'run3_boundary_resets_slow_bottleneck.txt', 'Run 3: Bottleneck (MaxMB=100)';
    'run6_fast_step_buffer_reset.txt',          'Run 6: 0.025 rad, ResetBuf';
    'run7_reward_hacking_015.txt',              'Run 7: 0.015 rad, -1.0 Barrier';
    'run8_final_300k.txt',                      'Run 8: Rule-Compliant 0.01 rad'
};

fig = figure('Color', 'w', 'Position', [100 100 1260 450]);
try, theme(fig, 'light'); end
tiledlayout(1, 2, 'TileSpacing', 'compact');

% Panel 1: Stage 1 trajectory comparison
nexttile; hold on; grid on;
cols = [0.85 0.25 0.25; 0.90 0.55 0.15; 0.55 0.35 0.75; 0.20 0.55 0.78; 0.45 0.45 0.45; 0.10 0.60 0.30];
for idx = [1 2 3 5 6]
    fpath = fullfile(diagDir, files{idx, 1});
    if ~isfile(fpath), continue; end
    txt = fileread(fpath);
    tok = regexp(txt, '\[Stage 1 \| Steps\s+(\d+)/\s*\d+ \| Ep\s+\d+\] AvgR:\s*([-\d.]+) \| Succ:\s*([\d.]+)% \| Lim:\s*(\d+)', 'tokens');
    if isempty(tok), continue; end
    steps = cellfun(@(c) str2double(c{1})/1000, tok);
    succ  = cellfun(@(c) str2double(c{3}), tok);
    plot(steps, succ, '-o', 'LineWidth', 1.5, 'MarkerSize', 3.5, 'Color', cols(idx, :), 'DisplayName', files{idx, 2});
end
xlabel('Stage 1 Cumulative Steps (k)');
ylabel('25-Episode Window Success (%)');
title('Stage 1 Learning Stability Across Runs 1–8');
legend('Location', 'best');
ylim([0 85]);

% Panel 2: Stage 1, 2, 3 Overall & Peak Progression (Run 5 vs Run 7 vs Run 8)
nexttile;
metricsR5 = [58.3,  8.8,  4.0, 12.0];
metricsR7 = [47.7, 18.1, 11.7, 24.0];
metricsR8 = [42.4, 14.1, 10.0, 20.0];
b = bar([metricsR5; metricsR7; metricsR8]', 'grouped');
b(1).FaceColor = [0.55 0.55 0.60];
b(2).FaceColor = [0.25 0.50 0.75];
b(3).FaceColor = [0.15 0.58 0.35];
xticklabels({'Stage 1 Overall', 'Stage 2 Overall', 'Stage 3 Overall', 'Stage 3 Peak'});
ylabel('Success Rate (%)');
ylim([0 70]); grid on;
legend({'Run 5 (Unscaled, LF=4)', 'Run 7 (0.015, Reward Hack)', 'Run 8 (0.01, Clean)'}, 'Location', 'northeast');
title('Curriculum Success Progression (Runs 5, 7, 8)');

exportgraphics(fig, fullfile(out, 'p3_failure_modes_comparison.png'), 'Resolution', 200);
disp('Saved p3_failure_modes_comparison.png');
