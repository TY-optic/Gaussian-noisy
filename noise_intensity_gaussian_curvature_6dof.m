clear; clc; close all;

%% ========================= 用户参数 =====================================
% 基于高斯曲率二维粗配准 + lsqnonlin 三维精配准的 6DoF 噪声强度 Monte Carlo 统计
% 与以下现有脚本保持一致的数据来源与评价口径：
%   1) generate_noisy_peaks_subaps_6dof.m
%   2) step1_gaussian_curvature_2d.m
%   3) step2_gaussian_lsqnonlin.m
%
% 输出：
%   figures/noise_intensity_gaussian_curvature_6dof/
%       noise_intensity_gaussian_curvature_6dof_results.mat
%       noise_intensity_gaussian_curvature_6dof_summary.csv
%       fig_noise_intensity_gaussian_curvature_6dof.pdf
%       fig_noise_intensity_gaussian_curvature_6dof.png

sigmaList_um = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20];
Lc_mm        = 1.5;
Nmc          = 20;
baseSeed     = 2026;

generatorFcn = 'generate_noisy_peaks_subaps_6dof';

pose6dof = struct( ...
    'tx_mm',  [], ...
    'ty_mm',  [], ...
    'tz_mm',   0.010, ...
    'rx_deg',  0.020, ...
    'ry_deg', -0.040, ...
    'rz_deg',  0.200);

outDir = fullfile(pwd, 'figures', 'noise_intensity_gaussian_curvature_6dof');
if ~exist(outDir, 'dir')
    mkdir(outDir);
end

%% ========================= 参数设置 =====================================
cfg = struct();

% -------- step1: Gaussian curvature 2D coarse/fine --------
cfg.step1 = struct();
cfg.step1.sagSmoothSigmaPix = 1.25;
cfg.step1.curvMarginPix     = 3;
cfg.step1.clipSigma         = 6.0;
cfg.step1.thetaSearchDeg    = -4.0 : 0.05 : 4.0;
cfg.step1.minOverlapPix     = 1200;
cfg.step1.doFineRefine      = true;
cfg.step1.thetaFineSpanDeg  = 0.12;
cfg.step1.thetaFineNum      = 13;
cfg.step1.shiftFineSpanPx   = 1.2;
cfg.step1.shiftFineNum      = 13;
cfg.step1.maskInterpThresh  = 0.85;

% -------- step2: lsqnonlin 3D refine --------
cfg.step2 = struct();
cfg.step2.minCandidatePts      = 800;
cfg.step2.useStep1OverlapOnly  = true;
cfg.step2.normalSmoothSigmaPix = 1.0;
cfg.step2.maskInterpThresh     = 0.55;
cfg.step2.lambdaMaskPenalty    = 2.0e-2;
cfg.step2.lambdaRxRy           = 2.0e-3;
cfg.step2.lambdaTz             = 2.0e-3;
cfg.step2.bound = struct();
cfg.step2.bound.rxDeg = 1.0;
cfg.step2.bound.ryDeg = 1.0;
cfg.step2.bound.rzDeg = 2.0;
cfg.step2.bound.txMM  = 1.5;
cfg.step2.bound.tyMM  = 1.5;
cfg.step2.bound.tzMM  = 0.2;
cfg.step2.maxSearchPts = inf;
cfg.step2.maxEvalPts   = inf;
cfg.step2.use_lsqnonlin = (exist('lsqnonlin', 'file') == 2);
cfg.step2.maxIter       = 80;
cfg.step2.maxFunEval    = 5000;
cfg.step2.stepTol       = 1e-12;
cfg.step2.funTol        = 1e-12;
cfg.step2.optTol        = 1e-12;

% -------- 统一评价口径 --------
cfg.eval = struct();
cfg.eval.search = struct();
cfg.eval.search.minOverlapFrac = 0.12;
cfg.eval.search.minOverlapPts  = 150;
cfg.eval.stats = struct();
cfg.eval.stats.innerErodeRadius = 2;

% -------- 绘图 --------
cfg.plot = struct();
cfg.plot.fontName   = 'Times New Roman';
cfg.plot.lineWidth  = 1.6;
cfg.plot.markerSize = 7;

set(groot, 'defaultAxesFontName', cfg.plot.fontName);
set(groot, 'defaultTextFontName', cfg.plot.fontName);

%% ========================= 主循环 =======================================
nSigma = numel(sigmaList_um);
allTrial = cell(nSigma, Nmc);

rmseMat_mm        = nan(nSigma, Nmc);
innerRmseMat_mm   = nan(nSigma, Nmc);
overlapRmseMat_mm = nan(nSigma, Nmc);
solveTimeMat_s    = nan(nSigma, Nmc);
etMat_mm          = nan(nSigma, Nmc);
eRMat_deg         = nan(nSigma, Nmc);
actualNoiseMat_um = nan(nSigma, Nmc);
exitFlagMat       = nan(nSigma, Nmc);

fprintf('============================================================\n');
fprintf('Gaussian-curvature 6DoF 噪声强度 Monte Carlo 统计开始\n');
fprintf('Lc = %.3f mm, Nmc = %d\n', Lc_mm, Nmc);
fprintf('sigma_n_um = [%s]\n', num2str(sigmaList_um));
fprintf('Generator = %s\n', generatorFcn);
fprintf('============================================================\n');

for i = 1:nSigma
    sigma_n_um = sigmaList_um(i);
    fprintf('\n------------------------------------------------------------\n');
    fprintf('Sigma %d/%d : sigma_n = %.4f um\n', i, nSigma, sigma_n_um);
    fprintf('------------------------------------------------------------\n');

    for k = 1:Nmc
        rngSeed = baseSeed + 1000*i + k;
        Ttrial = struct();
        Ttrial.seed = rngSeed;
        Ttrial.sigma_n_um = sigma_n_um;
        Ttrial.Lc_mm = Lc_mm;
        Ttrial.success = false;
        Ttrial.error_message = '';

        try
            [subA_raw, subB_raw, truth_raw] = feval(generatorFcn, sigma_n_um, Lc_mm, rngSeed, pose6dof);

            % -------- 数据准备 --------
            data = prepare_gaussian_case_from_generator(subA_raw, subB_raw, truth_raw, cfg);
            Ttrial.actualNoise_um = 1e3 * truth_raw.rmse_noise_actual;

            % -------- Step1: Gaussian curvature 2D 粗/细配准 --------
            [KA, maskKA, ZA_smooth, auxA] = build_gaussian_curvature_map(data.localA, cfg.step1);
            [KB, maskKB, ZB_smooth, auxB] = build_gaussian_curvature_map(data.localB, cfg.step1);

            coarse2d = coarse_search_gaussian_se2( ...
                KA, maskKA, KB, maskKB, ...
                data.localA.X, data.localA.Y, data.localB.X, data.localB.Y, ...
                cfg.step1);

            if cfg.step1.doFineRefine
                fine2d = refine_search_gaussian_se2( ...
                    KA, maskKA, KB, maskKB, ...
                    data.localA.X, data.localA.Y, data.localB.X, data.localB.Y, ...
                    coarse2d, cfg.step1);
            else
                fine2d = coarse_to_fine_passthrough(coarse2d);
            end

            % -------- Step2: lsqnonlin 3D 精配准 --------
            modelA = build_surface_model_A_from_local(data.localA, ZA_smooth, cfg.step2);
            p0 = build_initial_pose_from_step1(fine2d);
            [PBcand, metaCand] = build_candidate_points_from_step1(data.localA, data.localB, fine2d, p0, cfg.step2);

            if size(PBcand, 1) < cfg.step2.minCandidatePts
                error('候选点数不足：%d < %d', size(PBcand,1), cfg.step2.minCandidatePts);
            end

            stat0 = evaluate_pose_against_surface(PBcand, p0, modelA, cfg.step2);
            [lb, ub] = build_pose_bounds(p0, cfg.step2);

            tSolve = tic;
            if cfg.step2.use_lsqnonlin
                fun = @(p) residual_pose_point2surface(p, PBcand, modelA, cfg.step2);
                opts = optimoptions('lsqnonlin', ...
                    'Algorithm', 'trust-region-reflective', ...
                    'Display', 'off', ...
                    'SpecifyObjectiveGradient', false, ...
                    'MaxIterations', cfg.step2.maxIter, ...
                    'MaxFunctionEvaluations', cfg.step2.maxFunEval, ...
                    'FunctionTolerance', cfg.step2.funTol, ...
                    'StepTolerance', cfg.step2.stepTol, ...
                    'OptimalityTolerance', cfg.step2.optTol);

                [pEst, ~, residual, exitflag, output] = lsqnonlin(fun, p0, lb, ub, opts); 
                resnorm = sum(residual.^2);
            else
                objFun = @(p) sum(residual_pose_point2surface(project_to_box(p, lb, ub), PBcand, modelA, cfg.step2).^2);
                opts = optimset('Display', 'off', ...
                    'MaxIter', cfg.step2.maxIter, ...
                    'MaxFunEvals', cfg.step2.maxFunEval, ...
                    'TolX', cfg.step2.stepTol, ...
                    'TolFun', cfg.step2.funTol);
                pEst = fminsearch(objFun, p0, opts);
                pEst = project_to_box(pEst, lb, ub);
                residual = residual_pose_point2surface(pEst, PBcand, modelA, cfg.step2);
                exitflag = 1;
                output = struct('algorithm', 'fminsearch');
                resnorm = sum(residual.^2);
            end
            solveTime = toc(tSolve);

            stat1 = evaluate_pose_against_surface(PBcand, pEst, modelA, cfg.step2);
            reg = gaussian_pose_to_reg(pEst);
            reg = attach_overlap_metrics_to_reg(reg, data.A, data.B, cfg.eval);
            truthRel = true_relative_pose(data.subapA_pose, data.subapB_pose);
            poseErr = evaluate_pose_error_gaussian(reg, truthRel);

            [fusedMap, errMap, unionMask, stats, ZAmap, ZBmap, overlapMaskMap, innerMask] = ...
                fuse_and_evaluate_6dof_gaussian(data.truth, data.A, data.B, reg, cfg.eval);

            rmseMat_mm(i, k)        = stats.fusedRMSE;
            innerRmseMat_mm(i, k)   = stats.innerRMSE;
            overlapRmseMat_mm(i, k) = reg.overlapRMSE;
            solveTimeMat_s(i, k)    = solveTime;
            etMat_mm(i, k)          = poseErr.et_mm;
            eRMat_deg(i, k)         = poseErr.eR_deg;
            actualNoiseMat_um(i, k) = Ttrial.actualNoise_um;
            exitFlagMat(i, k)       = exitflag;

            Ttrial.success      = true;
            Ttrial.step1_coarse = coarse2d;
            Ttrial.step1_fine   = fine2d;
            Ttrial.curvA        = KA;
            Ttrial.curvB        = KB;
            Ttrial.curvMaskA    = maskKA;
            Ttrial.curvMaskB    = maskKB;
            Ttrial.sagA_smooth  = ZA_smooth;
            Ttrial.sagB_smooth  = ZB_smooth;
            Ttrial.auxA         = auxA;
            Ttrial.auxB         = auxB;
            Ttrial.modelA       = rmfield(modelA, {'Zfill','dZdx','dZdy','mask'});
            Ttrial.candidateMeta = metaCand;
            Ttrial.numCandidatePts = size(PBcand,1);
            Ttrial.truthRel     = truthRel;
            Ttrial.reg          = reg;
            Ttrial.poseErr      = poseErr;
            Ttrial.initialResidualStat = stat0;
            Ttrial.finalResidualStat   = stat1;
            Ttrial.stats        = stats;
            Ttrial.fusedMap     = fusedMap;
            Ttrial.errMap       = errMap;
            Ttrial.unionMask    = unionMask;
            Ttrial.overlapMaskMap = overlapMaskMap;
            Ttrial.innerMask    = innerMask;
            Ttrial.ZAmap        = ZAmap;
            Ttrial.ZBmap        = ZBmap;
            Ttrial.solveTime_s  = solveTime;
            Ttrial.exitflag     = exitflag;
            Ttrial.output       = output;
            Ttrial.resnorm      = resnorm;

            fprintf(['  MC %02d/%02d | actual noise = %.4f um | fused RMSE = %.4f um | ' ...
                     'e_t = %.4f um | e_R = %.4e deg | overlap RMSE = %.4f um | t = %.3f s\n'], ...
                k, Nmc, Ttrial.actualNoise_um, 1e3*stats.fusedRMSE, ...
                1e3*poseErr.et_mm, poseErr.eR_deg, 1e3*reg.overlapRMSE, solveTime);

        catch ME
            Ttrial.success = false;
            Ttrial.error_message = ME.message;
            fprintf('  MC %02d/%02d | FAILED | %s\n', k, Nmc, ME.message);
        end

        allTrial{i, k} = Ttrial;
    end
end

%% ========================= 统计汇总 =====================================
meanRmse_um      = 1e3 * mean(rmseMat_mm, 2, 'omitnan');
stdRmse_um       = 1e3 * std(rmseMat_mm, 0, 2, 'omitnan');
meanInnerRmse_um = 1e3 * mean(innerRmseMat_mm, 2, 'omitnan');
stdInnerRmse_um  = 1e3 * std(innerRmseMat_mm, 0, 2, 'omitnan');
meanOvRmse_um    = 1e3 * mean(overlapRmseMat_mm, 2, 'omitnan');
stdOvRmse_um     = 1e3 * std(overlapRmseMat_mm, 0, 2, 'omitnan');
meanEt_um        = 1e3 * mean(etMat_mm, 2, 'omitnan');
stdEt_um         = 1e3 * std(etMat_mm, 0, 2, 'omitnan');
meanER_deg       = mean(eRMat_deg, 2, 'omitnan');
stdER_deg        = std(eRMat_deg, 0, 2, 'omitnan');
meanSolve_s      = mean(solveTimeMat_s, 2, 'omitnan');
stdSolve_s       = std(solveTimeMat_s, 0, 2, 'omitnan');
meanNoise_um     = mean(actualNoiseMat_um, 2, 'omitnan');
stdNoise_um      = std(actualNoiseMat_um, 0, 2, 'omitnan');
successRate      = mean(isfinite(rmseMat_mm), 2, 'omitnan');

summaryTbl = table( ...
    sigmaList_um(:), meanNoise_um, stdNoise_um, ...
    meanRmse_um, stdRmse_um, ...
    meanInnerRmse_um, stdInnerRmse_um, ...
    meanOvRmse_um, stdOvRmse_um, ...
    meanEt_um, stdEt_um, ...
    meanER_deg, stdER_deg, ...
    meanSolve_s, stdSolve_s, ...
    successRate, ...
    'VariableNames', { ...
    'sigma_n_set_um', 'sigma_n_actual_mean_um', 'sigma_n_actual_std_um', ...
    'fused_RMSE_mean_um', 'fused_RMSE_std_um', ...
    'inner_RMSE_mean_um', 'inner_RMSE_std_um', ...
    'overlap_RMSE_mean_um', 'overlap_RMSE_std_um', ...
    'e_t_mean_um', 'e_t_std_um', ...
    'e_R_mean_deg', 'e_R_std_deg', ...
    'solve_time_mean_s', 'solve_time_std_s', ...
    'success_rate'});

disp(' ');
disp('===================== Summary table =====================');
disp(summaryTbl);

writetable(summaryTbl, fullfile(outDir, 'noise_intensity_gaussian_curvature_6dof_summary.csv'));
save(fullfile(outDir, 'noise_intensity_gaussian_curvature_6dof_results.mat'), ...
    'cfg', 'generatorFcn', 'sigmaList_um', 'Lc_mm', 'Nmc', 'baseSeed', 'pose6dof', ...
    'allTrial', 'rmseMat_mm', 'innerRmseMat_mm', 'overlapRmseMat_mm', ...
    'solveTimeMat_s', 'etMat_mm', 'eRMat_deg', 'actualNoiseMat_um', ...
    'exitFlagMat', 'summaryTbl');

%% ========================= 误差棒绘图 ===================================
fig = figure('Color', 'w', 'Position', [120 120 760 520]);
ax = axes(fig); 
hold(ax, 'on');
box(ax, 'on');
grid(ax, 'on');

errorbar(ax, sigmaList_um, meanRmse_um, stdRmse_um, '-o', ...
    'LineWidth', cfg.plot.lineWidth, 'MarkerSize', cfg.plot.markerSize, ...
    'CapSize', 10);

xlabel(ax, '$\\sigma_n$ ($\\mu$m)', 'Interpreter', 'latex');
ylabel(ax, 'Fused RMSE ($\\mu$m)', 'Interpreter', 'latex');
title(ax, sprintf('Gaussian-curvature 6DoF noise-intensity robustness (L_c = %.2f mm, N = %d)', Lc_mm, Nmc), ...
    'Interpreter', 'none');
set(ax, 'FontSize', 12, 'LineWidth', 1.0);

exportgraphics(fig, fullfile(outDir, 'fig_noise_intensity_gaussian_curvature_6dof.pdf'), 'ContentType', 'vector');
exportgraphics(fig, fullfile(outDir, 'fig_noise_intensity_gaussian_curvature_6dof.png'), 'Resolution', 300);

fprintf('\n结果已保存到: %s\n', outDir);

%% ========================================================================
%% 局部函数
%% ========================================================================
function data = prepare_gaussian_case_from_generator(subA_raw, subB_raw, truth_raw, cfg)
    [localA, poseA] = build_local_grid_subap(subA_raw);
    [localB, poseB] = build_local_grid_subap(subB_raw);

    truth = struct();
    truth.X    = double(truth_raw.Xm);
    truth.Y    = double(truth_raw.Ym);
    truth.Z    = double(truth_raw.Z_clean);
    truth.mask = logical(truth_raw.mask) & isfinite(truth.Z);

    A = build_measured_subap_from_local(localA, poseA, cfg.step2.maxSearchPts, cfg.step2.maxEvalPts);
    B = build_measured_subap_from_local(localB, poseB, cfg.step2.maxSearchPts, cfg.step2.maxEvalPts);

    data = struct();
    data.truth       = truth;
    data.localA      = localA;
    data.localB      = localB;
    data.A           = A;
    data.B           = B;
    data.subapA_pose = poseA;
    data.subapB_pose = poseB;
end

function [local, pose] = build_local_grid_subap(sub_raw)
    ds   = double(sub_raw.ds);
    Rsub = double(sub_raw.Rsub);

    xVec = -Rsub : ds : Rsub;
    yVec = -Rsub : ds : Rsub;
    [X, Y] = meshgrid(xVec, yVec);

    Z    = nan(size(X));
    mask = false(size(X));

    ix = round((double(sub_raw.x(:)) - xVec(1)) / ds) + 1;
    iy = round((double(sub_raw.y(:)) - yVec(1)) / ds) + 1;

    valid = ix >= 1 & ix <= numel(xVec) & iy >= 1 & iy <= numel(yVec) & isfinite(sub_raw.z(:));
    ix = ix(valid);
    iy = iy(valid);
    zv = double(sub_raw.z(valid));

    ind = sub2ind(size(Z), iy, ix);
    Z(ind) = zv;
    mask(ind) = true;

    local = struct();
    local.X = X;
    local.Y = Y;
    local.Z = Z;
    local.mask = mask;
    local.ds   = ds;
    local.Rsub = Rsub;
    if isfield(sub_raw, 'c')
        local.c2d = double(sub_raw.c(:)).';
    else
        local.c2d = double(sub_raw.pose_t(1:2)).';
    end
    if isfield(sub_raw, 'theta')
        local.theta2d = double(sub_raw.theta);
    else
        eul_deg = rotm_to_eul_zyx_deg(double(sub_raw.pose_R));
        local.theta2d = deg2rad(eul_deg(3));
    end

    pose = struct();
    pose.R_w = double(sub_raw.pose_R);
    pose.T_w = double(sub_raw.pose_t(:));
    pose.Rsub = Rsub;
    pose.ds = ds;
end

function M = build_measured_subap_from_local(local, pose, maxSearchPts, maxEvalPts)
    X = double(local.X);
    Y = double(local.Y);
    Z = double(local.Z);
    mask = logical(local.mask) & isfinite(Z);

    xL = X(mask);
    yL = Y(mask);
    zL = Z(mask);

    P = pose.R_w * [xL(:).'; yL(:).'; zL(:).'] + pose.T_w(:);
    xW = P(1,:).';
    yW = P(2,:).';
    zW = P(3,:).';

    xVec = X(1,:);
    yVec = Y(:,1);
    Zg = Z;
    Zg(~mask) = NaN;

    Fgrid = griddedInterpolant({yVec, xVec}, Zg, 'linear', 'none');

    M = struct();
    M.pose          = pose;
    M.xLocal        = xL(:);
    M.yLocal        = yL(:);
    M.zLocal        = zL(:);
    M.xWorld        = xW(:);
    M.yWorld        = yW(:);
    M.zWorld        = zW(:);
    M.n             = numel(M.xLocal);
    M.Fgrid         = Fgrid;
    M.idxSearch     = pick_subsample_indices(M.n, maxSearchPts);
    M.idxEval       = pick_subsample_indices(M.n, maxEvalPts);
end

function idx = pick_subsample_indices(n, maxN)
    if isinf(maxN) || maxN >= n || maxN <= 0
        idx = (1:n).';
        return;
    end
    idx = round(linspace(1, n, maxN));
    idx = unique(max(min(idx, n), 1)).';
end

function [Knorm, evalMask, Zsmooth, aux] = build_gaussian_curvature_map(sub, params)
    Zsmooth = masked_gaussian_filter(sub.Z, sub.mask, params.sagSmoothSigmaPix);
    Zfill   = fill_invalid_by_nearest(sub.X, sub.Y, Zsmooth, sub.mask);

    dx = sub.ds;
    dy = sub.ds;

    [Zx, Zy]   = gradient(Zfill, dx, dy);
    [Zxx, Zxy] = gradient(Zx, dx, dy);
    [Zyx, Zyy] = gradient(Zy, dx, dy);
    Zxy = 0.5 * (Zxy + Zyx);

    K = (Zxx .* Zyy - Zxy.^2) ./ (1 + Zx.^2 + Zy.^2).^2;

    evalMask = erode_mask_square(sub.mask, params.curvMarginPix);
    evalMask = evalMask & isfinite(K);
    if nnz(evalMask) < 16
        evalMask = sub.mask & isfinite(K);
    end

    kval = K(evalMask);
    mu = median(kval, 'omitnan');
    sig = 1.4826 * median(abs(kval - mu), 'omitnan');
    if ~(isfinite(sig) && sig > 0)
        sig = std(kval, 0, 'omitnan');
    end
    if ~(isfinite(sig) && sig > 0)
        sig = 1;
    end

    Knorm = nan(size(K));
    Knorm(evalMask) = (K(evalMask) - mu) / sig;
    Knorm(evalMask) = max(min(Knorm(evalMask), params.clipSigma), -params.clipSigma);

    aux = struct();
    aux.Kraw = K;
    aux.Zx   = Zx;
    aux.Zy   = Zy;
    aux.Zxx  = Zxx;
    aux.Zxy  = Zxy;
    aux.Zyy  = Zyy;
end

function coarse = coarse_search_gaussian_se2(A, MA, B, MB, XA, YA, XB, YB, params)
    xVecA = XA(1,:);
    yVecA = YA(:,1);

    bestScore = -inf;
    bestThetaDeg = 0;
    bestRowShift = 0;
    bestColShift = 0;
    thetaScores = nan(size(params.thetaSearchDeg));

    for i = 1:numel(params.thetaSearchDeg)
        thDeg = params.thetaSearchDeg(i);
        thRad = deg2rad(thDeg);

        [Br, MBr] = warp_B_to_A_grid(B, MB, XB, YB, XA, YA, thRad, 0, 0);
        [scoreMap, ~] = masked_ncc_full_integer(A, MA, Br, MBr, params.minOverlapPix);

        if all(~isfinite(scoreMap(:)))
            thetaScores(i) = NaN;
            continue;
        end

        [curBestScore, idx] = max(scoreMap(:));
        thetaScores(i) = curBestScore;

        if curBestScore > bestScore
            [ir, ic] = ind2sub(size(scoreMap), idx);
            m = size(A,1);
            n = size(A,2);
            rowShift = ir - m;
            colShift = ic - n;

            bestScore = curBestScore;
            bestThetaDeg = thDeg;
            bestRowShift = rowShift;
            bestColShift = colShift;
        end
    end

    coarse = struct();
    coarse.score = bestScore;
    coarse.thetaDeg = bestThetaDeg;
    coarse.thetaRad = deg2rad(bestThetaDeg);
    coarse.rowShiftPx = bestRowShift;
    coarse.colShiftPx = bestColShift;
    coarse.ty = bestRowShift * median(diff(yVecA));
    coarse.tx = bestColShift * median(diff(xVecA));
    coarse.thetaScores = thetaScores;
    coarse.thetaSearchDeg = params.thetaSearchDeg;
end

function fine = refine_search_gaussian_se2(A, MA, B, MB, XA, YA, XB, YB, coarse, params)
    dsA = median(diff(XA(1,:)));

    theta0 = coarse.thetaRad;
    tx0 = coarse.tx;
    ty0 = coarse.ty;

    thetaVec = linspace(theta0 - deg2rad(params.thetaFineSpanDeg), ...
                        theta0 + deg2rad(params.thetaFineSpanDeg), ...
                        params.thetaFineNum);

    txVec = linspace(tx0 - params.shiftFineSpanPx*dsA, ...
                     tx0 + params.shiftFineSpanPx*dsA, ...
                     params.shiftFineNum);

    tyVec = linspace(ty0 - params.shiftFineSpanPx*dsA, ...
                     ty0 + params.shiftFineSpanPx*dsA, ...
                     params.shiftFineNum);

    bestScore = -inf;
    bestTheta = theta0;
    bestTx = tx0;
    bestTy = ty0;
    bestOverlapMask = false(size(A));

    for it = 1:numel(thetaVec)
        th = thetaVec(it);
        for ix = 1:numel(txVec)
            tx = txVec(ix);
            for iy = 1:numel(tyVec)
                ty = tyVec(iy);
                [score, overlapMask] = masked_ncc_direct( ...
                    A, MA, B, MB, XA, YA, XB, YB, th, tx, ty, ...
                    params.minOverlapPix, params.maskInterpThresh);

                if score > bestScore
                    bestScore = score;
                    bestTheta = th;
                    bestTx = tx;
                    bestTy = ty;
                    bestOverlapMask = overlapMask;
                end
            end
        end
    end

    fine = struct();
    fine.score = bestScore;
    fine.thetaRad = bestTheta;
    fine.thetaDeg = rad2deg(bestTheta);
    fine.tx = bestTx;
    fine.ty = bestTy;
    fine.overlapMask = bestOverlapMask;
end

function fine = coarse_to_fine_passthrough(coarse)
    fine = struct();
    fine.score = coarse.score;
    fine.thetaRad = coarse.thetaRad;
    fine.thetaDeg = coarse.thetaDeg;
    fine.tx = coarse.tx;
    fine.ty = coarse.ty;
    fine.overlapMask = [];
end

function [Bw, Mw] = warp_B_to_A_grid(B, MB, XB, YB, XA, YA, theta, tx, ty)
    xVecB = XB(1,:);
    yVecB = YB(:,1);

    c = cos(theta);
    s = sin(theta);

    Xb = c .* (XA - tx) + s .* (YA - ty);
    Yb = -s .* (XA - tx) + c .* (YA - ty);

    Bw = interp2(xVecB, yVecB, B, Xb, Yb, 'linear', NaN);
    Mw = interp2(xVecB, yVecB, double(MB), Xb, Yb, 'linear', 0) >= 0.999;
end

function [scoreMap, overlapMap] = masked_ncc_full_integer(A, MA, B, MB, minOverlap)
    A0 = A; B0 = B;
    A0(~MA | ~isfinite(A0)) = 0;
    B0(~MB | ~isfinite(B0)) = 0;

    MA = double(MA);
    MB = double(MB);

    crossAB = conv2(A0, rot90(B0, 2), 'full');
    sumA    = conv2(A0, rot90(MB, 2), 'full');
    sumB    = conv2(MA, rot90(B0, 2), 'full');
    sumA2   = conv2(A0.^2, rot90(MB, 2), 'full');
    sumB2   = conv2(MA, rot90(B0.^2, 2), 'full');
    N       = conv2(MA, rot90(MB, 2), 'full');

    denomN = max(N, 1);
    num = crossAB - (sumA .* sumB) ./ denomN;
    denA = sumA2 - (sumA.^2) ./ denomN;
    denB = sumB2 - (sumB.^2) ./ denomN;
    den = sqrt(max(denA, 0) .* max(denB, 0));

    scoreMap = num ./ den;
    invalid = (N < minOverlap) | ~(den > 0);
    scoreMap(invalid) = -inf;
    overlapMap = N;
end

function [score, overlapMask] = masked_ncc_direct(A, MA, B, MB, XA, YA, XB, YB, theta, tx, ty, minOverlap, maskInterpThresh)
    xVecB = XB(1,:);
    yVecB = YB(:,1);

    c = cos(theta);
    s = sin(theta);

    Xb = c .* (XA - tx) + s .* (YA - ty);
    Yb = -s .* (XA - tx) + c .* (YA - ty);

    Bw = interp2(xVecB, yVecB, B, Xb, Yb, 'linear', NaN);
    Mw = interp2(xVecB, yVecB, double(MB), Xb, Yb, 'linear', 0) >= maskInterpThresh;

    overlapMask = MA & Mw & isfinite(A) & isfinite(Bw);
    if nnz(overlapMask) < minOverlap
        score = -inf;
        return;
    end

    a = A(overlapMask);
    b = Bw(overlapMask);
    a = a - mean(a, 'omitnan');
    b = b - mean(b, 'omitnan');

    da = sqrt(sum(a.^2));
    db = sqrt(sum(b.^2));
    if da <= 0 || db <= 0
        score = -inf;
    else
        score = sum(a .* b) / (da * db);
    end
end

function modelA = build_surface_model_A_from_local(localA, ZA_smooth, params)
    XA = double(localA.X);
    YA = double(localA.Y);
    ZA = double(localA.Z);
    MA = logical(localA.mask) & isfinite(ZA);

    if nargin >= 2 && ~isempty(ZA_smooth)
        Zsmooth = double(ZA_smooth);
    else
        Zsmooth = masked_gaussian_filter(ZA, MA, params.normalSmoothSigmaPix);
    end

    Zfill = fill_invalid_by_nearest(XA, YA, Zsmooth, MA);
    ds = infer_local_ds(XA, YA);
    [dZdx, dZdy] = gradient(Zfill, ds, ds);

    modelA = struct();
    modelA.X     = XA;
    modelA.Y     = YA;
    modelA.xVec  = XA(1,:);
    modelA.yVec  = YA(:,1);
    modelA.Zfill = Zfill;
    modelA.dZdx  = dZdx;
    modelA.dZdy  = dZdy;
    modelA.mask  = MA;
end

function ds = infer_local_ds(X, Y)
    dx = []; dy = [];
    if size(X,2) >= 2, dx = median(abs(diff(X(1,:))), 'omitnan'); end
    if size(Y,1) >= 2, dy = median(abs(diff(Y(:,1))), 'omitnan'); end
    cand = [dx, dy];
    cand = cand(isfinite(cand) & cand > 0);
    if isempty(cand)
        error('无法自动推断局部网格间隔 ds。');
    end
    ds = cand(1);
end

function p0 = build_initial_pose_from_step1(fine)
    p0 = zeros(6,1);
    p0(1) = 0;
    p0(2) = 0;
    p0(3) = fine.thetaRad;
    p0(4) = fine.tx;
    p0(5) = fine.ty;
    p0(6) = 0;
end

function [PBcand, meta] = build_candidate_points_from_step1(localA, localB, fine2d, p0, params)
    XA = double(localA.X);
    YA = double(localA.Y);
    ZA = double(localA.Z);
    MA = logical(localA.mask) & isfinite(ZA);

    XB = double(localB.X);
    YB = double(localB.Y);
    ZB = double(localB.Z);
    MB = logical(localB.mask) & isfinite(ZB);

    overlapMaskA = MA;
    if params.useStep1OverlapOnly && isfield(fine2d, 'overlapMask') && ~isempty(fine2d.overlapMask)
        overlapMaskA = logical(fine2d.overlapMask) & MA;
        if nnz(overlapMaskA) < params.minCandidatePts
            overlapMaskA = MA;
        end
    end

    xA = XA(overlapMaskA);
    yA = YA(overlapMaskA);

    [R0, t0] = posevec_to_rt_internal(p0);
    Rxy = R0(1:2,1:2);
    txy = t0(1:2);

    qA = [xA.'; yA.'];
    qB = Rxy.' * (qA - txy);

    xB = qB(1,:).';
    yB = qB(2,:).';

    zB = interp2(XB(1,:), YB(:,1), ZB, xB, yB, 'linear', NaN);
    mB = interp2(XB(1,:), YB(:,1), double(MB), xB, yB, 'linear', 0) >= 0.95;

    valid = isfinite(zB) & mB;
    PBcand = [xB(valid), yB(valid), zB(valid)];

    meta = struct();
    meta.numRawAOverlap = nnz(overlapMaskA);
    meta.numCandidateFromB = size(PBcand,1);
end

function [lb, ub] = build_pose_bounds(p0, params)
    lb = p0;
    ub = p0;

    lb(1) = -deg2rad(params.bound.rxDeg); ub(1) = deg2rad(params.bound.rxDeg);
    lb(2) = -deg2rad(params.bound.ryDeg); ub(2) = deg2rad(params.bound.ryDeg);
    lb(3) = p0(3) - deg2rad(params.bound.rzDeg); ub(3) = p0(3) + deg2rad(params.bound.rzDeg);
    lb(4) = p0(4) - params.bound.txMM; ub(4) = p0(4) + params.bound.txMM;
    lb(5) = p0(5) - params.bound.tyMM; ub(5) = p0(5) + params.bound.tyMM;
    lb(6) = -params.bound.tzMM; ub(6) = params.bound.tzMM;
end

function r = residual_pose_point2surface(p, PB, modelA, params)
    [R, t] = posevec_to_rt_internal(p);
    PA = apply_transform(PB, R, t);

    x = PA(:,1); y = PA(:,2); z = PA(:,3);

    zA = interp2(modelA.xVec, modelA.yVec, modelA.Zfill, x, y, 'linear', NaN);
    gx = interp2(modelA.xVec, modelA.yVec, modelA.dZdx,  x, y, 'linear', NaN);
    gy = interp2(modelA.xVec, modelA.yVec, modelA.dZdy,  x, y, 'linear', NaN);
    mv = interp2(modelA.xVec, modelA.yVec, double(modelA.mask), x, y, 'linear', 0);

    valid = isfinite(zA) & isfinite(gx) & isfinite(gy) & (mv > 0);

    N = size(PB,1);
    rPlane = zeros(N,1);
    if any(valid)
        denom = sqrt(1 + gx(valid).^2 + gy(valid).^2);
        rPlane(valid) = (z(valid) - zA(valid)) ./ denom;
    end

    mv = min(max(mv, 0), 1);
    rMask = params.lambdaMaskPenalty * (1 - mv);
    rReg = [params.lambdaRxRy * p(1); params.lambdaRxRy * p(2); params.lambdaTz * p(6)];

    r = [rPlane; rMask; rReg];
end

function stat = evaluate_pose_against_surface(PB, p, modelA, params)
    [R, t] = posevec_to_rt_internal(p);
    PA = apply_transform(PB, R, t);

    x = PA(:,1); y = PA(:,2); z = PA(:,3);

    zA = interp2(modelA.xVec, modelA.yVec, modelA.Zfill, x, y, 'linear', NaN);
    gx = interp2(modelA.xVec, modelA.yVec, modelA.dZdx,  x, y, 'linear', NaN);
    gy = interp2(modelA.xVec, modelA.yVec, modelA.dZdy,  x, y, 'linear', NaN);
    mv = interp2(modelA.xVec, modelA.yVec, double(modelA.mask), x, y, 'linear', 0);

    valid = isfinite(zA) & isfinite(gx) & isfinite(gy) & (mv >= params.maskInterpThresh);
    dz = z(valid) - zA(valid);
    denom = sqrt(1 + gx(valid).^2 + gy(valid).^2);
    rPlane = dz ./ denom;

    stat = struct();
    stat.numValid = nnz(valid);
    if isempty(dz)
        stat.rmsePlane = NaN; stat.maePlane = NaN;
        stat.rmseZ = NaN; stat.maeZ = NaN; stat.pvZ = NaN; stat.stdZ = NaN;
    else
        stat.rmsePlane = sqrt(mean(rPlane.^2));
        stat.maePlane  = mean(abs(rPlane));
        stat.rmseZ     = sqrt(mean(dz.^2));
        stat.maeZ      = mean(abs(dz));
        stat.pvZ       = max(dz) - min(dz);
        stat.stdZ      = std(dz, 0);
    end
end

function reg = gaussian_pose_to_reg(p)
    [R, t] = posevec_to_rt_internal(p);
    reg = struct();
    reg.p = [t(1), t(2), t(3), p(1), p(2), p(3)];
    reg.R = R;
    reg.score = NaN;
    reg.overlapRMSE = NaN;
    reg.overlapRatio = NaN;
    reg.overlapN = NaN;
    reg.residual = [];
    reg.xAov = [];
    reg.yAov = [];
    reg.zAref = [];
    reg.zAfromB = [];
end

function reg = attach_overlap_metrics_to_reg(reg, A, B, cfg)
    idx = B.idxEval;

    tx = reg.p(1); ty = reg.p(2); tz = reg.p(3);
    R  = reg.R;

    xB = B.xLocal(idx);
    yB = B.yLocal(idx);
    zB = B.zLocal(idx);

    PB = [xB(:).'; yB(:).'; zB(:).'];
    PA = R * PB + [tx; ty; tz];

    xAq = PA(1,:).';
    yAq = PA(2,:).';
    zAfromB = PA(3,:).';

    zAref = A.Fgrid(yAq, xAq);
    valid = isfinite(zAref) & isfinite(zAfromB);

    overlapN = nnz(valid);
    overlapBase = min(A.n, B.n);
    overlapRatio = overlapN / max(overlapBase, 1);

    if overlapN < max(cfg.search.minOverlapPts, 1) || overlapRatio < cfg.search.minOverlapFrac
        overlapRMSE = inf;
        residual = [];
        xAov = []; yAov = []; zArefv = []; zAfromBv = [];
    else
        residual = zAfromB(valid) - zAref(valid);
        overlapRMSE = safe_rmse(residual);
        xAov = xAq(valid);
        yAov = yAq(valid);
        zArefv = zAref(valid);
        zAfromBv = zAfromB(valid);
    end

    reg.overlapRMSE = overlapRMSE;
    reg.overlapRatio = overlapRatio;
    reg.overlapN = overlapN;
    reg.residual = residual;
    reg.xAov = xAov;
    reg.yAov = yAov;
    reg.zAref = zArefv;
    reg.zAfromB = zAfromBv;
end

function truthRel = true_relative_pose(SA, SB)
    RA = SA.R_w;
    RB = SB.R_w;
    TA = SA.T_w(:);
    TB = SB.T_w(:);

    R_true = RA.' * RB;
    t_true = RA.' * (TB - TA);
    [rx, ry, rz] = rotm_to_eul_zyx(R_true);

    truthRel = struct();
    truthRel.R  = R_true;
    truthRel.t  = t_true(:).';
    truthRel.rx = rx;
    truthRel.ry = ry;
    truthRel.rz = rz;
end

function poseErr = evaluate_pose_error_gaussian(reg, truthRel)
    dt = reg.p(1:3) - truthRel.t(:).';
    deul = [ ...
        wrap_to_pi_local(reg.p(4) - truthRel.rx), ...
        wrap_to_pi_local(reg.p(5) - truthRel.ry), ...
        wrap_to_pi_local(reg.p(6) - truthRel.rz)];

    poseErr = struct();
    poseErr.dt_mm    = dt(:).';
    poseErr.deul_rad = deul(:).';
    poseErr.et_mm    = norm(dt);
    poseErr.eR_deg   = rotm_geodesic_deg(reg.R, truthRel.R);
end

function deg = rotm_geodesic_deg(R1, R2)
    Rerr = R1 * R2.';
    val = (trace(Rerr) - 1) / 2;
    val = min(max(val, -1), 1);
    deg = rad2deg(acos(val));
end

function [fusedMap, errMap, unionMask, stats, ZAmap, ZBmap, overlapMaskMap, innerMask] = ...
    fuse_and_evaluate_6dof_gaussian(T, A, B, reg, cfg)

    xAw = A.xWorld;
    yAw = A.yWorld;
    zAw = A.zWorld;

    p = reg.p(:).';
    R = reg.R;

    PB = [B.xLocal(:).'; B.yLocal(:).'; B.zLocal(:).'];
    PA = R * PB + [p(1); p(2); p(3)];

    RA = A.pose.R_w;
    TA = A.pose.T_w(:);

    PW = RA * PA + TA;
    xBw = PW(1,:).';
    yBw = PW(2,:).';
    zBw = PW(3,:).';

    FAw = scatteredInterpolant(xAw, yAw, zAw, 'natural', 'none');
    FBw = scatteredInterpolant(xBw, yBw, zBw, 'natural', 'none');

    ZAmap = FAw(T.X, T.Y);
    ZBmap = FBw(T.X, T.Y);
    ZAmap(~T.mask) = NaN;
    ZBmap(~T.mask) = NaN;

    vA = isfinite(ZAmap) & T.mask;
    vB = isfinite(ZBmap) & T.mask;

    unionMask   = vA | vB;
    overlapMask = vA & vB;
    onlyA       = vA & ~vB;
    onlyB       = ~vA & vB;

    fusedMap = nan(size(T.Z));
    fusedMap(overlapMask) = 0.5 * (ZAmap(overlapMask) + ZBmap(overlapMask));
    fusedMap(onlyA)       = ZAmap(onlyA);
    fusedMap(onlyB)       = ZBmap(onlyB);

    errMap = nan(size(T.Z));
    errMap(unionMask) = fusedMap(unionMask) - T.Z(unionMask);

    ev = errMap(unionMask);
    ev = ev(isfinite(ev));

    stats = struct();
    stats.fusedRMSE = safe_rmse(ev);
    stats.fusedMAE  = safe_mae(ev);
    stats.fusedPV   = safe_pv(ev);
    stats.fusedSTD  = safe_std(ev);

    ovErr = errMap(overlapMask);
    ovErr = ovErr(isfinite(ovErr));
    stats.overlapOnlyRMSE = safe_rmse(ovErr);
    stats.overlapOnlyMAE  = safe_mae(ovErr);
    stats.overlapOnlyPV   = safe_pv(ovErr);

    innerMask = erode_mask_disk(unionMask, cfg.stats.innerErodeRadius);
    innerErr = errMap(innerMask);
    innerErr = innerErr(isfinite(innerErr));
    stats.innerRMSE = safe_rmse(innerErr);
    stats.robustPV995 = safe_robust_pv995(ev);

    overlapMaskMap = overlapMask;
end

function [R, t] = posevec_to_rt_internal(p)
    rx = p(1); ry = p(2); rz = p(3);
    R = eul_zyx_to_rotm(rx, ry, rz);
    t = p(4:6);
end

function P2 = apply_transform(P1, R, t)
    P2 = (R * P1.' + t);
    P2 = P2.';
end

function R = eul_zyx_to_rotm(rx, ry, rz)
    Rx = [1, 0, 0; 0, cos(rx), -sin(rx); 0, sin(rx), cos(rx)];
    Ry = [cos(ry), 0, sin(ry); 0, 1, 0; -sin(ry), 0, cos(ry)];
    Rz = [cos(rz), -sin(rz), 0; sin(rz), cos(rz), 0; 0, 0, 1];
    R = Rz * Ry * Rx;
end

function [rx, ry, rz] = rotm_to_eul_zyx(R)
    sy = -R(3,1);
    sy = min(max(sy, -1), 1);
    ry = asin(sy);
    cy = cos(ry);
    if abs(cy) > 1e-12
        rx = atan2(R(3,2), R(3,3));
        rz = atan2(R(2,1), R(1,1));
    else
        rx = atan2(-R(2,3), R(2,2));
        rz = 0;
    end
end

function eul_deg = rotm_to_eul_zyx_deg(R)
    [rx, ry, rz] = rotm_to_eul_zyx(R);
    eul_deg = rad2deg([rx, ry, rz]);
end

function Zs = masked_gaussian_filter(Z, mask, sigmaPix)
    if nargin < 3 || sigmaPix <= 0
        Zs = Z;
        return;
    end
    mask = logical(mask) & isfinite(Z);
    Z0 = Z;
    Z0(~mask) = 0;
    G = gaussian_kernel_2d(sigmaPix);
    num = conv2(Z0, G, 'same');
    den = conv2(double(mask), G, 'same');
    Zs = num ./ max(den, eps);
    Zs(~mask) = NaN;
end

function G = gaussian_kernel_2d(sigmaPix)
    rad = max(1, ceil(3 * sigmaPix));
    [X, Y] = meshgrid(-rad:rad, -rad:rad);
    G = exp(-(X.^2 + Y.^2) / (2 * sigmaPix^2));
    G = G / sum(G(:));
end

function Zfill = fill_invalid_by_nearest(X, Y, Z, mask)
    valid = mask & isfinite(Z);
    if ~any(valid(:))
        Zfill = zeros(size(Z));
        return;
    end
    xv = X(valid); yv = Y(valid); zv = Z(valid);
    F = scatteredInterpolant(xv(:), yv(:), zv(:), 'nearest', 'nearest');
    Zfill = F(X, Y);
end

function maskErode = erode_mask_square(mask, marginPix)
    if nargin < 2 || marginPix <= 0
        maskErode = logical(mask);
        return;
    end
    ksz = 2 * marginPix + 1;
    K = ones(ksz, ksz);
    cnt = conv2(double(mask), K, 'same');
    maskErode = (cnt == numel(K));
end

function m = erode_mask_disk(mask, radiusPix)
    mask = logical(mask);
    if nargin < 2 || radiusPix <= 0
        m = mask;
        return;
    end
    rad = max(1, round(radiusPix));
    [Xk, Yk] = meshgrid(-rad:rad, -rad:rad);
    K = double((Xk.^2 + Yk.^2) <= rad^2);
    cnt = conv2(double(mask), K, 'same');
    m = (cnt >= sum(K(:)) - 1e-12) & mask;
end

function v = safe_rmse(x)
    x = x(isfinite(x));
    if isempty(x), v = NaN; else, v = sqrt(mean(x.^2)); end
end

function v = safe_mae(x)
    x = x(isfinite(x));
    if isempty(x), v = NaN; else, v = mean(abs(x)); end
end

function v = safe_pv(x)
    x = x(isfinite(x));
    if isempty(x), v = NaN; else, v = max(x) - min(x); end
end

function v = safe_std(x)
    x = x(isfinite(x));
    if isempty(x), v = NaN; else, v = std(x, 1); end
end

function v = safe_robust_pv995(x)
    x = x(isfinite(x));
    if isempty(x)
        v = NaN;
    else
        q = prctile(x, [0.25, 99.75]);
        v = q(2) - q(1);
    end
end

function ang = wrap_to_pi_local(ang)
    ang = mod(ang + pi, 2*pi) - pi;
end

function p = project_to_box(p, lb, ub)
    p = min(max(p(:), lb(:)), ub(:));
end
