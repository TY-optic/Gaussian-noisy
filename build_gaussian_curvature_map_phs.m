function [K, maskK, Zfit, aux, model] = build_gaussian_curvature_map_phs(sub, fitOpts, curvOpts)
%BUILD_GAUSSIAN_CURVATURE_MAP_PHS
% 基于 Poly + PHS 连续拟合构造高斯曲率图，可直接替换原高斯曲率配准中的
% build_gaussian_curvature_map(...)。
%
% 用法：
%   [K, maskK, Zfit, aux, model] = build_gaussian_curvature_map_phs(sub, fitOpts, curvOpts)
%
% 输入：
%   sub.X, sub.Y, sub.Z, sub.mask
%   fitOpts.polyDegree      : 多项式阶数，建议 2 或 3，默认 2
%   fitOpts.kernel          : 'r4logr' 或 'r6logr'，默认 'r4logr'
%   fitOpts.lambda          : Tikhonov 正则，默认 1e-8
%   fitOpts.maxCenters      : PHS 中心点上限，默认 1200
%   fitOpts.useMedianCenter : 是否用中位数中心化，默认 true
%   fitOpts.useAxisScale    : 是否对 x/y 分别缩放，默认 true
%
%   curvOpts.curvMarginPix  : 曲率有效区内缩像素，默认 3
%   curvOpts.clipSigma      : robust clip 倍数，默认 6
%   curvOpts.minValidPts    : 最小有效点数，默认 80
%   curvOpts.returnZScoreK  : 是否输出标准化曲率图，默认 false
%
% 输出：
%   K      : 高斯曲率图（与 sub.X 同尺寸）
%   maskK  : 曲率有效掩膜（已内缩）
%   Zfit   : PHS 拟合后的连续面在规则网格上的取值
%   aux    : 附加导数/裁剪信息
%   model  : PHS 连续面模型，可供后续复用
%
% 说明：
%   1) 该函数先用 Poly+PHS 对含噪离散面型进行连续拟合；
%   2) 再在拟合模型上解析求一、二阶导数，构造高斯曲率；
%   3) 最终输出可直接送入二维高斯曲率粗配准。

    narginchk(1, 3);
    if nargin < 2 || isempty(fitOpts)
        fitOpts = struct();
    end
    if nargin < 3 || isempty(curvOpts)
        curvOpts = struct();
    end

    fitOpts  = apply_fit_defaults(fitOpts);
    curvOpts = apply_curv_defaults(curvOpts);

    validate_sub_struct(sub);

    X = sub.X;
    Y = sub.Y;
    Z = sub.Z;
    M = logical(sub.mask) & isfinite(X) & isfinite(Y) & isfinite(Z);

    if nnz(M) < curvOpts.minValidPts
        error('build_gaussian_curvature_map_phs:TooFewPoints', ...
            '有效点数不足：%d < %d', nnz(M), curvOpts.minValidPts);
    end

    x = X(M);
    y = Y(M);
    z = Z(M);

    model = fit_poly_plus_phs_surface(x, y, z, fitOpts);
    [Zfit, Zx, Zy, Zxx, Zxy, Zyy] = eval_poly_plus_phs_with_derivatives(model, X, Y);

    denom = (1 + Zx.^2 + Zy.^2).^2;
    K = (Zxx .* Zyy - Zxy.^2) ./ denom;

    maskInner = erode_mask_binary(M, curvOpts.curvMarginPix);
    maskK = maskInner & isfinite(K) & isfinite(Zfit);
    K(~maskK) = NaN;
    Zfit(~M)  = NaN;

    clipInfo = struct('used', false, 'center', NaN, 'sigma', NaN, 'lo', NaN, 'hi', NaN);
    if nnz(maskK) >= max(20, curvOpts.minValidPts)
        kv = K(maskK);
        medK = median(kv, 'omitnan');
        madK = median(abs(kv - medK), 'omitnan');
        sigK = 1.4826 * madK;
        if ~(isfinite(sigK) && sigK > 0)
            sigK = std(kv, 0, 'omitnan');
        end
        if isfinite(sigK) && sigK > 0 && isfinite(curvOpts.clipSigma) && curvOpts.clipSigma > 0
            lo = medK - curvOpts.clipSigma * sigK;
            hi = medK + curvOpts.clipSigma * sigK;
            K(maskK) = min(max(K(maskK), lo), hi);
            clipInfo.used = true;
            clipInfo.center = medK;
            clipInfo.sigma  = sigK;
            clipInfo.lo = lo;
            clipInfo.hi = hi;
        end
    end

    if curvOpts.returnZScoreK
        kv = K(maskK);
        mu = mean(kv, 'omitnan');
        sd = std(kv, 0, 'omitnan');
        if isfinite(sd) && sd > 0
            K(maskK) = (K(maskK) - mu) ./ sd;
        end
    end

    aux = struct();
    aux.Zx = Zx;
    aux.Zy = Zy;
    aux.Zxx = Zxx;
    aux.Zxy = Zxy;
    aux.Zyy = Zyy;
    aux.maskInput = M;
    aux.maskInner = maskInner;
    aux.clipInfo = clipInfo;
    aux.fitResidual = compute_fit_residual_stats(model, x, y, z);
end

function fitOpts = apply_fit_defaults(fitOpts)
    if ~isfield(fitOpts, 'polyDegree') || isempty(fitOpts.polyDegree)
        fitOpts.polyDegree = 2;
    end
    if ~isfield(fitOpts, 'kernel') || isempty(fitOpts.kernel)
        fitOpts.kernel = 'r4logr';
    end
    if ~isfield(fitOpts, 'lambda') || isempty(fitOpts.lambda)
        fitOpts.lambda = 1e-8;
    end
    if ~isfield(fitOpts, 'maxCenters') || isempty(fitOpts.maxCenters)
        fitOpts.maxCenters = 1200;
    end
    if ~isfield(fitOpts, 'useMedianCenter') || isempty(fitOpts.useMedianCenter)
        fitOpts.useMedianCenter = true;
    end
    if ~isfield(fitOpts, 'useAxisScale') || isempty(fitOpts.useAxisScale)
        fitOpts.useAxisScale = true;
    end
end

function curvOpts = apply_curv_defaults(curvOpts)
    if ~isfield(curvOpts, 'curvMarginPix') || isempty(curvOpts.curvMarginPix)
        curvOpts.curvMarginPix = 3;
    end
    if ~isfield(curvOpts, 'clipSigma') || isempty(curvOpts.clipSigma)
        curvOpts.clipSigma = 6;
    end
    if ~isfield(curvOpts, 'minValidPts') || isempty(curvOpts.minValidPts)
        curvOpts.minValidPts = 80;
    end
    if ~isfield(curvOpts, 'returnZScoreK') || isempty(curvOpts.returnZScoreK)
        curvOpts.returnZScoreK = false;
    end
end

function validate_sub_struct(sub)
    req = {'X','Y','Z','mask'};
    for i = 1:numel(req)
        if ~isfield(sub, req{i})
            error('build_gaussian_curvature_map_phs:MissingField', ...
                '输入 sub 缺少字段 %s', req{i});
        end
    end
    if ~isequal(size(sub.X), size(sub.Y), size(sub.Z), size(sub.mask))
        error('build_gaussian_curvature_map_phs:SizeMismatch', ...
            'sub.X / sub.Y / sub.Z / sub.mask 尺寸不一致');
    end
end

function model = fit_poly_plus_phs_surface(x, y, z, fitOpts)
    x = x(:);
    y = y(:);
    z = z(:);

    if fitOpts.useMedianCenter
        x0 = median(x);
        y0 = median(y);
    else
        x0 = mean(x);
        y0 = mean(y);
    end

    if fitOpts.useAxisScale
        sx = max(abs(x - x0));
        sy = max(abs(y - y0));
    else
        s = max([max(abs(x - x0)), max(abs(y - y0))]);
        sx = s;
        sy = s;
    end
    if ~(isfinite(sx) && sx > 0), sx = 1; end
    if ~(isfinite(sy) && sy > 0), sy = 1; end

    xn = (x - x0) ./ sx;
    yn = (y - y0) ./ sy;

    idxCenter = choose_centers(xn, yn, fitOpts.maxCenters);
    xc = xn(idxCenter);
    yc = yn(idxCenter);

    Phi = phs_kernel_matrix(xn, yn, xc, yc, fitOpts.kernel);
    P   = poly_design_matrix(xn, yn, fitOpts.polyDegree);

    A = [Phi, P];
    nCenter = size(Phi, 2);
    nPoly   = size(P, 2);

    reg = fitOpts.lambda * speye(nCenter + nPoly);
    reg(nCenter+1:end, nCenter+1:end) = 0;

    coef = (A' * A + reg) \ (A' * z);

    model = struct();
    model.kernel = fitOpts.kernel;
    model.polyDegree = fitOpts.polyDegree;
    model.lambda = fitOpts.lambda;
    model.x0 = x0;
    model.y0 = y0;
    model.sx = sx;
    model.sy = sy;
    model.xc = xc;
    model.yc = yc;
    model.w  = coef(1:nCenter);
    model.a  = coef(nCenter+1:end);
    model.centerIndex = idxCenter;
    model.fitOpts = fitOpts;
end

function idx = choose_centers(x, y, maxCenters)
    n = numel(x);
    if n <= maxCenters
        idx = (1:n).';
        return;
    end

    nx = max(2, round(sqrt(maxCenters)));
    ny = max(2, ceil(maxCenters / nx));

    xedge = linspace(min(x), max(x), nx + 1);
    yedge = linspace(min(y), max(y), ny + 1);

    idxList = zeros(nx * ny, 1);
    cnt = 0;
    for ix = 1:nx
        for iy = 1:ny
            in = x >= xedge(ix) & x <= xedge(ix+1) & ...
                 y >= yedge(iy) & y <= yedge(iy+1);
            ids = find(in);
            if isempty(ids)
                continue;
            end
            xc = 0.5 * (xedge(ix) + xedge(ix+1));
            yc = 0.5 * (yedge(iy) + yedge(iy+1));
            [~, kmin] = min((x(ids)-xc).^2 + (y(ids)-yc).^2);
            cnt = cnt + 1;
            idxList(cnt) = ids(kmin);
        end
    end

    idx = unique(idxList(1:cnt));
    if numel(idx) > maxCenters
        idx = idx(1:maxCenters);
    end

    if numel(idx) < min(maxCenters, n)
        remain = setdiff((1:n).', idx, 'stable');
        nNeed = min(maxCenters - numel(idx), numel(remain));
        if nNeed > 0
            stepSel = unique(round(linspace(1, numel(remain), nNeed)));
            idx = [idx; remain(stepSel)]; 
        end
    end

    idx = unique(idx, 'stable');
end

function [Z, Zx, Zy, Zxx, Zxy, Zyy] = eval_poly_plus_phs_with_derivatives(model, X, Y)
    x = X(:);
    y = Y(:);
    xn = (x - model.x0) ./ model.sx;
    yn = (y - model.y0) ./ model.sy;

    [Phi, dPhidx, dPhidy, d2Phidx2, d2Phidxdy, d2Phidy2] = ...
        phs_kernel_matrix_with_derivatives(xn, yn, model.xc, model.yc, model.kernel);

    [P, Px, Py, Pxx, Pxy, Pyy] = poly_design_with_derivatives(xn, yn, model.polyDegree);

    Zn   = Phi       * model.w + P   * model.a;
    Zxn  = dPhidx    * model.w + Px  * model.a;
    Zyn  = dPhidy    * model.w + Py  * model.a;
    Zxxn = d2Phidx2  * model.w + Pxx * model.a;
    Zxyn = d2Phidxdy * model.w + Pxy * model.a;
    Zyyn = d2Phidy2  * model.w + Pyy * model.a;

    Z   = reshape(Zn, size(X));
    Zx  = reshape(Zxn ./ model.sx, size(X));
    Zy  = reshape(Zyn ./ model.sy, size(X));
    Zxx = reshape(Zxxn ./ (model.sx.^2), size(X));
    Zxy = reshape(Zxyn ./ (model.sx .* model.sy), size(X));
    Zyy = reshape(Zyyn ./ (model.sy.^2), size(X));
end

function Phi = phs_kernel_matrix(x, y, xc, yc, kernelName)
    dx = x - xc.';
    dy = y - yc.';
    rho = dx.^2 + dy.^2;
    Phi = phs_psi_rho(rho, kernelName);
end

function [Phi, dPhidx, dPhidy, d2Phidx2, d2Phidxdy, d2Phidy2] = ...
    phs_kernel_matrix_with_derivatives(x, y, xc, yc, kernelName)

    dx = x - xc.';
    dy = y - yc.';
    rho = dx.^2 + dy.^2;

    [psi, psi1, psi2] = phs_psi_rho_with_derivatives(rho, kernelName);

    Phi = psi;
    dPhidx = 2 .* dx .* psi1;
    dPhidy = 2 .* dy .* psi1;
    d2Phidx2 = 2 .* psi1 + 4 .* (dx.^2) .* psi2;
    d2Phidy2 = 2 .* psi1 + 4 .* (dy.^2) .* psi2;
    d2Phidxdy = 4 .* dx .* dy .* psi2;

    zmask = (rho == 0);
    dPhidx(zmask) = 0;
    dPhidy(zmask) = 0;
    d2Phidx2(zmask) = 0;
    d2Phidy2(zmask) = 0;
    d2Phidxdy(zmask) = 0;
end

function psi = phs_psi_rho(rho, kernelName)
    [psi, ~, ~] = phs_psi_rho_with_derivatives(rho, kernelName);
end

function [psi, psi1, psi2] = phs_psi_rho_with_derivatives(rho, kernelName)
    psi  = zeros(size(rho));
    psi1 = zeros(size(rho));
    psi2 = zeros(size(rho));

    pos = rho > 0;
    rp = rho(pos);

    switch lower(kernelName)
        case 'r4logr'
            lr = log(rp);
            psi(pos)  = 0.5 .* rp.^2 .* lr;
            psi1(pos) = rp .* lr + 0.5 .* rp;
            psi2(pos) = lr + 1.5;
        case 'r6logr'
            lr = log(rp);
            psi(pos)  = 0.5 .* rp.^3 .* lr;
            psi1(pos) = 1.5 .* rp.^2 .* lr + 0.5 .* rp.^2;
            psi2(pos) = 3.0 .* rp .* lr + 2.5 .* rp;
        otherwise
            error('不支持的 PHS kernel: %s', kernelName);
    end
end

function P = poly_design_matrix(x, y, deg)
    switch deg
        case 0
            P = ones(size(x));
        case 1
            P = [ones(size(x)), x, y];
        case 2
            P = [ones(size(x)), x, y, x.^2, x.*y, y.^2];
        case 3
            P = [ones(size(x)), x, y, x.^2, x.*y, y.^2, ...
                 x.^3, x.^2.*y, x.*y.^2, y.^3];
        otherwise
            error('当前仅支持 polyDegree = 0, 1, 2, 3');
    end
end

function [P, Px, Py, Pxx, Pxy, Pyy] = poly_design_with_derivatives(x, y, deg)
    switch deg
        case 0
            P   = ones(size(x));
            Px  = zeros(size(x));
            Py  = zeros(size(x));
            Pxx = zeros(size(x));
            Pxy = zeros(size(x));
            Pyy = zeros(size(x));
        case 1
            P   = [ones(size(x)), x, y];
            Px  = [zeros(size(x)), ones(size(x)), zeros(size(x))];
            Py  = [zeros(size(x)), zeros(size(x)), ones(size(x))];
            Pxx = zeros(numel(x), 3);
            Pxy = zeros(numel(x), 3);
            Pyy = zeros(numel(x), 3);
        case 2
            P   = [ones(size(x)), x, y, x.^2, x.*y, y.^2];
            Px  = [zeros(size(x)), ones(size(x)), zeros(size(x)), 2*x, y, zeros(size(x))];
            Py  = [zeros(size(x)), zeros(size(x)), ones(size(x)), zeros(size(x)), x, 2*y];
            Pxx = [zeros(size(x)), zeros(size(x)), zeros(size(x)), 2*ones(size(x)), zeros(size(x)), zeros(size(x))];
            Pxy = [zeros(size(x)), zeros(size(x)), zeros(size(x)), zeros(size(x)), ones(size(x)), zeros(size(x))];
            Pyy = [zeros(size(x)), zeros(size(x)), zeros(size(x)), zeros(size(x)), zeros(size(x)), 2*ones(size(x))];
        case 3
            P   = [ones(size(x)), x, y, x.^2, x.*y, y.^2, ...
                   x.^3, x.^2.*y, x.*y.^2, y.^3];
            Px  = [zeros(size(x)), ones(size(x)), zeros(size(x)), 2*x, y, zeros(size(x)), ...
                   3*x.^2, 2*x.*y, y.^2, zeros(size(x))];
            Py  = [zeros(size(x)), zeros(size(x)), ones(size(x)), zeros(size(x)), x, 2*y, ...
                   zeros(size(x)), x.^2, 2*x.*y, 3*y.^2];
            Pxx = [zeros(size(x)), zeros(size(x)), zeros(size(x)), 2*ones(size(x)), zeros(size(x)), zeros(size(x)), ...
                   6*x, 2*y, zeros(size(x)), zeros(size(x))];
            Pxy = [zeros(size(x)), zeros(size(x)), zeros(size(x)), zeros(size(x)), ones(size(x)), zeros(size(x)), ...
                   zeros(size(x)), 2*x, 2*y, zeros(size(x))];
            Pyy = [zeros(size(x)), zeros(size(x)), zeros(size(x)), zeros(size(x)), zeros(size(x)), 2*ones(size(x)), ...
                   zeros(size(x)), zeros(size(x)), 2*x, 6*y];
        otherwise
            error('当前仅支持 polyDegree = 0, 1, 2, 3');
    end
end

function maskE = erode_mask_binary(mask, nPix)
    maskE = logical(mask);
    nPix = max(0, round(nPix));
    if nPix == 0
        return;
    end
    ker = ones(3,3);
    for k = 1:nPix
        maskE = conv2(double(maskE), ker, 'same') == 9;
    end
end

function stat = compute_fit_residual_stats(model, x, y, z)
    Zhat = eval_poly_plus_phs_only(model, x, y);
    r = Zhat - z;
    stat = struct();
    stat.rmse = sqrt(mean(r.^2, 'omitnan'));
    stat.mae  = mean(abs(r), 'omitnan');
    stat.maxAbs = max(abs(r), [], 'omitnan');
end

function zhat = eval_poly_plus_phs_only(model, x, y)
    x = x(:);
    y = y(:);
    xn = (x - model.x0) ./ model.sx;
    yn = (y - model.y0) ./ model.sy;
    Phi = phs_kernel_matrix(xn, yn, model.xc, model.yc, model.kernel);
    P   = poly_design_matrix(xn, yn, model.polyDegree);
    zhat = Phi * model.w + P * model.a;
end
