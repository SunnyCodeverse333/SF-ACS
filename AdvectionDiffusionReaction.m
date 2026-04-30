%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% SF-ACS: Strong-Form Alternating Cyclic System
% 1D Advection-Diffusion-Reaction Eigenvalue Problem with Periodic BCs
% MESH-FREE PIELM (tanh activation) VERSION
%
% MULTI-START VERSION
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

clear; clc; close all;
warning("off","all");

%% -------------------- Config --------------------
base_seed = 42;
rng(base_seed);

nu_diff  = 1.0;       % diffusion coefficient (\nu)
c_adv    = 20;        % advection coefficient (c)
a_reac   = 5.0;       % reaction coefficient (a)
Lx       = 1.0;       % domain [0,1]

N        = 1000;      % random collocation points
n        = 250;       % hidden neurons for u
m        = 250;       % hidden neurons for v

alphaBN  = 1e6;       % Picard normalization penalty
rank_tol = 1e-12;     % rank_tol for LS solve
T        = 600;      % ACS iterations
tolLam   = 1e-10;

num_trials = 25;      % multi-start count

%% -------------------- ELM Weight Initialization --------------------
freq_scale = pi;
W_u = (2*rand(1, n)-1) * freq_scale;
b_u = rand(1, n);

W_v = (2*rand(1, m)-1) * freq_scale;
b_v = rand(1, m);

%% -------------------- Domain points --------------------
X  = rand(N,1);       % random points in (0,1)

fprintf("==== SF-ACS PIELM for Advection-Diff-Reac EVP (Multi-start) ====\n");
fprintf("==== Number of trials = %d ====\n", num_trials);
tic;

%% ========================================================================
% Basis on physical x-domain
% ========================================================================
[Phi_u, dTdx_u, d2Tdx2_u] = elm_tanh_basis(X, W_u, b_u);
% Eq 4.4: -\nu u'' + c u' + a u
Au = -nu_diff*d2Tdx2_u + c_adv*dTdx_u + a_reac*Phi_u;

[Phi_v, dTdx_v, d2Tdx2_v] = elm_tanh_basis(X, W_v, b_v);
% Eq 4.6 (Adjoint): -\nu v'' - c v' + a v
Av = -nu_diff*d2Tdx2_v - c_adv*dTdx_v + a_reac*Phi_v;

%% -------------------- Periodic BCs enforced EXACTLY by nullspace --------------------
% Periodic conditions: u(0) = u(1) and u'(0) = u'(1) -> u(0)-u(1)=0, u'(0)-u'(1)=0
[Phi0_u, dPhi0_u, ~] = elm_tanh_basis(0, W_u, b_u);
[Phi1_u, dPhi1_u, ~] = elm_tanh_basis(1, W_u, b_u);
Tb_u = [Phi0_u - Phi1_u; 
        dPhi0_u - dPhi1_u];

[Phi0_v, dPhi0_v, ~] = elm_tanh_basis(0, W_v, b_v);
[Phi1_v, dPhi1_v, ~] = elm_tanh_basis(1, W_v, b_v);
Tb_v = [Phi0_v - Phi1_v; 
        dPhi0_v - dPhi1_v];

Zu = null(Tb_u);
Zv = null(Tb_v);

ru = size(Zu,2);
rv = size(Zv,2);

Phi_u_red = Phi_u * Zu;
Au_red    = Au    * Zu;

Phi_v_red = Phi_v * Zv;
Av_red    = Av    * Zv;

solve_stable = @(A,y,tol) lsqminnorm(A, y, tol);


%% ========================================================================
% Storage for trials
% ========================================================================
lam_trials      = zeros(num_trials,1);
disc_res_trials = zeros(num_trials,1);
iters_trials    = zeros(num_trials,1);

Y_trials = cell(num_trials,1);
Z_trials = cell(num_trials,1);

%% ========================================================================
% MULTI-START LOOP
% ========================================================================
target_lambdas = linspace(100, 2000, num_trials); 
for trial = 1:num_trials

    rng(base_seed + trial);

    % -------------------- Random initialization --------------------
    y1 = randn(ru,1); y2 = randn(ru,1);
    z1 = randn(rv,1); z2 = randn(rv,1);

    lambdaR = target_lambdas(trial);
    lambdaI = target_lambdas(trial);
    fprintf('Trial %d | Initial lambda = %.10f%+.10fi\n', trial, lambdaR, lambdaI);
    
    best_local_ru  = inf;
    best_local_lam = lambdaR + 1i*lambdaI;
    best_local_y   = y1 + 1i*y2;
    best_local_z   = z1 + 1i*z2;

    for iter = 1:T
        lam_old = lambdaR + 1i*lambdaI;
        lamc    = lam_old;

        %% ======================================================
        % u-update
        %% ======================================================
        M = Au_red - lamc * Phi_u_red;
        MuMat = real(M);
        NuMat = imag(M);

        yc_old = y1 + 1i*y2;
        u_old  = Phi_u_red * yc_old;
        u_old  = u_old / (norm(u_old) + 1e-14);

        q  = (u_old') * Phi_u_red;
        qR = real(q);
        qI = imag(q);

        Da = [ MuMat, -NuMat;
               NuMat,  MuMat;
               sqrt(alphaBN)*qR, -sqrt(alphaBN)*qI;
               sqrt(alphaBN)*qI,  sqrt(alphaBN)*qR ];

        rhsa = [ zeros(2*N,1);
                 sqrt(alphaBN);
                 0 ];

        yy = solve_stable(Da, rhsa, rank_tol);
        y1 = yy(1:ru);
        y2 = yy(ru+1:end);

        %% ======================================================
        % v-update
        %% ======================================================
        Mv = Av_red - conj(lamc) * Phi_v_red;
        MvMat = real(Mv);
        NvMat = imag(Mv);

        zc_old = z1 + 1i*z2;
        v_old  = Phi_v_red * zc_old;
        v_old  = v_old / (norm(v_old) + 1e-14);

        p  = (v_old') * Phi_v_red;
        pR = real(p);
        pI = imag(p);

        Db = [ MvMat, -NvMat;
               NvMat,  MvMat;
               sqrt(alphaBN)*pR, -sqrt(alphaBN)*pI;
               sqrt(alphaBN)*pI,  sqrt(alphaBN)*pR ];

        rhsb = [ zeros(2*N,1);
                 sqrt(alphaBN);
                 0 ];

        zz = solve_stable(Db, rhsb, rank_tol);
        z1 = zz(1:rv);
        z2 = zz(rv+1:end);

        %% ======================================================
        % lambda-update
        %% ======================================================
        yc = y1 + 1i*y2;
        zc = z1 + 1i*z2;

        vec_Au = Au_red    * yc;
        vec_u  = Phi_u_red * yc;
        vec_v  = Phi_v_red * zc;

        num = (vec_v') * vec_Au;
        den = (vec_v') * vec_u;
        lam = num / (den + 1e-14);

        lambdaR = real(lam);
        lambdaI = imag(lam);

        %% ======================================================
        % Diagnostics
        %% ======================================================
        r_u    = vec_Au - lam*vec_u;
        ru_rel = norm(r_u) / (norm(vec_u) + 1e-14);
        dc     = abs(lam - lam_old);

        if ru_rel < best_local_ru
            best_local_ru  = ru_rel;
            best_local_lam = lam;
            best_local_y   = yc;
            best_local_z   = zc;
        end

        if iter == 1 || mod(iter,100) == 0 || iter == T
            fprintf('trial=%d | it=%3d | lambda = %.10f%+.10fi | dc=%.2e | discrete_ru=%.2e\n', ...
                trial, iter, lambdaR, lambdaI, dc, ru_rel);
        end

        if abs(lam - lam_old) < tolLam && ru_rel < 1e-6
            break
        end
    end

    lam_trials(trial)      = best_local_lam;
    disc_res_trials(trial) = best_local_ru;
    iters_trials(trial)    = iter;
    Y_trials{trial}        = best_local_y;
    Z_trials{trial}        = best_local_z;
    
    fprintf('-------------------------------------------------------------\n');
    fprintf('Final trial %d | lambda = %.12f%+.12fi | best discrete_ru = %.3e\n', ...
        trial, real(best_local_lam), imag(best_local_lam), best_local_ru);
end

fprintf("\ntime elapsed ----- %.4f\n\n", toc);

%% ========================================================================
% Pick best trial
% ========================================================================
[best_res, best_idx] = min(disc_res_trials);

lamval  = lam_trials(best_idx);
y_final = Y_trials{best_idx};
z_final = Z_trials{best_idx};

fprintf('=============================================================\n');
fprintf('Best trial = %d\n', best_idx);
fprintf('Best lambda = %.12f%+.12fi\n', real(lamval), imag(lamval));
fprintf('Best discrete residual = %.3e\n', best_res);
fprintf('=============================================================\n');

%% ========================================================================
% Post-processing on fine grid
% ========================================================================
Nx = 3001;
xplot = linspace(0,1,Nx).';
dx = xplot(2) - xplot(1);

wtrap = ones(Nx,1);
wtrap([1 end]) = 0.5;
inner_cont = @(f,g) sum(wtrap .* (conj(f).*g)) * dx;

[Phiu_plot, dPhiu_plot, d2Phiu_plot] = elm_tanh_basis(xplot, W_u, b_u);
[Phiv_plot, dPhiv_plot, d2Phiv_plot] = elm_tanh_basis(xplot, W_v, b_v);

% Update operators for plotting
Au_plot = -nu_diff*d2Phiu_plot + c_adv*dPhiu_plot + a_reac*Phiu_plot;
Av_plot = -nu_diff*d2Phiv_plot - c_adv*dPhiv_plot + a_reac*Phiv_plot;

Phiu_plot_red = Phiu_plot * Zu;
Au_plot_red   = Au_plot   * Zu;

Phiv_plot_red = Phiv_plot * Zv;
Av_plot_red   = Av_plot   * Zv;

u0  = Phiu_plot_red * y_final;
Au0 = Au_plot_red   * y_final;

v0  = Phiv_plot_red * z_final;
Av0 = Av_plot_red   * z_final;

% ---- peak normalization for plotting ----
[~,imax_plot] = max(abs(u0));
u_raw = u0 / (u0(imax_plot) + 1e-14);

[~,jmax_plot] = max(abs(v0));
v_raw = v0 / (v0(jmax_plot) + 1e-14);

% ---- continuous right residual ----
ru_cont = Au0 - lamval*u0;
resR_cont = sqrt(real(inner_cont(ru_cont,ru_cont))) / ...
            (sqrt(real(inner_cont(u0,u0))) + 1e-14);

% ---- continuous left residual ----
rv_cont = Av0 - conj(lamval)*v0;
resL_cont = sqrt(real(inner_cont(rv_cont,rv_cont))) / ...
            (sqrt(real(inner_cont(v0,v0))) + 1e-14);

disp('Continuous right residual on fine grid:')
disp(resR_cont)

disp('Continuous left residual on fine grid:')
disp(resL_cont)

%% -------------------- Exact eigenvalues (Periodic BCs) --------------------
% For periodic conditions on [0,1], the modes are exp(i*2*pi*k*x).
% Subbing into -\nu u'' + c u' + a u = \lambda u:
% lambda_k = a + 4*pi^2*\nu*k^2 + i*2*pi*c*k

lambda0_exact = a_reac;                                        % k = 0
lambda1_exact = a_reac + 4*pi^2*nu_diff + 1i*2*pi*c_adv;       % k = 1

fprintf('\nExact fundamental eigenvalue (k=0) lambda_0 = %.12f\n', lambda0_exact);
fprintf('Exact 1st harmonic eigenvalue (k=1) lambda_1 = %.12f%+.12fi\n', real(lambda1_exact), imag(lambda1_exact));
fprintf('Absolute error to closest known mode = %.3e\n', min(abs(lamval - lambda0_exact), abs(lamval - lambda1_exact)));

%% -------------------- Trial summary --------------------
fprintf('\nTrial summary:\n');
for trial = 1:num_trials
    fprintf('trial=%2d | lambda = %.10f%+.10fi | discrete_ru = %.3e | iters=%d\n', ...
        trial, real(lam_trials(trial)), imag(lam_trials(trial)), ...
        disc_res_trials(trial), iters_trials(trial));
end
fprintf('\nContinuous residual summary for all trials:\n');

for trial = 1:num_trials

    lamval_trial = lam_trials(trial);
    y_trial = Y_trials{trial};
    z_trial = Z_trials{trial};

    % right mode on fine grid
    u_trial  = Phiu_plot_red * y_trial;
    Au_trial = Au_plot_red   * y_trial;

    % left mode on fine grid
    v_trial  = Phiv_plot_red * z_trial;
    Av_trial = Av_plot_red   * z_trial;

    % continuous right residual
    ru_cont_trial = Au_trial - lamval_trial*u_trial;
    resR_trial = sqrt(real(inner_cont(ru_cont_trial,ru_cont_trial))) / ...
                 (sqrt(real(inner_cont(u_trial,u_trial))) + 1e-14);

    % continuous left residual
    rv_cont_trial = Av_trial - conj(lamval_trial)*v_trial;
    resL_trial = sqrt(real(inner_cont(rv_cont_trial,rv_cont_trial))) / ...
                 (sqrt(real(inner_cont(v_trial,v_trial))) + 1e-14);

    fprintf(['trial=%2d | lambda = %.10f%+.10fi | discrete_ru = %.3e | ' ...
             'cont_ru = %.3e | cont_rv = %.3e\n'], ...
             trial, real(lamval_trial), imag(lamval_trial), ...
             disc_res_trials(trial), resR_trial, resL_trial);
end
%% -------------------- Plots --------------------
figure('Color','w','Name','SF-ACS Right Mode');
plot(xplot, real(u_raw), 'b', 'LineWidth', 1.5); hold on
plot(xplot, imag(u_raw), 'r--', 'LineWidth', 1.5);
xlabel('x'); ylabel('u(x)');
legend('Re(u)','Im(u)','Location','Best');
title(sprintf('Right eigenfunction | \\lambda = %.6f %+ .6fi', real(lamval), imag(lamval)));
grid on

figure('Color','w','Name','SF-ACS Left Mode');
plot(xplot, real(v_raw), 'b', 'LineWidth', 1.5); hold on
plot(xplot, imag(v_raw), 'r--', 'LineWidth', 1.5);
xlabel('x'); ylabel('v(x)');
legend('Re(v)','Im(v)','Location','Best');
title(sprintf('Left eigenfunction | \\lambda = %.6f %+ .6fi', real(lamval), imag(lamval)));
grid on

%% ========================================================================
% Helper: ELM tanh basis and derivatives
% ========================================================================
function [Phi, dPhidx, d2Phidx2] = elm_tanh_basis(x, W, b)
    arg = x * W + b;

    Phi = tanh(arg);

    W_mat = repmat(W, size(x,1), 1);

    dPhidx   = W_mat .* (1 - Phi.^2);
    d2Phidx2 = -2 .* (W_mat.^2) .* Phi .* (1 - Phi.^2);
end