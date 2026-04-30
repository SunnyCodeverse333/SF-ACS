%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% SF-ACS: Strong-Form Alternating Cyclic System
% 1D Advection-Diffusion Eigenvalue Problem with Dirichlet BCs
% MESH-FREE PIELM (tanh activation) VERSION
%
% MULTI-START VERSION
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

clear; clc; close all;
warning("off","all");

%% -------------------- Config --------------------
base_seed = 42;
rng(base_seed);

c_adv    = 20;        % advection coefficient
Lx       = 1.0;       % domain [0,1]

N        = 1000;      % random collocation points
n        = 250;       % hidden neurons for u
m        = 250;       % hidden neurons for v

alphaBN  = 1e6;       % Picard normalization penalty
rank_tol    = 1e-12;     % rank_tol for LS solve
T        = 800;        % ACS iterations
tolLam   = 1e-10;

num_trials = 10;      % multi-start count

%% -------------------- Domain points --------------------
X  = rand(N,1);       % random points in (0,1)
XB = [0; 1];          % Dirichlet boundaries

fprintf("==== SF-ACS PIELM for Advection-Diffusion EVP (Multi-start) ====\n");
fprintf("==== Number of trials = %d ====\n", num_trials);
tic;

solve_stable = @(A,y,tol) lsqminnorm(A, y, tol);

%% ========================================================================
% Storage for trials
% ========================================================================
lam_trials      = zeros(num_trials,1);
disc_res_trials = zeros(num_trials,1);
iters_trials    = zeros(num_trials,1);

Y_trials = cell(num_trials,1);
Z_trials = cell(num_trials,1);

% <--- CHANGED: Added storage for network weights/nullspaces because they change every trial now
Wu_trials = cell(num_trials,1);
bu_trials = cell(num_trials,1);
Wv_trials = cell(num_trials,1);
bv_trials = cell(num_trials,1);
Zu_trials = cell(num_trials,1);
Zv_trials = cell(num_trials,1);

%% ========================================================================
% MULTI-START LOOP
% Use "for" first. Later you can switch this line to: parfor trial = 1:num_trials
% ========================================================================
% poolobj = gcp('nocreate');
% if ~isempty(poolobj)
%     delete(poolobj);
% end
% parpool('local', 4);

% <--- CHANGED: Explicit targeting for lambda (your original linspace concept, slightly expanded range)
% STRICT TARGETING: Sweep explicitly from 100 to 1500. No random jitter.
target_lambdas = linspace(1, 800, num_trials);
for trial = 1:num_trials

    rng(base_seed + trial);   % important for reproducibility

    % <--- CHANGED: Moved ELM Initialization INSIDE the loop and added dynamic frequency scaling
    current_freq = pi + (trial - 1) * 0.2; 
    W_u = randn(1, n) * current_freq;
    b_u = rand(1, n);
    W_v = randn(1, m) * current_freq;
    b_v = rand(1, m);

    % <--- CHANGED: Moved physical Basis & Matrices INSIDE the loop (since ELM weights change)
    [Phi_u, dTdx_u, d2Tdx2_u] = elm_tanh_basis(X, W_u, b_u);
    Au = -d2Tdx2_u + c_adv*dTdx_u;

    [Phi_v, dTdx_v, d2Tdx2_v] = elm_tanh_basis(X, W_v, b_v);
    Av = -d2Tdx2_v - c_adv*dTdx_v;

    % <--- CHANGED: Moved Dirichlet BC Nullspace INSIDE the loop
    [Tb_u, ~, ~] = elm_tanh_basis(XB, W_u, b_u);
    [Tb_v, ~, ~] = elm_tanh_basis(XB, W_v, b_v);
    Zu = null(Tb_u);
    Zv = null(Tb_v);

    ru = size(Zu,2);
    rv = size(Zv,2);

    Phi_u_red = Phi_u * Zu;
    Au_red    = Au    * Zu;
    Phi_v_red = Phi_v * Zv;
    Av_red    = Av    * Zv;

    % -------------------- Random initialization --------------------
    y1 = randn(ru,1); y2 = randn(ru,1);
    z1 = randn(rv,1); z2 = randn(rv,1);

    % 4. BLIND COMPLEX TARGETING 
    % Scaling outward, but blindly guessing both Real and Imaginary components
    target_scale = target_lambdas(trial);
    
    val = target_lambdas(trial);
    lambdaR = val;   
    lambdaI = val;

    % <--- CHANGED: Updated print statement to show the frequency scale used
    fprintf('Trial %2d | Freq Scale = %4.1f | Initial lambda = %10.2f%+10.2fi\n', ...
            trial, current_freq, lambdaR, lambdaI);
            
    best_local_ru  = inf;
    best_local_lam = lambdaR + 1i*lambdaI;
    best_local_y   = y1 + 1i*y2;
    best_local_z   = z1 + 1i*z2;

    for iter = 1:T

        lam_old = lambdaR + 1i*lambdaI;
        lamc    = lam_old;

        %% ======================================================
        % u-update
        % ======================================================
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
        % ======================================================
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
        % ======================================================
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
        % ======================================================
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
    
    % <--- CHANGED: Save ELM state for this specific trial so fine grid processing works later
    Wu_trials{trial} = W_u; bu_trials{trial} = b_u;
    Wv_trials{trial} = W_v; bv_trials{trial} = b_v;
    Zu_trials{trial} = Zu;  Zv_trials{trial} = Zv;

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

% <--- CHANGED: Extract the specific weights for the best trial to rebuild the correct basis
best_Wu = Wu_trials{best_idx}; best_bu = bu_trials{best_idx};
best_Wv = Wv_trials{best_idx}; best_bv = bv_trials{best_idx};
best_Zu = Zu_trials{best_idx}; best_Zv = Zv_trials{best_idx};

[Phiu_plot, dPhiu_plot, d2Phiu_plot] = elm_tanh_basis(xplot, best_Wu, best_bu);
[Phiv_plot, dPhiv_plot, d2Phiv_plot] = elm_tanh_basis(xplot, best_Wv, best_bv);

Au_plot = -d2Phiu_plot + c_adv*dPhiu_plot;
Av_plot = -d2Phiv_plot - c_adv*dPhiv_plot;

Phiu_plot_red = Phiu_plot * best_Zu;
Au_plot_red   = Au_plot   * best_Zu;

Phiv_plot_red = Phiv_plot * best_Zv;
Av_plot_red   = Av_plot   * best_Zv;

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

%% -------------------- Exact first eigenvalue --------------------
lambda1_exact = pi^2 + 0.25*c_adv^2;
fprintf('Exact first eigenvalue lambda_1 = %.12f\n', lambda1_exact);
fprintf('Absolute error |lambda - lambda_1| = %.3e\n', abs(lamval - lambda1_exact));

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

    % <--- CHANGED: Must reconstruct the specific basis for each trial to calculate its continuous residual!
    trial_Wu = Wu_trials{trial}; trial_bu = bu_trials{trial};
    trial_Wv = Wv_trials{trial}; trial_bv = bv_trials{trial};
    trial_Zu = Zu_trials{trial}; trial_Zv = Zv_trials{trial};

    [Phiu_plot_t, dPhiu_plot_t, d2Phiu_plot_t] = elm_tanh_basis(xplot, trial_Wu, trial_bu);
    [Phiv_plot_t, dPhiv_plot_t, d2Phiv_plot_t] = elm_tanh_basis(xplot, trial_Wv, trial_bv);

    Au_plot_t = -d2Phiu_plot_t + c_adv*dPhiu_plot_t;
    Av_plot_t = -d2Phiv_plot_t - c_adv*dPhiv_plot_t;

    Phiu_plot_red_t = Phiu_plot_t * trial_Zu;
    Au_plot_red_t   = Au_plot_t   * trial_Zu;
    Phiv_plot_red_t = Phiv_plot_t * trial_Zv;
    Av_plot_red_t   = Av_plot_t   * trial_Zv;

    % right mode on fine grid
    u_trial  = Phiu_plot_red_t * y_trial;
    Au_trial = Au_plot_red_t   * y_trial;

    % left mode on fine grid
    v_trial  = Phiv_plot_red_t * z_trial;
    Av_trial = Av_plot_red_t   * z_trial;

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
figure('Color','w','Name','SF-ACS Advection-Diffusion Right Mode');
plot(xplot, real(u_raw), 'b', 'LineWidth', 1.5); hold on
plot(xplot, imag(u_raw), 'r--', 'LineWidth', 1.5);
xlabel('x'); ylabel('u(x)');
legend('Re(u)','Im(u)','Location','Best');
title(sprintf('Right eigenfunction | \\lambda = %.6f %+ .6fi', real(lamval), imag(lamval)));
grid on

figure('Color','w','Name','SF-ACS Advection-Diffusion Left Mode');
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