%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% SF-ACS: Strong-Form Alternating Cyclic System
% Rayleigh Mixing Layer Instability - K-SWEEP BENCHMARK
% MESH-FREE PIELM (tanh activation) VERSION
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

clear; clc; close all;
warning("off","all");

%% -------------------- Config --------------------
base_seed = 39;
rng(base_seed);

% Define the sweep range for wavenumber k
k_vec = linspace(0.1, 1.2, 12); 
num_k = length(k_vec);

Ymax     = 15;
N        = 1000;
n        = 250;
m        = 250;

alphaBN  = 1e6;
ridge    = 1e-12;
T        = 100;
tolLam   = 1e-10;

num_trials = 8; % Number of random initializations per k to find the dominant mode

%% -------------------- Storage for K-Sweep --------------------
c_r_results      = zeros(num_k, 1);
c_i_results      = zeros(num_k, 1);
res_disc_results = zeros(num_k, 1);
res_cont_results = zeros(num_k, 1);

%% -------------------- ELM Weight Initialization --------------------
freq_scale = 1.0;
W_u = randn(1, n) * freq_scale; b_u = randn(1, n);
W_v = randn(1, m) * freq_scale; b_v = randn(1, m);

%% -------------------- Domain points & Base flow --------------------
X  = -Ymax + 2*Ymax*rand(N,1);
XB = [-Ymax; Ymax];

U   = tanh(X);
Up  = sech(X).^2;
Upp = -2*tanh(X).*sech(X).^2;

% Basis matrices that DO NOT depend on k
[Phi_u, dTdy_u, d2Tdy2_u] = elm_tanh_basis(X, W_u, b_u);
[Phi_v, dTdy_v, d2Tdy2_v] = elm_tanh_basis(X, W_v, b_v);
[Tb_u, ~, ~]              = elm_tanh_basis(XB, W_u, b_u);
[Tb_v, ~, ~]              = elm_tanh_basis(XB, W_v, b_v);

Zu = null(Tb_u);
Zv = null(Tb_v);
ru = size(Zu,2);
rv = size(Zv,2);

Phi_u_red = Phi_u * Zu;
Phi_v_red = Phi_v * Zv;

solve_ridge = @(A,y,epsv) lsqminnorm(A, y, epsv);

%% -------------------- Setup for Continuous Residuals --------------------
Ny = 2001;
xplot = linspace(-Ymax,Ymax,Ny).';
dx = xplot(2)-xplot(1);
wtrap = ones(Ny,1); wtrap([1 end])=0.5;
inner_cont = @(f,g) sum(wtrap.*conj(f).*g)*dx;

Uplot   = tanh(xplot);
Upplot  = sech(xplot).^2;
Uppplot = -2*tanh(xplot).*sech(xplot).^2;

[Phiu_plot,~,d2Phiu_plot] = elm_tanh_basis(xplot,W_u,b_u);
Phiu_plot_red = Phiu_plot * Zu;

fprintf("==== Running k-sweep for Rayleigh Mixing Layer ====\n");
fprintf("==== Points: %d | Trials per point: %d ====\n\n", num_k, num_trials);

tic;

%% ========================================================================
% K-SWEEP LOOP
% ========================================================================
for idx_k = 1:num_k
    k0 = k_vec(idx_k);
    fprintf('--- Solving for k = %.3f ---\n', k0);
    
    % Rebuild operators that depend on k0
    Bop_u = d2Tdy2_u - k0^2*Phi_u;
    Au    = U .* Bop_u - Upp .* Phi_u;
    Bop_v = d2Tdy2_v - k0^2*Phi_v;
    Av    = U .* Bop_v + 2*Up .* dTdy_v;

    Bop_u_red = Bop_u * Zu;
    Au_red    = Au    * Zu;
    Bop_v_red = Bop_v * Zv;
    Av_red    = Av    * Zv;

    % Storage for trials at this specific k
    lam_trials      = zeros(num_trials,1);
    disc_res_trials = zeros(num_trials,1);
    Y_trials        = cell(num_trials, 1); % Save y vector to calc cont residual later

    for trial = 1:num_trials
        rng(base_seed + idx_k*100 + trial); % Unique seed per k and trial

        y1 = randn(ru,1); y2 = randn(ru,1);
        z1 = randn(rv,1); z2 = randn(rv,1);

        % Init near theoretical expected mode (cr ~ 0, ci > 0)
        lambdaR =  randn * 0.1; 
        lambdaI = rand;

        best_local_ru  = inf;
        best_local_lam = lambdaR + 1i*lambdaI;
        best_local_y   = y1 + 1i*y2;

        for iter = 1:T
            lam_old = lambdaR + 1i*lambdaI;
            lamc    = lam_old;

            % phi-update
            M = Au_red - lamc * Bop_u_red;
            MuMat = real(M); NuMat = imag(M);

            yc_old  = y1 + 1i*y2;
            phi_old = Phi_u_red * yc_old;
            phi_old = phi_old / (norm(phi_old) + 1e-14);

            q  = (phi_old') * Phi_u_red;
            qR = real(q); qI = imag(q);

            Da = [ MuMat, -NuMat; NuMat,  MuMat; sqrt(alphaBN)*qR, -sqrt(alphaBN)*qI; sqrt(alphaBN)*qI,  sqrt(alphaBN)*qR ];
            rhsa = [ zeros(2*N, 1); sqrt(alphaBN); 0 ];
            yy = solve_ridge(Da, rhsa, ridge);
            y1 = yy(1:ru); y2 = yy(ru+1:end);

            % psi-update
            Mv = Av_red - conj(lamc) * Bop_v_red;
            MvMat = real(Mv); NvMat = imag(Mv);

            zc_old  = z1 + 1i*z2;
            psi_old = Phi_v_red * zc_old;
            psi_old = psi_old / (norm(psi_old) + 1e-14);

            p  = (psi_old') * Phi_v_red;
            pR = real(p); pI = imag(p);

            Db = [ MvMat, -NvMat; NvMat,  MvMat; sqrt(alphaBN)*pR, -sqrt(alphaBN)*pI; sqrt(alphaBN)*pI,  sqrt(alphaBN)*pR ];
            rhsb = [ zeros(2*N, 1); sqrt(alphaBN); 0 ];
            zz = solve_ridge(Db, rhsb, ridge);
            z1 = zz(1:rv); z2 = zz(rv+1:end);

            % c-update
            yc = y1 + 1i*y2;
            zc = z1 + 1i*z2;

            vec_Aphi = Au_red * yc;
            vec_Bphi = Bop_u_red * yc;
            vec_psi  = Phi_v_red * zc;

            num = (vec_psi') * vec_Aphi;
            den = (vec_psi') * vec_Bphi;
            lam = num / (den + 1e-14);

            lambdaR = real(lam);
            lambdaI = imag(lam);

            % Residual check
            r_u    = vec_Aphi - lam*vec_Bphi;
            ru_rel = norm(r_u) / (norm(vec_Bphi) + 1e-14);
            
            % LIVE ITERATION DIAGNOSTICS
            if mod(iter, 10) == 0 || iter == 1
            fprintf('    Iter %2d | c = %+.6f %+.6fi | res = %.3e\n', ...
                iter, real(lam), imag(lam), ru_rel);
            end
            
            if ru_rel < best_local_ru
                best_local_ru  = ru_rel;
                best_local_lam = lam;
                best_local_y   = yc; % Save winning y vector
            end

            if abs(lam - lam_old) < tolLam && ru_rel < 1e-6
                fprintf('    -> Converged at iteration %d!\n', iter);
                break
            end
        end

        lam_trials(trial)      = best_local_lam;
        disc_res_trials(trial) = best_local_ru;
        Y_trials{trial}        = best_local_y; 
        
        % EARLY STOPPING LOGIC
        is_farfield = (abs(real(best_local_lam) - 1) < 0.1) || (abs(real(best_local_lam) + 1) < 0.1);
        is_unstable = imag(best_local_lam) > 1e-3; 
        is_accurate = best_local_ru < 1e-3;        

        if ~is_farfield && is_unstable && is_accurate
            fprintf('    -> [EARLY EXIT] Found dominant unstable mode. Skipping remaining trials.\n');
            break; 
        end
    end

    %% --- Filter trials to find the physical unstable mode ---
    valid_ci = 0; % Default to stable if no mode found
    valid_cr = 0;
    chosen_res_disc = NaN;
    chosen_y = [];
    best_res_thresh = 1e-2; 

    for t = 1:num_trials
        c = lam_trials(t);
        res = disc_res_trials(t);
        
        is_farfield = (abs(real(c) - 1) < 0.1) || (abs(real(c) + 1) < 0.1);
        
        if ~is_farfield && res < best_res_thresh
            if imag(c) > valid_ci
                valid_ci = imag(c);
                valid_cr = real(c);
                chosen_res_disc = res;
                chosen_y = Y_trials{t};
            end
        end
    end
    
    %% --- Compute Continuous Residual for the chosen mode ---
    chosen_res_cont = NaN;
    if valid_ci > 0 && ~isempty(chosen_y)
        Bu_plot = d2Phiu_plot - k0^2*Phiu_plot;
        Au_plot = Uplot.*Bu_plot - Uppplot.*Phiu_plot;
        
        Bu_plot_red = Bu_plot * Zu;
        Au_plot_red = Au_plot * Zu;
        
        phi_cont  = Phiu_plot_red * chosen_y;
        Bphi_cont = Bu_plot_red * chosen_y;
        Aphi_cont = Au_plot_red * chosen_y;
        
        lam_val = valid_cr + 1i*valid_ci;
        r_cont  = Aphi_cont - lam_val * Bphi_cont;
        
        num_cont = sqrt(real(inner_cont(r_cont, r_cont)));
        den_cont = sqrt(real(inner_cont(Bphi_cont, Bphi_cont))) + 1e-14;
        chosen_res_cont = num_cont / den_cont;
    end

    c_r_results(idx_k)      = valid_cr;
    c_i_results(idx_k)      = valid_ci;
    res_disc_results(idx_k) = chosen_res_disc;
    res_cont_results(idx_k) = chosen_res_cont;
    
    fprintf('Result for k=%.3f -> c_r = %.6f, c_i = %.6f\n\n', k0, valid_cr, valid_ci);
end

fprintf("Total time elapsed ----- %.4f sec\n\n", toc);

%% ========================================================================
% SUMMARY DIAGNOSTIC TABLE
% ========================================================================
fprintf('================================================================================================\n');
fprintf('                                  K-SWEEP FINAL DIAGNOSTICS                                     \n');
fprintf('================================================================================================\n');
fprintf('    k    |    c_r (Phase)   |   c_i (Growth)   | Growth Rate (wi) |  Disc. Res  |  Cont. Res  \n');
fprintf('------------------------------------------------------------------------------------------------\n');
for i = 1:num_k
    wi = k_vec(i) * c_i_results(i);
    if isnan(res_disc_results(i))
        fprintf('  %.3f  |      Stable      |      Stable      |      Stable      |     NaN     |     NaN     \n', k_vec(i));
    else
        fprintf('  %.3f  |   %+.6f    |    %.6f    |     %.6f     |  %.2e  |  %.2e \n', ...
            k_vec(i), c_r_results(i), c_i_results(i), wi, res_disc_results(i), res_cont_results(i));
    end
end
fprintf('================================================================================================\n\n');

%% ========================================================================
% PLOTTING DISPERSION RELATION (CORRECTED AGAIN)
% ========================================================================
fprintf('Computing Spectral Ground Truth for Plotting...\n');
k_ref = linspace(0.01, 1.2, 50);
growth_rate_ref = zeros(size(k_ref));

% Fast Chebyshev solver to generate the true reference curve
% FIX: Increased N_ref to 600 to resolve the center of the domain!
N_ref = 600; 
[x_ref, D_ref] = cheb(N_ref); 
y_ref = Ymax * x_ref;      
D2_ref = (D_ref^2) / (Ymax^2);
I_ref = eye(size(D2_ref));
U_ref   = diag(tanh(y_ref));
Upp_ref = diag(-2 * tanh(y_ref) .* sech(y_ref).^2);

for i = 1:length(k_ref)
    k_val = k_ref(i);
    L = U_ref * (D2_ref - k_val^2*I_ref) - Upp_ref;
    M = (D2_ref - k_val^2*I_ref);
    L_strip = L(2:end-1, 2:end-1);
    M_strip = M(2:end-1, 2:end-1);
    [~, D_eigen] = eig(L_strip, M_strip);
    c_vals = diag(D_eigen);
    max_ci = max(imag(c_vals));
    if max_ci > 1e-4
        growth_rate_ref(i) = k_val * max_ci;
    end
end
% ---- MISSING PLOTTING COMMANDS ----

% Calculate Growth rate from your ML model
growth_rate_ML = k_vec .* c_i_results';

% Create the figure and draw the lines
figure('Color', 'w', 'Name', 'Dispersion Relation');
plot(k_ref, growth_rate_ref, 'k-', 'LineWidth', 2); hold on;
plot(k_vec, growth_rate_ML, 'ro', 'MarkerSize', 8, 'MarkerFaceColor', 'r');

% Format the graph
grid on;
title('Rayleigh Mixing Layer: Dispersion Relation');
xlabel('Wavenumber (k)');
ylabel('Growth Rate (\omega_i = k c_i)');
legend('Chebyshev Spectral (Ground Truth)', 'SF-ACS ELM Results');
xlim([0, 1.2]);
ylim([0, 0.22]);
%% ========================================================================
% Helper
% ========================================================================
function [Phi, dPhidy, d2Phidy2] = elm_tanh_basis(y, W, b)
    arg = y * W + b;
    Phi = tanh(arg);
    W_mat = repmat(W, size(y,1), 1);
    dPhidy   = W_mat .* (1 - Phi.^2);
    d2Phidy2 = -2 .* (W_mat.^2) .* Phi .* (1 - Phi.^2);
end

function [x,D] = cheb(N)
    if N==0, x=1; D=0; return, end
    x = cos(pi*(0:N)/N)';
    c = [2; ones(N-1,1); 2].*(-1).^(0:N)';
    X = repmat(x,1,N+1);
    dX = X-X';
    D  = (c*(1./c)')./(dX+(eye(N+1)));      % off-diagonal entries
    D  = D - diag(sum(D'));                 % diagonal entries
end