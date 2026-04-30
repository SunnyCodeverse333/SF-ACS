%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% SF-ACS: Strong-Form Alternating Cyclic System
% Orr-Sommerfeld Plane Poiseuille Flow - ALPHA-SWEEP BENCHMARK
% MESH-FREE PIELM (tanh activation) VERSION
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

clear; clc; close all;
warning("off","all");

%% -------------------- Config --------------------
base_seed = 42;
rng(base_seed);

Re       = 10000;
% Sweep range for wavenumber alpha
alpha_vec = linspace(0.6, 1.2, 13); 
num_a     = length(alpha_vec);

Ymax     = 1.0;      % domain [-1,1]
N        = 1000;     % random collocation points
n        = 250;      % hidden neurons for phi
m        = 250;      % hidden neurons for psi

alphaBN  = 1e6;      % Picard normalization penalty
ridge    = 1e-12;    % ridge for LS solve
T        = 200;      % Increased slightly for tricky TS waves
tolLam   = 1e-10;

num_trials = 12;      % Keep 8 to avoid getting trapped in stable branches

%% -------------------- Storage for Sweep --------------------
c_r_results      = zeros(num_a, 1);
c_i_results      = zeros(num_a, 1);
res_disc_results = zeros(num_a, 1);
res_cont_results = zeros(num_a, 1);

%% -------------------- ELM Weight Initialization --------------------
freq_scale = 1.0;
W_u = randn(1, n) * freq_scale; b_u = randn(1, n);
W_v = randn(1, m) * freq_scale; b_v = randn(1, m);

%% -------------------- Domain points & Base flow --------------------
X  = -1 + 2*rand(N,1);   
XB = [-1; 1];            

U   = 1 - X.^2;
Up  = -2*X;
Upp = -2*ones(size(X));

% Basis matrices that DO NOT depend on alpha
[Phi_u, D1_u, D2_u, D3_u, D4_u] = elm_tanh_basis_os(X, W_u, b_u);
[Phi_v, D1_v, D2_v, D3_v, D4_v] = elm_tanh_basis_os(X, W_v, b_v);
[PhiB_u, D1B_u, ~, ~, ~]        = elm_tanh_basis_os(XB, W_u, b_u);
[PhiB_v, D1B_v, ~, ~, ~]        = elm_tanh_basis_os(XB, W_v, b_v);

%% -------------------- Exact BC enforcement by nullspace -----------
Cb_u = [PhiB_u(1,:); PhiB_u(2,:); D1B_u(1,:); D1B_u(2,:)];
Cb_v = [PhiB_v(1,:); PhiB_v(2,:); D1B_v(1,:); D1B_v(2,:)];

Zu = null(Cb_u);
Zv = null(Cb_v);
ru = size(Zu,2);
rv = size(Zv,2);

Phi_u_red = Phi_u * Zu;
Phi_v_red = Phi_v * Zv;

solve_ridge = @(A,y,epsv) lsqminnorm(A, y, epsv);

%% -------------------- Setup for Continuous Residuals --------------
Ny = 3001;
yplot = linspace(-1,1,Ny).';
dy = yplot(2) - yplot(1);
wtrap = ones(Ny,1); wtrap([1 end])=0.5;
inner_cont = @(f,g) sum(wtrap.*(conj(f).*g))*dy;

[Phiu_plot, D1u_plot, D2u_plot, D3u_plot, D4u_plot] = elm_tanh_basis_os(yplot, W_u, b_u);
Phiu_plot_red = Phiu_plot * Zu;

Uplot   = 1 - yplot.^2;
Upplot  = -2*yplot;
Uppplot = -2*ones(size(yplot));

fprintf("==== Running alpha-sweep for Orr-Sommerfeld Poiseuille ====\n");
fprintf("==== Re = %d | Points: %d | Trials: %d ====\n\n", Re, num_a, num_trials);

tic;

%% ========================================================================
% ALPHA-SWEEP LOOP
% ========================================================================
for idx_a = 1:num_a
    alpha_val = alpha_vec(idx_a);
    fprintf('--- Solving for alpha = %.3f ---\n', alpha_val);
    
    %% --- Rebuild Direct Operators ---
    Q_u   = D2_u - alpha_val^2 * Phi_u;
    Q2_u  = D4_u - 2*alpha_val^2*D2_u + alpha_val^4*Phi_u;
    A_u   = Q2_u - 1i*alpha_val*Re*( U .* Q_u - Upp .* Phi_u );
    M_u   = -1i*alpha_val*Re * Q_u;
    
    A_u_red = A_u * Zu;
    M_u_red = M_u * Zu;

    %% --- Rebuild Adjoint Operators ---
    Q_v   = D2_v - alpha_val^2 * Phi_v;
    Q2_v  = D4_v - 2*alpha_val^2*D2_v + alpha_val^4*Phi_v;
    A_v   = Q2_v + 1i*alpha_val*Re*( U .* Q_v + 2*Up .* D1_v );
    M_v   = 1i*alpha_val*Re * Q_v;
    
    A_v_red = A_v * Zv;
    M_v_red = M_v * Zv;

    lam_trials      = zeros(num_trials,1);
    disc_res_trials = zeros(num_trials,1);
    Y_trials        = cell(num_trials, 1);

    for trial = 1:num_trials
        rng(base_seed + idx_a*100 + trial);

        y1 = randn(ru,1); y2 = randn(ru,1);
        z1 = randn(rv,1); z2 = randn(rv,1);

        % Init near TS wave branch
        lambdaR =rand; 
        lambdaI = randn*0.1;

        best_local_ru  = inf;
        best_local_lam = lambdaR + 1i*lambdaI;
        best_local_y   = y1 + 1i*y2;

        for iter = 1:T
            lam_old = lambdaR + 1i*lambdaI;
            lamc    = lam_old;

            % phi-update
            Rphi  = A_u_red - lamc * M_u_red;
            RRphi = real(Rphi); IRphi = imag(Rphi);

            yc_old  = y1 + 1i*y2;
            phi_old = Phi_u_red * yc_old;
            phi_old = phi_old / (norm(phi_old) + 1e-14);

            q  = (phi_old') * Phi_u_red;
            qR = real(q); qI = imag(q);

            Da = [ RRphi, -IRphi; IRphi,  RRphi; sqrt(alphaBN)*qR, -sqrt(alphaBN)*qI; sqrt(alphaBN)*qI,  sqrt(alphaBN)*qR ];
            rhsa = [ zeros(2*N,1); sqrt(alphaBN); 0 ];
            yy = solve_ridge(Da, rhsa, ridge);
            y1 = yy(1:ru); y2 = yy(ru+1:end);

            % psi-update
            Rpsi  = A_v_red - conj(lamc) * M_v_red;
            RRpsi = real(Rpsi); IRpsi = imag(Rpsi);

            zc_old  = z1 + 1i*z2;
            psi_old = Phi_v_red * zc_old;
            psi_old = psi_old / (norm(psi_old) + 1e-14);

            p  = (psi_old') * Phi_v_red;
            pR = real(p); pI = imag(p);

            Db = [ RRpsi, -IRpsi; IRpsi,  RRpsi; sqrt(alphaBN)*pR, -sqrt(alphaBN)*pI; sqrt(alphaBN)*pI,  sqrt(alphaBN)*pR ];
            rhsb = [ zeros(2*N,1); sqrt(alphaBN); 0 ];
            zz = solve_ridge(Db, rhsb, ridge);
            z1 = zz(1:rv); z2 = zz(rv+1:end);

            % lambda-update
            yc = y1 + 1i*y2; zc = z1 + 1i*z2;
            vec_Aphi = A_u_red * yc;
            vec_Mphi = M_u_red * yc;
            vec_psi  = Phi_v_red * zc;

            num = (vec_psi') * vec_Aphi;
            den = (vec_psi') * vec_Mphi;
            lam = num / (den + 1e-14);

            lambdaR = real(lam); lambdaI = imag(lam);

            % Residual
            r_u    = vec_Aphi - lam*vec_Mphi;
            ru_rel = norm(r_u) / (norm(vec_Mphi) + 1e-14);
            
            if mod(iter, 20) == 0 || iter == 1
                fprintf('    Iter %3d | c = %+.6f %+.6fi | res = %.3e\n', iter, real(lam), imag(lam), ru_rel);
            end
            
            if ru_rel < best_local_ru
                best_local_ru  = ru_rel;
                best_local_lam = lam;
                best_local_y   = yc;
            end

            if abs(lam - lam_old) < tolLam && ru_rel < 1e-6
                fprintf('    -> Converged at iteration %d!\n', iter);
                break
            end
        end
        fprintf('----------------------------------------------------------\n');

        lam_trials(trial)      = best_local_lam;
        disc_res_trials(trial) = best_local_ru;
        Y_trials{trial}        = best_local_y; 
    end

    %% --- Filter trials to find the TS Mode (THEOREM-BASED FILTER) ---
    % Instead of a guessed window, we use strict fluid dynamic theorems
    % and the power of your Alternating Cyclic System's residual.

    valid_ci = NaN; 
    valid_cr = NaN;
    chosen_res_disc = inf;
    chosen_y = [];

    for t = 1:num_trials
        c = lam_trials(t);
        res = disc_res_trials(t);
        
        % THEOREM 1: Howard's Semicircle Theorem
        % Phase speed (c_r) MUST physically lie between U_min (0) and U_max (1).
        is_howard_compliant = (real(c) > 0.0) && (real(c) < 1.0);
        
        % THEOREM 2: Viscous Instability Limits
        % True physical TS waves are delicately damped by viscosity. 
        % Anything with massive growth (c_i > 0.1) is a known spurious ghost.
        is_physically_bounded = imag(c) < 0.1;
        
        % If it obeys the laws of physics, let the residual decide the winner!
        if is_howard_compliant && is_physically_bounded && (res < chosen_res_disc) && (res < 1e-2)
            valid_ci = imag(c);
            valid_cr = real(c);
            chosen_res_disc = res;
            chosen_y = Y_trials{t};
        end
    end
    
    %% --- Compute Continuous Residual for the chosen mode ---
    chosen_res_cont = NaN;
    if valid_ci > -inf && ~isempty(chosen_y)
        % Rebuild continuous operators for this alpha
        Q_u_plot  = D2u_plot - alpha_val^2 * Phiu_plot;
        Q2_u_plot = D4u_plot - 2*alpha_val^2*D2u_plot + alpha_val^4*Phiu_plot;
        A_u_plot  = Q2_u_plot - 1i*alpha_val*Re*( Uplot .* Q_u_plot - Uppplot .* Phiu_plot );
        M_u_plot  = -1i*alpha_val*Re * Q_u_plot;
        
        A_u_plot_red  = A_u_plot  * Zu;
        M_u_plot_red  = M_u_plot  * Zu;
        
        Aphi_cont = A_u_plot_red * chosen_y;
        Mphi_cont = M_u_plot_red * chosen_y;
        
        lam_val = valid_cr + 1i*valid_ci;
        r_cont  = Aphi_cont - lam_val * Mphi_cont;
        
        num_cont = sqrt(real(inner_cont(r_cont, r_cont)));
        den_cont = sqrt(real(inner_cont(Mphi_cont, Mphi_cont))) + 1e-14;
        chosen_res_cont = num_cont / den_cont;
    end

    c_r_results(idx_a)      = valid_cr;
    c_i_results(idx_a)      = valid_ci;
    res_disc_results(idx_a) = chosen_res_disc;
    res_cont_results(idx_a) = chosen_res_cont;
    
    fprintf('Result for alpha=%.3f -> c_r = %.6f, c_i = %.6f\n\n', alpha_val, valid_cr, valid_ci);
end

fprintf("Total time elapsed ----- %.4f sec\n\n", toc);

%% ========================================================================
% SUMMARY DIAGNOSTIC TABLE
% ========================================================================
fprintf('================================================================================================\n');
fprintf('                                  ALPHA-SWEEP FINAL DIAGNOSTICS                                 \n');
fprintf('================================================================================================\n');
fprintf('  alpha  |    c_r (Phase)   |   c_i (Growth)   | Growth Rate (wi) |  Disc. Res  |  Cont. Res  \n');
fprintf('------------------------------------------------------------------------------------------------\n');
for i = 1:num_a
    wi = alpha_vec(i) * c_i_results(i);
    if isnan(res_disc_results(i))
        fprintf('  %.3f  |      Failed      |      Failed      |      Failed      |     NaN     |     NaN     \n', alpha_vec(i));
    else
        fprintf('  %.3f  |   %+.6f    |   %+.6f    |    %+.6f     |  %.2e  |  %.2e \n', ...
            alpha_vec(i), c_r_results(i), c_i_results(i), wi, res_disc_results(i), res_cont_results(i));
    end
end
fprintf('================================================================================================\n\n');

%% ========================================================================
% PLOTTING DISPERSION RELATION (OS SPECTRAL GROUND TRUTH)
% ========================================================================
fprintf('Computing 4th-Order Spectral Ground Truth for Plotting...\n');
a_ref = linspace(0.6, 1.2, 30);
growth_rate_ref = zeros(size(a_ref));

N_ref = 150; 
[x_ref, D] = cheb(N_ref); 
D2 = D^2; D4 = D^4;
I = eye(N_ref+1);
U_ref   = diag(1 - x_ref.^2);
Upp_ref = diag(-2 * ones(size(x_ref)));

for i = 1:length(a_ref)
    a_val = a_ref(i);
    
    % Orr-Sommerfeld Operators (matching your A and M exactly)
    A = D4 - 2*a_val^2*D2 + a_val^4*I - 1i*a_val*Re*(U_ref*(D2 - a_val^2*I) - Upp_ref);
    B = -1i*a_val*Re*(D2 - a_val^2*I);
    
    % Apply clamped boundary conditions (phi=0, phi'=0 at walls)
    % Overwrite rows 1, 2 (top wall) and N, N+1 (bottom wall)
    A(1,:) = I(1,:); B(1,:) = 0;
    A(2,:) = D(1,:); B(2,:) = 0;
    A(N_ref,:) = D(N_ref+1,:); B(N_ref,:) = 0;
    A(N_ref+1,:) = I(N_ref+1,:); B(N_ref+1,:) = 0;
    
    [~, D_eigen] = eig(A, B);
    c_vals = diag(D_eigen);
    
    % Filter spurious modes to find true TS wave
    valid = isfinite(c_vals) & abs(c_vals) < 10;
    c_vals = c_vals(valid);
    max_ci = max(imag(c_vals));
    growth_rate_ref(i) = a_val * max_ci;
end

% ---- PLOTTING COMMANDS ----
growth_rate_ML = alpha_vec .* c_i_results';

figure('Color', 'w', 'Name', 'Poiseuille Dispersion Relation');
plot(a_ref, growth_rate_ref, 'k-', 'LineWidth', 2); hold on;
plot(alpha_vec, growth_rate_ML, 'ro', 'MarkerSize', 8, 'MarkerFaceColor', 'r');

grid on;
title(sprintf('Plane Poiseuille Flow: TS Wave Growth (Re = %d)', Re));
xlabel('Wavenumber (\alpha)');
ylabel('Growth Rate (\omega_i = \alpha c_i)');
legend('Chebyshev Spectral (Ground Truth)', 'SF-ACS ELM Results');
xlim([0.6, 1.2]);

%% ========================================================================
% Helper Functions
% ========================================================================
function [Phi, D1, D2, D3, D4] = elm_tanh_basis_os(y, W, b)
    Z = y * W + b;
    T  = tanh(Z);
    S2 = 1 - T.^2; 

    W1 = repmat(W, size(y,1), 1);
    W2 = W1.^2; W3 = W1.^3; W4 = W1.^4;

    Phi = T;
    d1z = S2;
    d2z = -2*T.*S2;
    d3z = -2 + 8*T.^2 - 6*T.^4;
    d4z = 16*T - 40*T.^3 + 24*T.^5;

    D1 = W1 .* d1z;
    D2 = W2 .* d2z;
    D3 = W3 .* d3z;
    D4 = W4 .* d4z;
end

function [x,D] = cheb(N)
    if N==0, x=1; D=0; return, end
    x = cos(pi*(0:N)/N)';
    c = [2; ones(N-1,1); 2].*(-1).^(0:N)';
    X = repmat(x,1,N+1);
    dX = X-X';
    D  = (c*(1./c)')./(dX+(eye(N+1)));      
    D  = D - diag(sum(D'));                 
end