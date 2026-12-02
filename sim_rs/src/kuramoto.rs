/// Stochastic Kuramoto oscillator model (Sec. 5, Eqs. 5.1-5.4) and Appendix C estimator audit.
///
/// Integrates Eq. (5.1):
///   d theta_i = [ omega_i + (K/N) sum_j sin(theta_j - theta_i) ] dt + sqrt(2 D dt) xi_i
/// using Euler-Maruyama with deterministic SplitMix64 Box-Muller noise and Lorentzian
/// (Cauchy) intrinsic frequencies omega_i ~ Cauchy(omega_0, gamma).
///
/// Measures directly from trajectories:
///   1. Order parameter <r> = <| (1/N) sum_j exp(i theta_j) |>
///   2. D_eff via three distinct definitions:
///      - complex Hermitian coherence matrix C_ij = (1/T) sum_t exp(i(theta_i - theta_j))
///      - real 2N x 2N covariance matrix of (cos theta_i, sin theta_i)
///      - Appendix C real entrywise ISPC matrix W_ij = |C_ij|, plus min_eig(W)
///   3. Appendix C surrogate audit:
///      - published constant phase-offset surrogate z_m -> exp(i phi_m) z_m
///      - valid circular time-shift surrogate z_m(t) -> z_m((t + tau_m) mod T)
///      - comparing Appendix A.2 kappa = D_sur / D_data vs Appendix C kappa = D_data / D_sur
///   4. Exact 4-channel, 2-sample ISPC non-PSD witness check via Jacobi eigensolver.

use crate::linalg::{
    hermitian_eigenvalues, jacobi_symmetric, median, ols_fit, participation_ratio,
    sample_covariance,
};
use crate::rng::Rng;
use std::f64::consts::TAU;

#[derive(Clone, Debug)]
pub struct KuramotoParams {
    pub n: usize,
    pub k_coupling: f64,
    pub d_noise: f64,
    pub omega0: f64,
    pub gamma: f64,
    pub dt: f64,
    pub burn_steps: usize,
    pub measure_steps: usize,
    pub sample_stride: usize,
}

#[derive(Clone, Debug)]
pub struct KuramotoRun {
    pub r_mean: f64,
    pub r_std: f64,
    pub d_eff_complex: f64,
    pub d_eff_embed: f64,
    pub d_eff_ispc: f64,
    pub min_eig_complex: f64,
    pub min_eig_ispc: f64,
    pub kappa_const_offset_max_err: f64,
    pub d_sur_timeshift_complex: f64,
    pub kappa_timeshift_app_a: f64,
    pub kappa_timeshift_app_c: f64,
    pub e_collapse_nats_dtheta_01: f64,
    pub final_phases: Vec<f64>,
}

/// Compute Kuramoto order parameter r and mean phase psi from phases.
pub fn order_parameter(theta: &[f64]) -> (f64, f64) {
    let n = theta.len() as f64;
    let mut re = 0.0;
    let mut im = 0.0;
    for &th in theta {
        re += th.cos();
        im += th.sin();
    }
    re /= n;
    im /= n;
    ((re * re + im * im).sqrt(), im.atan2(re))
}

/// Advance stochastic Kuramoto state by one Euler-Maruyama step using O(N) mean-field form:
/// (1/N) sum_j sin(theta_j - theta_i) = r * sin(psi - theta_i).
pub fn kuramoto_step(
    theta: &mut [f64],
    omega: &[f64],
    k_coupling: f64,
    d_noise: f64,
    dt: f64,
    rng: &mut Rng,
) {
    let (r, psi) = order_parameter(theta);
    let noise_scale = (2.0 * d_noise * dt).sqrt();
    for i in 0..theta.len() {
        let drift = omega[i] + k_coupling * r * (psi - theta[i]).sin();
        let noise = if d_noise > 0.0 {
            noise_scale * rng.normal()
        } else {
            0.0
        };
        theta[i] = (theta[i] + drift * dt + noise).rem_euclid(TAU);
    }
}

/// Build complex coherence matrix C_ij = (1/T) sum_t exp(i(theta_i(t) - theta_j(t)))
/// and entrywise magnitude matrix W_ij = |C_ij| from phase history (T x N, row-major).
pub fn coherence_matrices(
    cos_hist: &[f64],
    sin_hist: &[f64],
    t_len: usize,
    n: usize,
    offsets: Option<&[usize]>,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut c_re = vec![0.0_f64; n * n];
    let mut c_im = vec![0.0_f64; n * n];
    let mut w_mag = vec![0.0_f64; n * n];
    let inv_t = 1.0 / (t_len as f64);

    for i in 0..n {
        c_re[i * n + i] = 1.0;
        c_im[i * n + i] = 0.0;
        w_mag[i * n + i] = 1.0;
        let off_i = offsets.map_or(0, |o| o[i]);
        for j in (i + 1)..n {
            let off_j = offsets.map_or(0, |o| o[j]);
            let mut sr = 0.0;
            let mut si = 0.0;
            for t in 0..t_len {
                let ti = (t + off_i) % t_len;
                let tj = (t + off_j) % t_len;
                let ci = cos_hist[ti * n + i];
                let si_t = sin_hist[ti * n + i];
                let cj = cos_hist[tj * n + j];
                let sj_t = sin_hist[tj * n + j];
                // exp(i(th_i - th_j)) = (ci + i si_t)(cj - i sj_t)
                sr += ci * cj + si_t * sj_t;
                si += si_t * cj - ci * sj_t;
            }
            let r = sr * inv_t;
            let im = si * inv_t;
            let m = (r * r + im * im).sqrt();
            c_re[i * n + j] = r;
            c_re[j * n + i] = r;
            c_im[i * n + j] = im;
            c_im[j * n + i] = -im;
            w_mag[i * n + j] = m;
            w_mag[j * n + i] = m;
        }
    }
    (c_re, c_im, w_mag)
}

/// Run one Kuramoto configuration with `n_surrogates` Appendix C surrogates.
pub fn simulate_kuramoto(p: &KuramotoParams, seed: u64, n_surrogates: usize) -> KuramotoRun {
    let mut rng = Rng::new(seed);
    let n = p.n;
    // Draw Lorentzian intrinsic frequencies (truncated only at extreme tails via rng.cauchy clamp)
    let omega: Vec<f64> = (0..n).map(|_| rng.cauchy(p.omega0, p.gamma)).collect();
    let mut theta: Vec<f64> = (0..n).map(|_| rng.next_f64() * TAU).collect();

    for _ in 0..p.burn_steps {
        kuramoto_step(&mut theta, &omega, p.k_coupling, p.d_noise, p.dt, &mut rng);
    }

    let n_samples = p.measure_steps / p.sample_stride;
    let mut cos_hist = Vec::with_capacity(n_samples * n);
    let mut sin_hist = Vec::with_capacity(n_samples * n);
    let mut embed_obs = Vec::with_capacity(n_samples * 2 * n);
    let mut r_sum = 0.0;
    let mut r_sq_sum = 0.0;

    for step in 0..p.measure_steps {
        kuramoto_step(&mut theta, &omega, p.k_coupling, p.d_noise, p.dt, &mut rng);
        if step % p.sample_stride == 0 {
            let (r, _) = order_parameter(&theta);
            r_sum += r;
            r_sq_sum += r * r;
            for &th in &theta {
                let c = th.cos();
                let s = th.sin();
                cos_hist.push(c);
                sin_hist.push(s);
                embed_obs.push(c);
                embed_obs.push(s);
            }
        }
    }

    let r_mean = r_sum / (n_samples as f64);
    let r_var = (r_sq_sum / (n_samples as f64) - r_mean * r_mean).max(0.0);
    let r_std = r_var.sqrt();

    // 1. Complex coherence matrix C and Appendix C ISPC matrix W = |C|
    let (c_re, c_im, w_mag) = coherence_matrices(&cos_hist, &sin_hist, n_samples, n, None);
    let eigs_c = hermitian_eigenvalues(&c_re, &c_im, n);
    let d_eff_complex = participation_ratio(&eigs_c);
    let min_eig_complex = *eigs_c.last().unwrap_or(&0.0);

    let decomp_w = jacobi_symmetric(&w_mag, n);
    let d_eff_ispc = participation_ratio(&decomp_w.values);
    let min_eig_ispc = *decomp_w.values.last().unwrap_or(&0.0);

    // 2. Real 2N x 2N embedding covariance of (cos theta_i, sin theta_i)
    let cov_embed = sample_covariance(&embed_obs, n_samples, 2 * n);
    let decomp_embed = jacobi_symmetric(&cov_embed, 2 * n);
    let d_eff_embed = participation_ratio(&decomp_embed.values);

    // 3. Appendix C bug #1 empirical verification: constant phase-offset surrogate
    let mut max_const_err = 0.0_f64;
    if n_surrogates > 0 {
        let const_phases: Vec<f64> = (0..n).map(|_| rng.next_f64() * TAU).collect();
        let mut cos_off = vec![0.0_f64; n_samples * n];
        let mut sin_off = vec![0.0_f64; n_samples * n];
        for t in 0..n_samples {
            for i in 0..n {
                let cp = const_phases[i].cos();
                let sp = const_phases[i].sin();
                let ci = cos_hist[t * n + i];
                let si = sin_hist[t * n + i];
                cos_off[t * n + i] = ci * cp - si * sp;
                sin_off[t * n + i] = si * cp + ci * sp;
            }
        }
        let (_, _, w_off) = coherence_matrices(&cos_off, &sin_off, n_samples, n, None);
        for (&a, &b) in w_mag.iter().zip(w_off.iter()) {
            max_const_err = max_const_err.max((a - b).abs());
        }
    }

    // 4. Valid circular time-shift surrogates for complex coherence C
    let mut sur_dims = Vec::with_capacity(n_surrogates.max(1));
    for _ in 0..n_surrogates {
        let offsets: Vec<usize> = (0..n)
            .map(|_| (rng.next_u64() as usize) % n_samples)
            .collect();
        let (sr, si, _) = coherence_matrices(&cos_hist, &sin_hist, n_samples, n, Some(&offsets));
        let eigs_s = hermitian_eigenvalues(&sr, &si, n);
        sur_dims.push(participation_ratio(&eigs_s));
    }
    let d_sur_med = if sur_dims.is_empty() {
        d_eff_complex
    } else {
        median(&sur_dims)
    };
    let kappa_app_a = d_sur_med / d_eff_complex.max(1e-12); // Appendix A.2: D_sur / D_data
    let kappa_app_c = d_eff_complex / d_sur_med.max(1e-12); // Appendix C: D_data / D_sur

    // Eq. (5.4) collapse bound from D_eff_embed to D'=2 at angular resolution Delta theta = 0.1 rad
    let e_collapse_nats = (d_eff_embed - 2.0).max(0.0) * (TAU / 0.1_f64).ln();

    KuramotoRun {
        r_mean,
        r_std,
        d_eff_complex,
        d_eff_embed,
        d_eff_ispc,
        min_eig_complex,
        min_eig_ispc,
        kappa_const_offset_max_err: max_const_err,
        d_sur_timeshift_complex: d_sur_med,
        kappa_timeshift_app_a: kappa_app_a,
        kappa_timeshift_app_c: kappa_app_c,
        e_collapse_nats_dtheta_01: e_collapse_nats,
        final_phases: theta,
    }
}

/// Numerical verification of the Lean 4-channel, 2-sample non-PSD ISPC witness.
fn verify_ispc_non_psd_witness() -> (f64, f64, Vec<f64>) {
    // Phases: t=0 all (1,0); t=1: (1,0), (7/25,24/25), (-1,0), (-7/25,-24/25)
    let cos_h = vec![
        1.0, 1.0, 1.0, 1.0,
        1.0, 7.0 / 25.0, -1.0, -7.0 / 25.0,
    ];
    let sin_h = vec![
        0.0, 0.0, 0.0, 0.0,
        0.0, 24.0 / 25.0, 0.0, -24.0 / 25.0,
    ];
    let (c_re, c_im, w_mag) = coherence_matrices(&cos_h, &sin_h, 2, 4, None);
    let eigs_c = hermitian_eigenvalues(&c_re, &c_im, 4);
    let decomp_w = jacobi_symmetric(&w_mag, 4);
    (
        *eigs_c.last().unwrap(),
        *decomp_w.values.last().unwrap(),
        decomp_w.values,
    )
}

pub fn run_kuramoto_suite() -> String {
    let n_main = 24usize;
    let gamma = 0.5_f64;
    let d_noise = 0.25_f64;
    let k_crit_theory = 2.0 * (gamma + d_noise); // = 1.5 in infinite-N Lorentzian limit
    let ks = [0.0_f64, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0];

    let mut sweep_json = Vec::new();
    let mut neg_ispc_count = 0usize;
    let mut min_ispc_eig_seen = f64::INFINITY;
    let mut max_const_sur_err = 0.0_f64;

    for (idx, &k) in ks.iter().enumerate() {
        let p = KuramotoParams {
            n: n_main,
            k_coupling: k,
            d_noise,
            omega0: 2.0,
            gamma,
            dt: 0.01,
            burn_steps: 3000,
            measure_steps: 6000,
            sample_stride: 5, // 1200 time samples
        };
        let res = simulate_kuramoto(&p, 2025_05_0001 + (idx as u64) * 7919, 15);
        if res.min_eig_ispc < -1e-6 {
            neg_ispc_count += 1;
        }
        min_ispc_eig_seen = min_ispc_eig_seen.min(res.min_eig_ispc);
        max_const_sur_err = max_const_sur_err.max(res.kappa_const_offset_max_err);
        sweep_json.push(format!(
            "    {{\"K\": {:.2}, \"r_mean\": {:.5}, \"r_std\": {:.5}, \"D_eff_complex\": {:.4}, \"D_eff_embed_2N\": {:.4}, \"D_eff_ispc\": {:.4}, \"min_eig_complex\": {:.6}, \"min_eig_ispc\": {:.6}, \"const_phase_surrogate_max_W_diff\": {:.3e}, \"D_sur_timeshift\": {:.4}, \"kappa_timeshift_appA_Dsur_over_Ddata\": {:.4}, \"kappa_timeshift_appC_Ddata_over_Dsur\": {:.4}, \"E_collapse_nats_dtheta_0_1\": {:.4}}}",
            k,
            res.r_mean,
            res.r_std,
            res.d_eff_complex,
            res.d_eff_embed,
            res.d_eff_ispc,
            res.min_eig_complex,
            res.min_eig_ispc,
            res.kappa_const_offset_max_err,
            res.d_sur_timeshift_complex,
            res.kappa_timeshift_app_a,
            res.kappa_timeshift_app_c,
            res.e_collapse_nats_dtheta_01
        ));
    }

    // N-scaling check in incoherent (K = 0) vs synchronized (K = 15) regimes
    let ns_scale = [8usize, 16, 24, 32, 48];
    let mut xs_n = Vec::new();
    let mut ys_incoh_c = Vec::new();
    let mut ys_incoh_emb = Vec::new();
    let mut scale_json = Vec::new();

    for (idx, &n_cur) in ns_scale.iter().enumerate() {
        let p_incoh = KuramotoParams {
            n: n_cur,
            k_coupling: 0.0,
            d_noise,
            omega0: 2.0,
            gamma,
            dt: 0.01,
            burn_steps: 2000,
            measure_steps: 5000,
            sample_stride: 5,
        };
        let p_sync = KuramotoParams {
            k_coupling: 15.0,
            ..p_incoh.clone()
        };
        let r_in = simulate_kuramoto(&p_incoh, 2025_06_0001 + (idx as u64) * 3571, 0);
        let r_sy = simulate_kuramoto(&p_sync, 2025_06_0001 + (idx as u64) * 3571, 0);
        xs_n.push(n_cur as f64);
        ys_incoh_c.push(r_in.d_eff_complex);
        ys_incoh_emb.push(r_in.d_eff_embed);
        scale_json.push(format!(
            "    {{\"N\": {}, \"incoh_r\": {:.4}, \"incoh_D_eff_complex\": {:.4}, \"incoh_D_eff_embed_2N\": {:.4}, \"sync_r\": {:.4}, \"sync_D_eff_complex\": {:.4}, \"sync_D_eff_embed_2N\": {:.4}}}",
            n_cur, r_in.r_mean, r_in.d_eff_complex, r_in.d_eff_embed, r_sy.r_mean, r_sy.d_eff_complex, r_sy.d_eff_embed
        ));
    }
    let fit_incoh_c = ols_fit(&xs_n, &ys_incoh_c);
    let fit_incoh_emb = ols_fit(&xs_n, &ys_incoh_emb);

    let (wit_min_c, wit_min_w, wit_eigs_w) = verify_ispc_non_psd_witness();

    format!(
        "{{\n\
  \"model\": \"stochastic_kuramoto_lorentzian\",\n\
  \"seed_base\": 2025050001,\n\
  \"params\": {{\"N\": {}, \"omega0\": 2.0, \"gamma\": {}, \"D_noise\": {}, \"K_crit_infinite_N_theory\": {}, \"dt\": 0.01, \"n_samples\": 1200, \"n_surrogates\": 15}},\n\
  \"coupling_sweep\": [\n{}\n  ],\n\
  \"n_scaling_incoherent_vs_synchronized\": {{\n\
    \"incoherent_D_eff_complex_vs_N\": {{\"slope\": {:.5}, \"intercept\": {:.5}, \"r2\": {:.6}}},\n\
    \"incoherent_D_eff_embed_vs_N\": {{\"slope\": {:.5}, \"intercept\": {:.5}, \"r2\": {:.6}}},\n\
    \"points\": [\n{}\n    ]\n\
  }},\n\
  \"appendix_C_audit\": {{\n\
    \"const_phase_offset_max_W_diff_across_sweep\": {:.3e},\n\
    \"kuramoto_sweep_runs_with_negative_ISPC_eig\": {},\n\
    \"min_ISPC_eig_seen_in_kuramoto_sweep\": {:.6},\n\
    \"exact_4ch_2sample_witness\": {{\n\
      \"min_eig_complex_C\": {:.6},\n\
      \"min_eig_ISPC_W\": {:.6},\n\
      \"all_eigs_ISPC_W\": [{:.6}, {:.6}, {:.6}, {:.6}]\n\
    }}\n\
  }}\n\
}}\n",
        n_main,
        gamma,
        d_noise,
        k_crit_theory,
        sweep_json.join(",\n"),
        fit_incoh_c.slope,
        fit_incoh_c.intercept,
        fit_incoh_c.r2,
        fit_incoh_emb.slope,
        fit_incoh_emb.intercept,
        fit_incoh_emb.r2,
        scale_json.join(",\n"),
        max_const_sur_err,
        neg_ispc_count,
        min_ispc_eig_seen,
        wit_min_c,
        wit_min_w,
        wit_eigs_w[0],
        wit_eigs_w[1],
        wit_eigs_w[2],
        wit_eigs_w[3]
    )
}
