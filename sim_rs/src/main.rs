mod analytic;
mod kuramoto;
mod linalg;
mod projection_mc;
mod rng;
mod stochastic_resonance;

use std::env;
use std::fs;
use std::path::PathBuf;

fn out_dir(args: &[String]) -> PathBuf {
    for a in args {
        if let Some(v) = a.strip_prefix("out=") {
            return PathBuf::from(v);
        }
    }
    PathBuf::from("../results")
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let rest = if args.len() > 2 { &args[2..] } else { &args[0..0] };
    let dir = out_dir(rest);
    fs::create_dir_all(&dir).expect("create results dir");

    let run_one = |name: &str| match name {
        "trb_benchmarks" => {
            let json = analytic::run_trb_and_benchmarks();
            fs::write(dir.join("trb_and_benchmarks.json"), json).unwrap();
        }
        "path_degeneracy" => {
            let json = analytic::run_path_degeneracy();
            fs::write(dir.join("path_degeneracy.json"), json).unwrap();
        }
        "projection_bound" => {
            let json = projection_mc::run_projection_bound();
            fs::write(dir.join("projection_bound.json"), json).unwrap();
        }
        "stochastic_resonance" => {
            let json = stochastic_resonance::run_stochastic_resonance();
            fs::write(dir.join("stochastic_resonance.json"), json).unwrap();
        }
        "kuramoto" => {
            let json = kuramoto::run_kuramoto_suite();
            fs::write(dir.join("kuramoto.json"), json).unwrap();
        }
        other => panic!("unknown assay: {other}"),
    };

    match args.get(1).map(|s| s.as_str()) {
        Some("all") | None => {
            for name in [
                "trb_benchmarks",
                "path_degeneracy",
                "projection_bound",
                "stochastic_resonance",
                "kuramoto",
            ] {
                run_one(name);
            }
        }
        Some(name) => run_one(name),
    }
}

/// Engine-only tests: finiteness, exact replay from a seed, linear-algebra invariants,
/// and physical conservation / symmetry invariants of the model. Never asserts the paper's thesis.
#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    #[test]
    fn rng_replays_bit_exact() {
        let mut a = rng::Rng::new(42);
        let mut b = rng::Rng::new(42);
        for _ in 0..1000 {
            assert_eq!(a.next_u64(), b.next_u64());
            assert_eq!(a.normal().to_bits(), b.normal().to_bits());
        }
    }

    #[test]
    fn jacobi_preserves_trace_frobenius_and_reconstructs() {
        let mut r = rng::Rng::new(12345);
        let n = 10;
        let mut a = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in i..n {
                let v = r.normal();
                a[i * n + j] = v;
                a[j * n + i] = v;
            }
        }
        let decomp = linalg::jacobi_symmetric(&a, n);
        assert!(decomp.values.iter().all(|v| v.is_finite()));

        // Trace preservation: sum(lambda) == tr(A)
        let tr_a: f64 = (0..n).map(|i| a[i * n + i]).sum();
        let tr_l: f64 = decomp.values.iter().sum();
        assert!((tr_a - tr_l).abs() < 1e-10, "trace mismatch: {tr_a} vs {tr_l}");

        // Frobenius norm squared: sum(lambda^2) == sum(A_ij^2)
        let frob_a: f64 = a.iter().map(|x| x * x).sum();
        let frob_l: f64 = decomp.values.iter().map(|x| x * x).sum();
        assert!((frob_a - frob_l).abs() < 1e-9, "frob mismatch: {frob_a} vs {frob_l}");

        // Orthogonality V^T V == I and reconstruction V Lambda V^T == A
        for i in 0..n {
            for j in 0..n {
                let mut dot = 0.0;
                let mut rec = 0.0;
                for k in 0..n {
                    dot += decomp.vectors[k * n + i] * decomp.vectors[k * n + j];
                    rec += decomp.vectors[i * n + k]
                        * decomp.values[k]
                        * decomp.vectors[j * n + k];
                }
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((dot - expected).abs() < 1e-10);
                assert!((rec - a[i * n + j]).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn kuramoto_stays_finite_and_replays_exact() {
        let p = kuramoto::KuramotoParams {
            n: 16,
            k_coupling: 3.0,
            d_noise: 0.25,
            omega0: 2.0,
            gamma: 0.5,
            dt: 0.01,
            burn_steps: 500,
            measure_steps: 1000,
            sample_stride: 5,
        };
        let a = kuramoto::simulate_kuramoto(&p, 999, 5);
        let b = kuramoto::simulate_kuramoto(&p, 999, 5);

        assert!(a.r_mean.is_finite() && a.r_mean >= 0.0 && a.r_mean <= 1.0 + 1e-12);
        assert!(a.d_eff_complex.is_finite() && a.d_eff_embed.is_finite() && a.d_eff_ispc.is_finite());
        assert!(a.final_phases.iter().all(|x| x.is_finite() && *x >= 0.0 && *x < TAU));
        assert_eq!(a.r_mean.to_bits(), b.r_mean.to_bits());
        assert_eq!(a.d_eff_complex.to_bits(), b.d_eff_complex.to_bits());
        assert_eq!(a.d_eff_embed.to_bits(), b.d_eff_embed.to_bits());
        assert_eq!(a.final_phases, b.final_phases);
    }

    #[test]
    fn kuramoto_zero_coupling_zero_noise_matches_exact_rotation() {
        let omega = vec![0.5, -1.2, 2.3, 0.0, 4.1];
        let theta0 = vec![0.1, 1.0, 2.5, 3.7, 5.2];
        let mut theta = theta0.clone();
        let mut r = rng::Rng::new(1);
        let dt = 0.01;
        let steps = 500;
        for _ in 0..steps {
            kuramoto::kuramoto_step(&mut theta, &omega, 0.0, 0.0, dt, &mut r);
        }
        let total_t = (steps as f64) * dt;
        for i in 0..omega.len() {
            let expected = (theta0[i] + omega[i] * total_t).rem_euclid(TAU);
            let diff = ((theta[i] - expected + std::f64::consts::PI).rem_euclid(TAU)
                - std::f64::consts::PI)
                .abs();
            assert!(diff < 1e-11, "osc {i}: got {} expected {}", theta[i], expected);
        }
    }

    #[test]
    fn kuramoto_order_parameter_is_rotation_invariant() {
        let theta = vec![0.3, 1.1, 2.7, 4.9, 5.5, 0.8];
        let (r0, _) = kuramoto::order_parameter(&theta);
        let shift = 1.73_f64;
        let shifted: Vec<f64> = theta.iter().map(|t| (t + shift).rem_euclid(TAU)).collect();
        let (r1, _) = kuramoto::order_parameter(&shifted);
        assert!((r0 - r1).abs() < 1e-13);
        assert!(r0 >= 0.0 && r0 <= 1.0 + 1e-13);
    }

    #[test]
    fn tilted_distribution_normalizes_and_is_positive() {
        for &n in &[1usize, 2, 16, 64] {
            for &beta in &[0.0_f64, 1.0, 5.0] {
                let p = projection_mc::tilted_dist(n, beta);
                assert_eq!(p.len(), n);
                assert!(p.iter().all(|&x| x.is_finite() && x > 0.0));
                let s: f64 = p.iter().sum();
                assert!((s - 1.0).abs() < 1e-13);
            }
        }
    }

    #[test]
    fn stochastic_resonance_stays_finite_and_replays_exact() {
        let a = stochastic_resonance::simulate_sr_for_n(16, 777);
        let b = stochastic_resonance::simulate_sr_for_n(16, 777);
        assert!(a.snr_amplitude.is_finite() && a.snr_amplitude >= 0.0);
        assert!(a.presence_acc >= 0.0 && a.presence_acc <= 1.0);
        assert!(a.order_acc_from_sum >= 0.0 && a.order_acc_from_sum <= 1.0);
        assert!(a.order_acc_per_bin >= 0.0 && a.order_acc_per_bin <= 1.0);
        assert_eq!(a.snr_amplitude.to_bits(), b.snr_amplitude.to_bits());
        assert_eq!(a.presence_acc.to_bits(), b.presence_acc.to_bits());
    }
}
