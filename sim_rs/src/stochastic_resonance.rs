/// Stochastic resonance population simulation (Sec. 2.2-2.3):
/// 1. Suprathreshold / sub-threshold noisy threshold population (Stocks 2000 style):
///    N independent units with Gaussian noise sigma and threshold theta, driven by weak
///    sub-threshold amplitude A < theta. Measures amplitude SNR vs N and fits power-law
///    exponent alpha (published: SNR ~ sqrt(N), alpha = 0.5).
/// 2. Amplitude/presence detection vs temporal-order recovery over M = 4 temporal bins
///    (M! = 24 permutations): shows that total population integration detects presence
///    with accuracy -> 1 as N grows while order recovery from the integrated sum remains
///    at 1/M! chance, contrasting with explicit per-bin timing registration.

use crate::linalg::ols_fit;
use crate::rng::Rng;

#[derive(Clone, Debug)]
pub struct SrRow {
    pub n_units: usize,
    pub mean_null: f64,
    pub mean_sig: f64,
    pub std_null: f64,
    pub snr_amplitude: f64,
    pub presence_acc: f64,
    pub order_acc_from_sum: f64,
    pub order_acc_per_bin: f64,
}

/// Evaluate one population size N deterministically from `seed`.
pub fn simulate_sr_for_n(n_units: usize, seed: u64) -> SrRow {
    let mut rng = Rng::new(seed);
    let theta = 0.5_f64;
    let sigma = 0.5_f64; // optimal noise level for sub-threshold signal A = 0.15 < theta
    let amp = 0.15_f64;
    let n_trials = 4000usize;

    // 1. Amplitude SNR: signal present (amp) vs absent (0.0)
    let mut null_counts = Vec::with_capacity(n_trials);
    let mut sig_counts = Vec::with_capacity(n_trials);
    for _ in 0..n_trials {
        let mut c0 = 0usize;
        let mut c1 = 0usize;
        for _ in 0..n_units {
            let z0 = sigma * rng.normal();
            if z0 > theta {
                c0 += 1;
            }
            let z1 = amp + sigma * rng.normal();
            if z1 > theta {
                c1 += 1;
            }
        }
        null_counts.push(c0 as f64);
        sig_counts.push(c1 as f64);
    }

    let mean_null = null_counts.iter().sum::<f64>() / (n_trials as f64);
    let mean_sig = sig_counts.iter().sum::<f64>() / (n_trials as f64);
    let var_null = null_counts
        .iter()
        .map(|&x| (x - mean_null) * (x - mean_null))
        .sum::<f64>()
        / ((n_trials - 1) as f64);
    let std_null = var_null.sqrt();
    let snr_amplitude = (mean_sig - mean_null).abs() / std_null.max(1e-12);

    // 2. Presence vs temporal order over M = 4 temporal bins (4! = 24 permutations)
    // Four distinct sub-threshold pulses in random temporal order.
    let base_amps = [0.06_f64, 0.14_f64, 0.22_f64, 0.30_f64];
    let n_order_trials = 2000usize;
    let mut presence_hits = 0usize;
    let mut sum_order_hits = 0usize;
    let mut bin_order_hits = 0usize;

    // Calibrate threshold halfway between 4-bin null and signal-sum firing counts
    let p_avg = {
        let mut s_null = 0.0;
        let mut s_sig = 0.0;
        for _ in 0..400 {
            for &a in &base_amps {
                let mut cn = 0usize;
                let mut cs = 0usize;
                for _ in 0..n_units {
                    if sigma * rng.normal() > theta {
                        cn += 1;
                    }
                    if a + sigma * rng.normal() > theta {
                        cs += 1;
                    }
                }
                s_null += cn as f64;
                s_sig += cs as f64;
            }
        }
        let null_sum_4 = s_null / 400.0;
        let sig_sum_4 = s_sig / 400.0;
        0.5 * (null_sum_4 + sig_sum_4)
    };

    for trial in 0..n_order_trials {
        let mut perm = [0usize, 1, 2, 3];
        rng.shuffle(&mut perm);

        let present = trial % 2 == 0;
        let mut bin_counts = [0usize; 4];
        let mut total_count = 0usize;
        for bin in 0..4 {
            let a = if present { base_amps[perm[bin]] } else { 0.0 };
            let mut c = 0usize;
            for _ in 0..n_units {
                if a + sigma * rng.normal() > theta {
                    c += 1;
                }
            }
            bin_counts[bin] = c;
            total_count += c;
        }

        // Presence detection from total integrated sum
        let pred_present = (total_count as f64) > p_avg;
        if pred_present == present {
            presence_hits += 1;
        }

        // Order decoding only evaluated on signal-present trials
        if present {
            // Order-blind decoder seeing ONLY total_count can at best guess a fixed/hash order
            // (canonical [0,1,2,3] since total_count is invariant to permutation of bins)
            if perm == [0, 1, 2, 3] {
                sum_order_hits += 1;
            }

            // Per-bin decoder ranks bins by firing count to infer which pulse occurred in each bin
            let mut ranked = [0usize, 1, 2, 3];
            ranked.sort_by_key(|&b| bin_counts[b]);
            // ranked[0] is the bin with smallest count (should have pulse 0), etc.
            let mut inferred_perm = [0usize; 4];
            for (rank, &bin) in ranked.iter().enumerate() {
                inferred_perm[bin] = rank;
            }
            if inferred_perm == perm {
                bin_order_hits += 1;
            }
        }
    }

    let n_present = n_order_trials / 2;
    SrRow {
        n_units,
        mean_null,
        mean_sig,
        std_null,
        snr_amplitude,
        presence_acc: (presence_hits as f64) / (n_order_trials as f64),
        order_acc_from_sum: (sum_order_hits as f64) / (n_present as f64),
        order_acc_per_bin: (bin_order_hits as f64) / (n_present as f64),
    }
}

pub fn run_stochastic_resonance() -> String {
    let ns = [1usize, 4, 16, 64, 256, 1024];
    let mut rows = Vec::new();
    let mut log_n = Vec::new();
    let mut log_snr = Vec::new();

    for (idx, &n) in ns.iter().enumerate() {
        let row = simulate_sr_for_n(n, 2025_02_0001 + (idx as u64) * 1009);
        log_n.push((n as f64).ln());
        log_snr.push(row.snr_amplitude.ln());
        rows.push(row);
    }

    let fit = ols_fit(&log_n, &log_snr);
    let json_rows: Vec<String> = rows
        .iter()
        .map(|r| {
            format!(
                "    {{\"N\": {}, \"mean_null\": {:.4}, \"mean_sig\": {:.4}, \"std_null\": {:.4}, \"snr_amplitude\": {:.5}, \"presence_acc\": {:.4}, \"order_acc_from_sum\": {:.4}, \"order_acc_per_bin\": {:.4}}}",
                r.n_units,
                r.mean_null,
                r.mean_sig,
                r.std_null,
                r.snr_amplitude,
                r.presence_acc,
                r.order_acc_from_sum,
                r.order_acc_per_bin
            )
        })
        .collect();

    format!(
        "{{\n\
  \"model\": \"noisy_threshold_population_stochastic_resonance\",\n\
  \"seed_base\": 2025020001,\n\
  \"params\": {{\"theta\": 0.5, \"sigma\": 0.5, \"amp_snr\": 0.15, \"M_bins\": 4, \"chance_order_acc\": {:.6}}},\n\
  \"snr_power_law_fit\": {{\n\
    \"fitted_exponent_alpha\": {:.6},\n\
    \"published_exponent_alpha\": 0.5,\n\
    \"intercept\": {:.6},\n\
    \"r2\": {:.8}\n\
  }},\n\
  \"sweep\": [\n{}\n  ]\n\
}}\n",
        1.0 / 24.0,
        fit.slope,
        fit.intercept,
        fit.r2,
        json_rows.join(",\n")
    )
}
