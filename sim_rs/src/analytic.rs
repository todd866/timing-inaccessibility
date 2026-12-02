/// Exact physical benchmarks, worked examples, and tables from demon.tex
/// (BioSystems 258, 105632, 2025), plus comparison with v2.0/figures/generate_figures.py.

pub const K_B: f64 = 1.380_649e-23; // CODATA 2018 Boltzmann constant (J/K)
pub const H_PLANCK: f64 = 6.626_070_15e-34; // J*s
pub const C_LIGHT: f64 = 2.997_924_58e8; // m/s
pub const N_AVOGADRO: f64 = 6.022_140_76e23; // mol^-1
pub const JOULES_PER_KCAL: f64 = 4184.0;
pub const T_ROOM: f64 = 300.0; // K

pub fn log2_factorial(m: usize) -> f64 {
    (1..=m).map(|k| (k as f64).log2()).sum()
}

pub fn stirling_log2_lower(m: usize) -> f64 {
    if m == 0 {
        0.0
    } else {
        let mf = m as f64;
        mf * mf.log2() - mf * std::f64::consts::LOG2_E
    }
}

pub fn run_trb_and_benchmarks() -> String {
    let kt = K_B * T_ROOM;
    let e_landauer = kt * 2.0_f64.ln();

    // M = 10 concrete example (Significance, Sec 2.1, Sec 2.2)
    let fact_10: u64 = (1..=10).product();
    let log2_fact_10 = log2_factorial(10);
    let b_cap_10 = log2_fact_10.ceil() as u64;
    let e_min_10 = e_landauer * log2_fact_10;
    let e_min_10_aj = e_min_10 * 1e18;
    let e_sig_sub = 1e-23_f64;
    let ratio_m10_vs_sig = e_min_10 / e_sig_sub;

    // TRB scaling sweep M = 2..100
    let ms = [2usize, 4, 6, 8, 10, 12, 16, 20, 50, 100];
    let mut sweep_rows = Vec::new();
    for &m in &ms {
        let exact_bits = log2_factorial(m);
        let stirling_bits = stirling_log2_lower(m);
        let e_j = exact_bits * e_landauer;
        sweep_rows.push(format!(
            "    {{\"M\": {}, \"log2_M_fact\": {:.6}, \"ceil_bits\": {}, \"stirling_lower_bits\": {:.6}, \"E_min_J\": {:.6e}, \"stirling_holds\": {}}}",
            m,
            exact_bits,
            exact_bits.ceil() as u64,
            stirling_bits,
            e_j,
            exact_bits >= stirling_bits
        ));
    }

    // Sec 1.2 Protein folding efficiency gap
    let bits_48 = 48.0 / 2.0_f64.log10();
    let bits_100 = 100.0 / 2.0_f64.log10();
    let e_dig_48 = bits_48 * e_landauer;
    let e_dig_100 = bits_100 * e_landauer;
    let cmos_low = bits_48 * 1e4;
    let cmos_high = bits_100 * 1e6;

    // Appendix B.1 Protein folding energetics & 3^100
    let log10_3_100 = 100.0 * 3.0_f64.log10();
    let log10_3_100_div_1e6 = log10_3_100 - 6.0;
    let dg_5_kcal_j = 5.0 * JOULES_PER_KCAL / N_AVOGADRO;
    let dg_15_kcal_j = 15.0 * JOULES_PER_KCAL / N_AVOGADRO;
    let e_collapse_d20 = 20.0 * e_landauer;
    let e_collapse_d50 = 50.0 * e_landauer;

    // Appendix B.2 Neural photon & collapse
    let e_photon_600nm = H_PLANCK * C_LIGHT / 600e-9;
    let e_photon_500nm = H_PLANCK * C_LIGHT / 500e-9;
    let e_collapse_100_to_1 = 99.0 * e_landauer;
    let e_collapse_100_raw = 100.0 * e_landauer;

    // Sec 2.3 Ephaptic coupling ratio
    let eph_low_ratio = 1e-23 / e_landauer;
    let eph_high_ratio = 1e-22 / e_landauer;

    format!(
        "{{\n\
  \"constants_300K\": {{\n\
    \"kB_J_per_K\": {:.12e},\n\
    \"T_K\": {:.1},\n\
    \"kBT_J\": {:.6e},\n\
    \"published_kBT_J\": 4.1e-21,\n\
    \"kBT_ln2_J\": {:.6e},\n\
    \"published_kBT_ln2_J\": 2.87e-21\n\
  }},\n\
  \"trb_M10\": {{\n\
    \"M\": 10,\n\
    \"M_factorial\": {},\n\
    \"log2_M_factorial\": {:.6},\n\
    \"published_bits\": 21.8,\n\
    \"fixed_length_capacity_bits\": {},\n\
    \"E_min_J\": {:.6e},\n\
    \"published_E_min_J\": 6.3e-20,\n\
    \"E_min_aJ\": {:.6},\n\
    \"published_E_min_aJ\": 0.063,\n\
    \"ratio_vs_1e_23_J_signal\": {:.2},\n\
    \"published_ratio\": 6000\n\
  }},\n\
  \"trb_sweep\": [\n{}\n  ],\n\
  \"sec1_2_efficiency_gap\": {{\n\
    \"log2_1e48_bits\": {:.4},\n\
    \"log2_1e100_bits\": {:.4},\n\
    \"published_bits_range\": [160, 332],\n\
    \"E_digital_low_J\": {:.6e},\n\
    \"E_digital_high_J\": {:.6e},\n\
    \"published_E_digital_range_J\": [4.6e-19, 9.5e-19],\n\
    \"landauer_gain_low\": {:.2},\n\
    \"landauer_gain_high\": {:.2},\n\
    \"published_landauer_gain_range\": [160, 330],\n\
    \"cmos_practical_gain_low\": {:.3e},\n\
    \"cmos_practical_gain_high\": {:.3e},\n\
    \"published_cmos_gain_range\": [1.0e5, 1.0e8]\n\
  }},\n\
  \"sec2_3_ephaptic\": {{\n\
    \"ratio_1e_23_to_kBTln2\": {:.6e},\n\
    \"ratio_1e_22_to_kBTln2\": {:.6e},\n\
    \"published_ratio_range\": [3.0e-3, 3.0e-2]\n\
  }},\n\
  \"appendix_B1_protein\": {{\n\
    \"log10_3_pow_100\": {:.6},\n\
    \"published_log10_micro\": 48,\n\
    \"log10_3_pow_100_div_1e6\": {:.6},\n\
    \"published_log10_degeneracy_low\": 42,\n\
    \"dG_5_kcal_per_mol_J\": {:.6e},\n\
    \"dG_15_kcal_per_mol_J\": {:.6e},\n\
    \"published_dG_range_J\": [3.5e-20, 1.0e-19],\n\
    \"E_collapse_D20_binary_J\": {:.6e},\n\
    \"E_collapse_D50_binary_J\": {:.6e}\n\
  }},\n\
  \"appendix_B2_neural\": {{\n\
    \"photon_600nm_J\": {:.6e},\n\
    \"photon_500nm_J\": {:.6e},\n\
    \"published_photon_J_range\": [3.3e-19, 4.0e-19],\n\
    \"photon_600nm_kBT\": {:.3},\n\
    \"photon_500nm_kBT\": {:.3},\n\
    \"published_photon_kBT_range\": [80, 96],\n\
    \"E_collapse_D100_to_D1_exact_99bits_J\": {:.6e},\n\
    \"E_collapse_100bits_J\": {:.6e},\n\
    \"published_E_collapse_J\": 3.0e-19\n\
  }}\n\
}}\n",
        K_B,
        T_ROOM,
        kt,
        e_landauer,
        fact_10,
        log2_fact_10,
        b_cap_10,
        e_min_10,
        e_min_10_aj,
        ratio_m10_vs_sig,
        sweep_rows.join(",\n"),
        bits_48,
        bits_100,
        e_dig_48,
        e_dig_100,
        bits_48,
        bits_100,
        cmos_low,
        cmos_high,
        eph_low_ratio,
        eph_high_ratio,
        log10_3_100,
        log10_3_100_div_1e6,
        dg_5_kcal_j,
        dg_15_kcal_j,
        e_collapse_d20,
        e_collapse_d50,
        e_photon_600nm,
        e_photon_500nm,
        e_photon_600nm / kt,
        e_photon_500nm / kt,
        e_collapse_100_to_1,
        e_collapse_100_raw
    )
}

pub fn run_path_degeneracy() -> String {
    // Sec 4.2 neural-scale worked example
    let tau_c_ms = 100.0_f64;
    let dt_coarse_ms = 20.0_f64;
    let dt_fine_ms = 0.1_f64;
    let r_neural = (tau_c_ms / dt_fine_ms) / (tau_c_ms / dt_coarse_ms); // = 200
    let log10_omega_sec42 = (50.0 / 2.0) * r_neural.log10();

    // Appendix A.1 protein folding (exposing double-counting discrepancy from CHANGELOG.md)
    let prot_res_low = (20.0 / 10.0) * 6.0; // (D_min / kappa_max) * log10(1e6) = 12
    let prot_res_high = (50.0 / 5.0) * 12.0; // (D_max / kappa_min) * log10(1e12) = 120
    let prot_state_low = 48.0 - 6.0; // 42
    let prot_state_high = 100.0 - 6.0; // 94
    let prot_sum_low = prot_res_low + prot_state_low; // 54
    let prot_sum_high = prot_res_high + prot_state_high; // 214

    // Appendix A.2 neural population range (exposing upper-bound discrepancy 230.1 vs 92)
    let neural_a2_low = (50.0 / 5.0) * 200.0_f64.log10(); // 23.0103
    let neural_a2_high_indep = (200.0 / 2.0) * 200.0_f64.log10(); // 230.1030
    let neural_a2_200_over_5 = (200.0 / 5.0) * 200.0_f64.log10(); // 92.0412

    // Table A.1 (tab:omega-sensitivity) full 5x3 grid
    let configs: [(f64, f64, [i64; 3]); 5] = [
        (30.0, 2.0, [25, 34, 40]),
        (50.0, 2.0, [42, 58, 68]),
        (80.0, 2.0, [68, 92, 108]),
        (50.0, 3.0, [28, 38, 45]),
        (50.0, 5.0, [17, 23, 27]),
    ];
    let ratios = [50.0_f64, 200.0, 500.0];
    let mut table_entries = Vec::new();
    for &(d_eff, kappa, pub_row) in &configs {
        for (j, &r) in ratios.iter().enumerate() {
            let exact = (d_eff / kappa) * r.log10();
            let rounded = exact.round() as i64;
            let published = pub_row[j];
            table_entries.push(format!(
                "    {{\"delta_D_eff\": {}, \"kappa\": {}, \"ratio\": {}, \"exact_log10_Omega\": {:.4}, \"rounded_int\": {}, \"published_int\": {}, \"diff_from_rounded\": {}}}",
                d_eff as i64,
                kappa as i64,
                r as i64,
                exact,
                rounded,
                published,
                published - rounded
            ));
        }
    }

    // Check v2.0/figures/generate_figures.py Fig 4 Panel A formulas at D = 100
    let kt_ln2 = K_B * T_ROOM * 2.0_f64.ln();
    let fig4_e_digital_d100 = 100.0 * 10.0_f64.log2() * kt_ln2;
    let fig4_e_continuous_d100 = 100.0 * (100.0_f64.ln() / 2.0_f64.ln()) * kt_ln2;

    format!(
        "{{\n\
  \"sec4_2_neural_example\": {{\n\
    \"tau_c_ms\": {},\n\
    \"dt_coarse_ms\": {},\n\
    \"dt_fine_ms\": {},\n\
    \"refinement_ratio_r\": {},\n\
    \"delta_D_eff\": 50,\n\
    \"kappa\": 2,\n\
    \"exact_log10_Omega\": {:.6},\n\
    \"published_log10_Omega\": 58\n\
  }},\n\
  \"appendix_A1_protein_discrepancy\": {{\n\
    \"resolution_term_range\": [{:.1}, {:.1}],\n\
    \"state_ratio_term_range\": [{:.1}, {:.1}],\n\
    \"printed_equation_sum_range\": [{:.1}, {:.1}],\n\
    \"published_stated_range\": [42.0, 94.0],\n\
    \"note\": \"Published result 42-94 equals state-ratio term alone; resolution term double-counts (confirmed in CHANGELOG.md 2026-06-11).\"\n\
  }},\n\
  \"appendix_A2_neural_discrepancy\": {{\n\
    \"D_eff_range\": [50, 200],\n\
    \"kappa_range\": [2, 5],\n\
    \"ratio_r\": 200,\n\
    \"exact_min_log10_Omega\": {:.4},\n\
    \"exact_max_independent_log10_Omega\": {:.4},\n\
    \"at_D200_kappa5_log10_Omega\": {:.4},\n\
    \"published_range\": [23, 92],\n\
    \"note\": \"Published upper bound 92 corresponds to D/kappa = 40 (200/5 or 80/2), not max independent ratio 200/2 = 100 (which gives 230.10).\"\n\
  }},\n\
  \"table_A1_sensitivity\": [\n{}\n  ],\n\
  \"v2_fig4_script_check_D100\": {{\n\
    \"E_digital_J\": {:.6e},\n\
    \"E_continuous_J\": {:.6e},\n\
    \"ratio_continuous_over_digital\": {:.4},\n\
    \"note\": \"In v2.0/figures/generate_figures.py lines 546-551, both curves are linear in D, and with k=10 vs L/eps=100, E_continuous = 2 * E_digital.\"\n\
  }}\n\
}}\n",
        tau_c_ms,
        dt_coarse_ms,
        dt_fine_ms,
        r_neural,
        log10_omega_sec42,
        prot_res_low,
        prot_res_high,
        prot_state_low,
        prot_state_high,
        prot_sum_low,
        prot_sum_high,
        neural_a2_low,
        neural_a2_high_indep,
        neural_a2_200_over_5,
        table_entries.join(",\n"),
        fig4_e_digital_d100,
        fig4_e_continuous_d100,
        fig4_e_continuous_d100 / fig4_e_digital_d100
    )
}
