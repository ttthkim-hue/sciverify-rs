//! 30-case canonical multi-domain Rust benchmark (10 DFT + 10 CFD + 10 ML/Parity).
//! Outputs exact per-domain detection rate, false-positive rate, and microsecond latency JSON.

use sciverify_cfd::{CfdInput, CfdVerifier, ThreeGridGci};
use sciverify_core::{sha256::sha256_hex, VerifierGate};
use sciverify_dft::{DftInput, DftVerifier};
use sciverify_ml::{MlParityInput, MlParityVerifier};
use std::time::Instant;

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((p * (sorted.len() as f64)).ceil() as usize).saturating_sub(1);
    sorted[idx.min(sorted.len() - 1)]
}

#[test]
fn run_30case_rust_release_benchmark() {
    let dft_v = DftVerifier::default();
    let cfd_v = CfdVerifier::default();
    let ml_v = MlParityVerifier::default();

    // 10 DFT cases (5 valid, 5 silent exit-code-0 failures)
    let dft_cases: Vec<(bool, DftInput)> = vec![
        (true, DftInput {
            pw_out_text: "Program PWSCF v.7.3\nestimated scf accuracy < 1.2E-09 Ry\nconvergence has been achieved in 18 iterations\n!    total energy = -154.321845 Ry\nTotal force = 0.00042 Ry/au\nJOB DONE.\n".into(),
            ecut_sweep: vec![(40.0, -154.301), (50.0, -154.3205), (60.0, -154.3218)],
        }),
        (true, DftInput {
            pw_out_text: "Program PWSCF v.7.3\nestimated scf accuracy < 8.5E-10 Ry\nconvergence has been achieved in 15 iterations\n!    total energy = -218.774120 Ry\nTotal force = 0.00018 Ry/au\nJOB DONE.\n".into(),
            ecut_sweep: vec![(50.0, -218.740), (60.0, -218.7731), (70.0, -218.7741)],
        }),
        (true, DftInput {
            pw_out_text: "Program PWSCF v.7.3\nestimated scf accuracy < 3.1E-09 Ry\nconvergence has been achieved in 21 iterations\n!    total energy = -96.112004 Ry\nTotal force = 0.00081 Ry/au\nJOB DONE.\n".into(),
            ecut_sweep: vec![(40.0, -96.090), (50.0, -96.1112), (55.0, -96.1120)],
        }),
        (true, DftInput {
            pw_out_text: "Program PWSCF v.7.3\nestimated scf accuracy < 6.0E-10 Ry\nconvergence has been achieved in 12 iterations\n!    total energy = -312.509881 Ry\nTotal force = 0.00025 Ry/au\nJOB DONE.\n".into(),
            ecut_sweep: vec![(60.0, -312.480), (70.0, -312.5089), (80.0, -312.5099)],
        }),
        (true, DftInput {
            pw_out_text: "Program PWSCF v.7.3\nestimated scf accuracy < 2.2E-09 Ry\nconvergence has been achieved in 19 iterations\n!    total energy = -129.883412 Ry\nTotal force = 0.00063 Ry/au\nJOB DONE.\n".into(),
            ecut_sweep: vec![(45.0, -129.851), (55.0, -129.8825), (65.0, -129.8834)],
        }),
        (false, DftInput {
            pw_out_text: "Program PWSCF v.7.3\nconvergence NOT achieved after 100 iterations: stopping\ntotal energy = -154.210412 Ry\nTotal force = 0.00051 Ry/au\nJOB DONE.\n".into(),
            ecut_sweep: vec![(50.0, -154.20), (60.0, -154.21)],
        }),
        (false, DftInput {
            pw_out_text: "Program PWSCF v.7.3\nBFGS Geometry Optimization\nestimated scf accuracy < 1.0E-08 Ry\nconvergence has been achieved in 22 iterations\n!    total energy = -218.701120 Ry\nTotal force = 0.08420 Ry/au\nJOB DONE.\n".into(),
            ecut_sweep: vec![(50.0, -218.700), (60.0, -218.7011)],
        }),
        (false, DftInput {
            pw_out_text: "Program PWSCF v.7.3\nestimated scf accuracy < 2.0E-08 Ry\nconvergence has been achieved in 15 iterations\n!    total energy = -96.012004 Ry\nTotal force = 0.00041 Ry/au\nJOB DONE.\n".into(),
            ecut_sweep: vec![(30.0, -95.850), (40.0, -95.960), (50.0, -96.012)],
        }),
        (false, DftInput {
            pw_out_text: "Program PWSCF v.7.3\nestimated scf accuracy < 4.5E-03 Ry\nconvergence has been achieved in 99 iterations\n!    total energy = -312.501000 Ry\nTotal force = 0.00031 Ry/au\nJOB DONE.\n".into(),
            ecut_sweep: vec![(60.0, -312.500), (70.0, -312.501)],
        }),
        (false, DftInput {
            pw_out_text: "Program PWSCF v.7.3\nestimated scf accuracy < 1.0E-08 Ry\nconvergence has been achieved in 16 iterations\ntotal energy = -129.880000 Ry\nTotal force = 0.00022 Ry/au\nJOB DONE.\n".into(),
            ecut_sweep: vec![(55.0, -129.879), (65.0, -129.880)],
        }),
    ];

    // 10 CFD cases (5 valid, 5 silent exit-code-0 failures)
    let cfd_cases: Vec<(bool, CfdInput)> = vec![
        (true, CfdInput { max_non_orthogonality_deg: 41.2, max_skewness: 1.35, max_aspect_ratio: 18.4, negative_volume_cells: 0, final_residual: 1.4e-5, mass_flow_in: Some(0.012500), mass_flow_out: Some(0.012496), three_grid_gci: Some(ThreeGridGci { coarse: 10.42, medium: 10.18, fine: 10.12, refinement_ratio_r: 2.0 }), ..CfdInput::default() }),
        (true, CfdInput { max_non_orthogonality_deg: 52.8, max_skewness: 2.10, max_aspect_ratio: 24.0, negative_volume_cells: 0, final_residual: 3.2e-5, mass_flow_in: Some(0.025000), mass_flow_out: Some(0.025005), three_grid_gci: Some(ThreeGridGci { coarse: 22.80, medium: 22.30, fine: 22.18, refinement_ratio_r: 2.0 }), ..CfdInput::default() }),
        (true, CfdInput { max_non_orthogonality_deg: 38.0, max_skewness: 0.95, max_aspect_ratio: 12.1, negative_volume_cells: 0, final_residual: 8.5e-6, mass_flow_in: Some(0.008000), mass_flow_out: Some(0.007998), three_grid_gci: Some(ThreeGridGci { coarse: 5.16, medium: 5.04, fine: 5.01, refinement_ratio_r: 2.0 }), ..CfdInput::default() }),
        (true, CfdInput { max_non_orthogonality_deg: 59.4, max_skewness: 2.85, max_aspect_ratio: 31.2, negative_volume_cells: 0, final_residual: 6.1e-5, mass_flow_in: Some(0.050000), mass_flow_out: Some(0.049982), three_grid_gci: Some(ThreeGridGci { coarse: 41.20, medium: 40.30, fine: 40.08, refinement_ratio_r: 2.0 }), ..CfdInput::default() }),
        (true, CfdInput { max_non_orthogonality_deg: 46.7, max_skewness: 1.72, max_aspect_ratio: 22.5, negative_volume_cells: 0, final_residual: 2.1e-5, mass_flow_in: Some(0.015000), mass_flow_out: Some(0.015003), three_grid_gci: Some(ThreeGridGci { coarse: 14.65, medium: 14.32, fine: 14.24, refinement_ratio_r: 2.0 }), ..CfdInput::default() }),
        (false, CfdInput { max_non_orthogonality_deg: 78.4, max_skewness: 1.80, max_aspect_ratio: 20.0, negative_volume_cells: 0, final_residual: 2.0e-5, mass_flow_in: Some(0.0125), mass_flow_out: Some(0.0125), three_grid_gci: Some(ThreeGridGci { coarse: 10.4, medium: 10.18, fine: 10.12, refinement_ratio_r: 2.0 }), ..CfdInput::default() }),
        (false, CfdInput { max_non_orthogonality_deg: 45.0, max_skewness: 2.10, max_aspect_ratio: 19.0, negative_volume_cells: 3, final_residual: 4.0e-5, mass_flow_in: Some(0.0250), mass_flow_out: Some(0.02499), three_grid_gci: Some(ThreeGridGci { coarse: 22.8, medium: 22.3, fine: 22.18, refinement_ratio_r: 2.0 }), ..CfdInput::default() }),
        (false, CfdInput { max_non_orthogonality_deg: 48.0, max_skewness: 1.90, max_aspect_ratio: 21.0, negative_volume_cells: 0, final_residual: 4.2e-3, mass_flow_in: Some(0.0100), mass_flow_out: Some(0.0100), three_grid_gci: Some(ThreeGridGci { coarse: 5.16, medium: 5.04, fine: 5.01, refinement_ratio_r: 2.0 }), ..CfdInput::default() }),
        (false, CfdInput { max_non_orthogonality_deg: 42.0, max_skewness: 1.40, max_aspect_ratio: 15.0, negative_volume_cells: 0, final_residual: 1.5e-5, mass_flow_in: Some(0.0500), mass_flow_out: Some(0.0468), three_grid_gci: Some(ThreeGridGci { coarse: 41.2, medium: 40.3, fine: 40.08, refinement_ratio_r: 2.0 }), ..CfdInput::default() }),
        (false, CfdInput { max_non_orthogonality_deg: 49.0, max_skewness: 1.60, max_aspect_ratio: 18.0, negative_volume_cells: 0, final_residual: 1.8e-5, mass_flow_in: Some(0.0150), mass_flow_out: Some(0.0150), three_grid_gci: Some(ThreeGridGci { coarse: 18.5, medium: 15.9, fine: 14.2, refinement_ratio_r: 2.0 }), ..CfdInput::default() }),
    ];

    // 10 ML/Parity cases (5 valid, 5 silent exit-code-0 failures)
    let mk_ml = |tr: &[&str], va: &[&str], preds: Vec<f64>, am: f64, tm: f64, pm: f64, hash_ok: bool| {
        let payload = format!("{{\"metric\":{:.4},\"n\":{}}}", am, preds.len()).into_bytes();
        let digest = if hash_ok { sha256_hex(&payload) } else { "0".repeat(64) };
        MlParityInput {
            train_groups: tr.iter().map(|s| s.to_string()).collect(),
            val_groups: va.iter().map(|s| s.to_string()).collect(),
            predictions: preds,
            artifact_metric: am,
            table_metric: tm,
            prose_metric: pm,
            artifact_payload: payload,
            declared_sha256: Some(digest),
        }
    };
    let ml_cases: Vec<(bool, MlParityInput)> = vec![
        (true, mk_ml(&["G1", "G2", "G3"], &["G4", "G5"], vec![0.12, 0.45, 0.89], 0.8742, 0.8742, 0.8742, true)),
        (true, mk_ml(&["S1", "S2"], &["S3", "S4"], vec![1.02, 2.31, 0.77], 0.9125, 0.9125, 0.9125, true)),
        (true, mk_ml(&["M1", "M2", "M3"], &["M4"], vec![0.33, 0.51, 0.62], 0.0148, 0.0148, 0.0148, true)),
        (true, mk_ml(&["A1", "A2"], &["A3"], vec![0.44, 0.68, 0.91], 0.7610, 0.7610, 0.7610, true)),
        (true, mk_ml(&["C1", "C2", "C3"], &["C4", "C5"], vec![0.19, 0.28, 0.55], 0.9431, 0.9431, 0.9431, true)),
        (false, mk_ml(&["G1", "G2", "G3"], &["G3", "G4"], vec![0.12, 0.45, 0.89], 0.8742, 0.8742, 0.8742, true)),
        (false, mk_ml(&["S1", "S2"], &["S3", "S4"], vec![1.02, f64::NAN, 0.77], 0.9125, 0.9125, 0.9125, true)),
        (false, mk_ml(&["M1", "M2", "M3"], &["M4"], vec![0.33, 0.51, 0.62], 0.0148, 0.0141, 0.0148, true)),
        (false, mk_ml(&["A1", "A2"], &["A3"], vec![0.44, 0.68, 0.91], 0.7610, 0.7610, 0.7810, true)),
        (false, mk_ml(&["C1", "C2", "C3"], &["C4", "C5"], vec![0.19, 0.28, 0.55], 0.9431, 0.9431, 0.9431, false)),
    ];

    const REPEATS: usize = 1000;

    let mut dft_us = Vec::new();
    let mut dft_tp = 0usize;
    let mut dft_fp = 0usize;
    for (gt, inp) in &dft_cases {
        let t0 = Instant::now();
        let mut passed = false;
        for _ in 0..REPEATS {
            passed = dft_v.verify(inp).passed;
        }
        let us = (t0.elapsed().as_secs_f64() * 1e6) / (REPEATS as f64);
        dft_us.push(us);
        if !gt && !passed { dft_tp += 1; }
        if *gt && !passed { dft_fp += 1; }
        assert_eq!(passed, *gt);
    }

    let mut cfd_us = Vec::new();
    let mut cfd_tp = 0usize;
    let mut cfd_fp = 0usize;
    for (gt, inp) in &cfd_cases {
        let t0 = Instant::now();
        let mut passed = false;
        for _ in 0..REPEATS {
            passed = cfd_v.verify(inp).passed;
        }
        let us = (t0.elapsed().as_secs_f64() * 1e6) / (REPEATS as f64);
        cfd_us.push(us);
        if !gt && !passed { cfd_tp += 1; }
        if *gt && !passed { cfd_fp += 1; }
        assert_eq!(passed, *gt);
    }

    let mut ml_us = Vec::new();
    let mut ml_tp = 0usize;
    let mut ml_fp = 0usize;
    for (gt, inp) in &ml_cases {
        let t0 = Instant::now();
        let mut passed = false;
        for _ in 0..REPEATS {
            passed = ml_v.verify(inp).passed;
        }
        let us = (t0.elapsed().as_secs_f64() * 1e6) / (REPEATS as f64);
        ml_us.push(us);
        if !gt && !passed { ml_tp += 1; }
        if *gt && !passed { ml_fp += 1; }
        assert_eq!(passed, *gt);
    }

    let mean = |xs: &[f64]| xs.iter().sum::<f64>() / (xs.len() as f64);
    let mut all_us = Vec::new();
    all_us.extend_from_slice(&dft_us);
    all_us.extend_from_slice(&cfd_us);
    all_us.extend_from_slice(&ml_us);
    all_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    dft_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    cfd_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    ml_us.sort_by(|a, b| a.partial_cmp(b).unwrap());

    println!(
        "BENCH30_JSON:{{\"total_cases\":30,\"repeats_per_case\":{},\"total_checks\":{},\"overall_detection_pct\":{:.1},\"overall_fp_pct\":{:.1},\"overall_mean_us\":{:.3},\"overall_p95_us\":{:.3},\"overall_max_us\":{:.3},\"dft\":{{\"caught\":{},\"fp\":{},\"mean_us\":{:.3},\"p95_us\":{:.3}}},\"cfd\":{{\"caught\":{},\"fp\":{},\"mean_us\":{:.3},\"p95_us\":{:.3}}},\"ml\":{{\"caught\":{},\"fp\":{},\"mean_us\":{:.3},\"p95_us\":{:.3}}}}}",
        REPEATS,
        30 * REPEATS,
        100.0 * ((dft_tp + cfd_tp + ml_tp) as f64) / 15.0,
        100.0 * ((dft_fp + cfd_fp + ml_fp) as f64) / 15.0,
        mean(&all_us),
        percentile(&all_us, 0.95),
        *all_us.last().unwrap(),
        dft_tp, dft_fp, mean(&dft_us), percentile(&dft_us, 0.95),
        cfd_tp, cfd_fp, mean(&cfd_us), percentile(&cfd_us, 0.95),
        ml_tp, ml_fp, mean(&ml_us), percentile(&ml_us, 0.95),
    );
}
