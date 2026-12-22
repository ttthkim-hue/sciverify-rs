//! Formal-verification-guided adversarial soundness regression suite (v0.4.0).
//! Proves that ALL 10 silent soundness holes empirically reproduced on v0.3.1
//! are strictly rejected (`passed == false`, `reward == 0.0`) in v0.4.0.

use sciverify_cfd::{CfdContractConfig, CfdInput, CfdVerifier, ThreeGridGci};
use sciverify_core::{has_non_finite_token, hypot3, nan_safe_max, nan_safe_min, VerifierGate};
use sciverify_dft::{
    DftContractConfig, DftInput, DftVerifier, LammpsContractConfig, LammpsInput, LammpsVerifier,
    OrcaContractConfig, OrcaInput, OrcaVerifier, VaspContractConfig, VaspInput, VaspVerifier,
};
use sciverify_ml::{MlContractConfig, MlParityInput, MlParityVerifier};

#[test]
fn v040_fixes_bug01_glibc_and_msvc_non_finite_tokens() {
    for bad in [
        "Final residual = -nan",
        "Final residual = +nan",
        "Final residual = -NAN",
        "Temp = -nan(ind)",
        "Energy = 1.#QNAN",
        "Force = -1.#IND",
        "Pressure = 1.#INF",
        "Grad = NaNQ",
        "Grad = NaNS",
    ] {
        assert!(has_non_finite_token(bad), "v0.4.0 must catch non-finite token: {}", bad);
    }
    // Preserve zero false positives on chemistry, headers, & ORCA 6.0 SHARK verbose diag lines
    for ok in [
        "NaNO3",
        "NaN3",
        "Inflection",
        "Information",
        "****ORCA TERMINATED NORMALLY****",
        "        P|s>                     ...   -nan",
    ] {
        assert!(!has_non_finite_token(ok), "Unexpected false positive on: {}", ok);
    }
}

#[test]
fn v040_fixes_bug02_and_bug09_cfd_gci_nan_inf_and_extreme_finite() {
    let v = CfdVerifier::default();
    for bad_r in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1.0, 0.5, -2.0] {
        let rec = v.verify(&CfdInput {
            three_grid_gci: Some(ThreeGridGci {
                coarse: 10.0,
                medium: 10.0,
                fine: 10.0,
                refinement_ratio_r: bad_r,
            }),
            ..CfdInput::default()
        });
        assert!(!rec.passed && rec.reward == 0.0, "Must reject GCI r={:?}", bad_r);
    }
    // Extreme finite values that caused 0.0 * Inf -> NaN multiplication in v0.3.1
    let rec_ext = v.verify(&CfdInput {
        three_grid_gci: Some(ThreeGridGci {
            coarse: -1.0e308,
            medium: 1.0e308,
            fine: 1.0e308,
            refinement_ratio_r: 2.0,
        }),
        ..CfdInput::default()
    });
    assert!(!rec_ext.passed && rec_ext.reward == 0.0);
}

#[test]
fn v040_fixes_bug03_cfd_negative_metrics_and_microflow_loss() {
    let v = CfdVerifier::default();
    let rec = v.verify(&CfdInput {
        max_non_orthogonality_deg: -45.0,
        max_skewness: -3.5,
        max_aspect_ratio: 0.5,
        final_residual: -1.0,
        courant_max: Some(-5.0),
        continuity_err: Some(-0.5),
        mass_flow_in: Some(1.0e-15),
        mass_flow_out: Some(0.0), // 100% microfluidic mass loss!
        ..CfdInput::default()
    });
    assert!(!rec.passed);
    assert!(rec.violations.len() >= 7);
}

#[test]
fn v040_fixes_bug04_and_bug06_nan_config_fail_closed() {
    let cfd_bad = CfdVerifier::new(CfdContractConfig {
        max_non_orthogonality_deg: f64::NAN,
        ..CfdContractConfig::default()
    });
    assert!(!cfd_bad.verify(&CfdInput::default()).passed);

    let ml_bad = MlParityVerifier::new(MlContractConfig {
        parity_abs_tol: f64::NAN,
        require_non_empty_preds: true,
    });
    let rec_ml = ml_bad.verify(&MlParityInput {
        train_groups: vec!["G1".into()],
        val_groups: vec!["G2".into()],
        predictions: vec![0.5],
        artifact_metric: 0.5,
        table_metric: 0.5,
        prose_metric: 0.5,
        artifact_payload: b"ok".to_vec(),
        declared_sha256: None,
    });
    assert!(!rec_ml.passed);

    let dft_bad = DftVerifier::new(DftContractConfig {
        max_scf_accuracy_ry: f64::NAN,
        ..DftContractConfig::default()
    });
    let ok_qe = "convergence has been achieved in 5 iterations\n! total energy = -10.0 Ry\nestimated scf accuracy < 1e-8 Ry\nJOB DONE.\n";
    assert!(!dft_bad.verify(&DftInput { pw_out_text: ok_qe.into(), ecut_sweep: vec![] }).passed);

    let vasp_bad = VaspVerifier::new(VaspContractConfig {
        max_force_ev_a: f64::NAN,
        ..VaspContractConfig::default()
    });
    assert!(!vasp_bad.verify(&VaspInput { outcar_text: String::new() }).passed);

    let orca_bad = OrcaVerifier::new(OrcaContractConfig {
        min_freq_cm1: f64::NAN,
        ..OrcaContractConfig::default()
    });
    assert!(!orca_bad.verify(&OrcaInput { orca_out_text: String::new() }).passed);

    let lmp_bad = LammpsVerifier::new(LammpsContractConfig {
        max_temp_k: f64::NAN,
        ..LammpsContractConfig::default()
    });
    assert!(!lmp_bad.verify(&LammpsInput { log_text: String::new() }).passed);
}

#[test]
fn v040_fixes_bug05_ml_triangle_closed_three_way_parity() {
    let v = MlParityVerifier::new(MlContractConfig {
        parity_abs_tol: 1.0e-6,
        require_non_empty_preds: true,
    });
    let rec = v.verify(&MlParityInput {
        train_groups: vec!["G1".into()],
        val_groups: vec!["G2".into()],
        predictions: vec![0.5],
        artifact_metric: 0.8000000,
        table_metric: 0.8000009,
        prose_metric: 0.8000018,
        artifact_payload: b"ok".to_vec(),
        declared_sha256: None,
    });
    assert!(!rec.passed && rec.reward == 0.0);
    assert!(rec.violations.iter().any(|x| x.code == "PARITY_ARTIFACT_PROSE_DRIFT"));
}

#[test]
fn v040_fixes_bug07_dft_negative_metrics_and_duplicate_ecut() {
    let qe_log = "\
     convergence has been achieved in   5 iterations
!    total energy              =    -100.123456 Ry
     estimated scf accuracy    <      -0.500000 Ry
     BFGS Geometry Optimization
     Total force =    -0.990000
     JOB DONE.
";
    let rec = DftVerifier::default().verify(&DftInput {
        pw_out_text: qe_log.to_string(),
        ecut_sweep: vec![(60.0, -100.123456), (60.0, -100.123456)],
    });
    assert!(!rec.passed);
    assert!(rec.violations.iter().any(|x| x.code == "DFT_SCF_ACCURACY_EXCEEDED"));
    assert!(rec.violations.iter().any(|x| x.code == "DFT_RESIDUAL_FORCE_EXCEEDED"));
    assert!(rec.violations.iter().any(|x| x.code == "DFT_ECUT_SWEEP_NON_MONOTONIC"));
}

#[test]
fn v040_fixes_bug08_lammps_negative_kelvin_temperature() {
    let log = "\
Step Temp TotEng
0 -500.0 -100.0
100 -300.0 -100.0
Loop time of 0.1 on 1 procs
Total wall time: 0:00:01
";
    let rec = LammpsVerifier::default().verify(&LammpsInput { log_text: log.to_string() });
    assert!(!rec.passed);
    assert!(rec.violations.iter().any(|x| x.code == "LAMMPS_INVALID_TEMPERATURE"));
}

#[test]
fn v040_fixes_bug10_nan_safe_reducers_and_hypot3_overflow() {
    assert!(nan_safe_max(0.0, f64::NAN).is_nan());
    assert!(nan_safe_max(f64::NAN, 10.0).is_nan());
    assert!(nan_safe_min(f64::INFINITY, f64::NAN).is_nan());
    // Classic f64 square-sum overflow at 1e200: naive sqrt(x^2+y^2+z^2) == Inf, hypot3 stays finite!
    let h = hypot3(1.0e200, 1.0e200, 1.0e200);
    assert!(h.is_finite() && (h / 1.0e200 - 3.0_f64.sqrt()).abs() < 1e-12);
}
