//! v0.4.2 soundness and precision regression tests (closes C3, C4, M4).

use sciverify_cfd::{
    openfoam_signed_flux_imbalance, parse_openfoam_flux_pair, verify_cfd_flux_native,
    CfdContractConfig, CfdInput, CfdVerifier,
};
use sciverify_core::{GateReceipt, VerifierGate};
use sciverify_dft::{LammpsContractConfig, LammpsInput, LammpsRegime, LammpsVerifier};
use std::time::Instant;

#[test]
fn v042_fixes_c3_lossless_json_f64_serialization() {
    let rec = GateReceipt::finalize(
        "qchem_orca",
        b"test-orca",
        Instant::now(),
        1,
        vec![],
        vec![],
        vec![
            ("final_energy_eh".to_string(), -74.999373814715),
            ("zero_val".to_string(), 0.0),
        ],
    );
    let json = rec.to_json();
    assert!(
        json.contains("\"final_energy_eh\":-74.999373814715"),
        "JSON truncated IEEE-754 metric: {}",
        json
    );
    assert!(json.contains("\"reward\":1.0"), "Expected reward 1.0: {}", json);
    assert!(json.contains("\"zero_val\":0.0"), "Expected zero_val 0.0: {}", json);
}

#[test]
fn v042_fixes_c4_signed_openfoam_patch_flux_rejects_same_sign_source() {
    let inlet_neg = "# Time\tflux\n0.4\t-0.00050015625\n";
    let outlet_pos = "# Time\tflux\n0.4\t0.00050015625\n";
    let inlet_bad_pos = "# Time\tflux\n0.4\t0.00050015625\n";

    // Raw sign preservation
    let (qi, qo) = parse_openfoam_flux_pair(inlet_neg, outlet_pos, 1).unwrap();
    assert!(qi < 0.0 && qo > 0.0);
    assert_eq!(openfoam_signed_flux_imbalance(qi, qo), 0.0);
    assert_eq!(openfoam_signed_flux_imbalance(5.0e-4, 5.0e-4), 2.0);
    assert!(openfoam_signed_flux_imbalance(1.0e308, 1.0e308) == 2.0);
    assert!(openfoam_signed_flux_imbalance(f64::NAN, 1.0).is_nan());

    // Standalone native Rust .dat verifier: balanced opposite-sign PASS
    let rec_ok = verify_cfd_flux_native(inlet_neg, outlet_pos, 1, None, CfdContractConfig::default());
    assert!(rec_ok.passed, "Opposite-sign balanced flux should pass: {:?}", rec_ok.violations);
    assert!(rec_ok.to_json().contains("\"mass_imbalance_ratio\":0.0"));

    // Same-sign double outflow (+5e-4, +5e-4 = 200% mass source) MUST FAIL
    let rec_bad = verify_cfd_flux_native(inlet_bad_pos, outlet_pos, 1, None, CfdContractConfig::default());
    assert!(!rec_bad.passed, "Same-sign double outflow must fail!");
    assert!(rec_bad.violations.iter().any(|v| v.code == "CFD_MASS_CONSERVATION_BREACH"));
    let imb = rec_bad
        .metrics
        .iter()
        .find(|(k, _)| k == "mass_imbalance_ratio")
        .map(|(_, v)| *v)
        .unwrap();
    assert!((imb - 2.0).abs() < 1e-12, "Expected imbalance 2.0, got {}", imb);

    // Negative unsigned mass_flow_in must also fail
    let rec_neg_mag = CfdVerifier::default().verify(&CfdInput {
        mass_flow_in: Some(-1.0e-3),
        mass_flow_out: Some(1.0e-3),
        ..CfdInput::default()
    });
    assert!(!rec_neg_mag.passed);
    assert!(rec_neg_mag.violations.iter().any(|v| v.code == "CFD_MASS_CONSERVATION_BREACH"));
}

#[test]
fn v042_fixes_m4_lammps_lj_units_temp_ceiling_and_conservation_exemption() {
    // units lj with T* = 1000.0 (extreme blowup in reduced units) MUST FAIL default classical ceiling 100.0
    let lj_blowup = "\
units lj
Step Temp TotEng
0 1.0 -5.0
100 1000.0 -5.0
Loop time of 0.1 on 1 procs
Total wall time: 0:00:01
";
    let r_lj = LammpsVerifier::default().verify(&LammpsInput { log_text: lj_blowup.into() });
    assert!(!r_lj.passed, "units lj T*=1000 must fail!");
    assert!(r_lj.violations.iter().any(|v| v.code == "LAMMPS_TEMPERATURE_BLOWUP"));
    assert!(r_lj.metrics.iter().any(|(k, v)| k == "lammps_units_lj" && *v == 1.0));
    assert!(r_lj.metrics.iter().any(|(k, v)| k == "max_temp_reduced" && *v == 1000.0));

    // AlchemicalFep / CoarseRelax exempt finite energy drift with explicit soft warning
    // while still rejecting NaN, negative temperature, and lost atoms.
    let fep_drift = "\
units real
fix adapt all adapt/fep 10 pair lj/cut/coul/long lambda v_lambda
Step Temp TotEng
0 300.0 -10.0
100 302.0 -30.0
Loop time of 0.1 on 1 procs
Total wall time: 0:00:01
";
    let r_fep = LammpsVerifier::new(LammpsContractConfig::from_regime(LammpsRegime::AlchemicalFep))
        .verify(&LammpsInput { log_text: fep_drift.into() });
    assert!(r_fep.passed, "AlchemicalFep should exempt finite coupling drift: {:?}", r_fep.violations);
    assert!(r_fep.metrics.iter().any(|(k, v)| k == "energy_conservation_checked" && *v == 0.0));
    assert!(r_fep.warnings.iter().any(|w| w.code == "LAMMPS_ENERGY_CONSERVATION_EXEMPT_REGIME"));

    let bad_fep = "\
units real
Step Temp TotEng
0 -15.0 -10.0
100 300.0 -30.0
Loop time of 0.1 on 1 procs
Total wall time: 0:00:01
";
    assert!(
        !LammpsVerifier::new(LammpsContractConfig::from_regime(LammpsRegime::AlchemicalFep))
            .verify(&LammpsInput { log_text: bad_fep.into() })
            .passed
    );
    let bad_coarse = "\
units lj
Step Temp TotEng
0 1.0 NaN
Loop time of 0.1 on 1 procs
Total wall time: 0:00:01
";
    assert!(
        !LammpsVerifier::new(LammpsContractConfig::from_regime(LammpsRegime::CoarseRelax))
            .verify(&LammpsInput { log_text: bad_coarse.into() })
            .passed
    );
}
