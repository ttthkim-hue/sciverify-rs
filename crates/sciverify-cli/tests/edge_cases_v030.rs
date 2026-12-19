//! Comprehensive v0.3.0 physics edge-case, adversarial O(N) streaming,
//! domain-name parity, and RFC 8259 JSON verification suite.

use sciverify_cfd::{
    parse_openfoam_checkmesh, parse_openfoam_solver_log, CfdContractConfig, CfdInput, CfdVerifier,
    ThreeGridGci,
};
use sciverify_core::json::parse_json;
use sciverify_core::{has_non_finite_token, sha256::sha256_hex, VerifierGate};
use sciverify_dft::{
    DftInput, DftVerifier, LammpsContractConfig, LammpsEnsemble, LammpsInput, LammpsVerifier,
    OrcaInput, OrcaVerifier, VaspContractConfig, VaspInput, VaspVerifier,
};
use sciverify_ml::{MlParityInput, MlParityVerifier};
use std::time::Instant;

#[test]
fn unified_domain_names_match_canonical_taxonomy() {
    assert_eq!(DftVerifier::default().domain_name(), "dft_pwscf");
    assert_eq!(VaspVerifier::default().domain_name(), "dft_vasp");
    assert_eq!(OrcaVerifier::default().domain_name(), "qchem_orca");
    assert_eq!(LammpsVerifier::default().domain_name(), "md_lammps");
    assert_eq!(CfdVerifier::default().domain_name(), "cfd_openfoam");
    assert_eq!(MlParityVerifier::default().domain_name(), "ml_parity");
}

#[test]
fn non_finite_guard_chemical_formulas_vs_true_overflows() {
    for clean in [
        "NaNO3",
        "NaN3",
        "Inflection point reached",
        "Information: grid initialized",
        "formula=NaNO3;status=ok",
        "****ORCA TERMINATED NORMALLY****",
        "***",
    ] {
        assert!(!has_non_finite_token(clean), "False positive on '{}'", clean);
    }
    for bad in [
        "energy = NaN",
        "energy=NaN",
        "force: -Inf",
        "residual = +Infinity",
        "total energy = ****** Ry",
        "val[0]=nan",
    ] {
        assert!(has_non_finite_token(bad), "Missed non-finite token in '{}'", bad);
    }
}

#[test]
fn qe_fortran_d_exponent_and_fatal_routine_error() {
    let ok = "estimated scf accuracy < 2.5D-08 Ry\nconvergence has been achieved in 11 iterations\n! total energy = -42.1234 Ry\nTotal force = 0.0001 Ry/au\nJOB DONE.\n";
    let rec = DftVerifier::default().verify(&DftInput {
        pw_out_text: ok.into(),
        ecut_sweep: vec![],
    });
    assert!(rec.passed);

    let crash = format!("{}\nError in routine cdiaghg (12):\nS matrix not positive definite\n", ok);
    let rec_c = DftVerifier::default().verify(&DftInput {
        pw_out_text: crash,
        ecut_sweep: vec![],
    });
    assert!(!rec_c.passed);
    assert!(rec_c.violations.iter().any(|v| v.code == "DFT_FATAL_SOLVER_ERROR"));
}

#[test]
fn vasp_multi_step_force_update_and_zbrent_fatal() {
    // Step 1 had high force (0.45 eV/A), Step 2 relaxed to 0.008 eV/A -> must PASS
    let relaxed = "\
Iteration      1(  10)
aborting loop because EDIFF is reached
free  energy   TOTEN  = -50.100000 eV
POSITION                                       TOTAL-FORCE (eV/Angst)
-----------------------------------------------------------------------------------
  0.00000  0.00000  0.00000    0.450000    0.000000    0.000000
Iteration      2(   8)
aborting loop because EDIFF is reached
free  energy   TOTEN  = -50.420000 eV
POSITION                                       TOTAL-FORCE (eV/Angst)
-----------------------------------------------------------------------------------
  0.00000  0.00000  0.00000    0.006000    0.005000    0.000000
reached required accuracy - stopping structural energy minimisation
General timing and accounting informations for this job:
";
    let v = VaspVerifier::new(VaspContractConfig {
        require_ionic_convergence: true,
        ..VaspContractConfig::default()
    });
    let r = v.verify(&VaspInput { outcar_text: relaxed.into() });
    assert!(r.passed, "Final relaxed VASP step must pass: {:?}", r.violations);

    let zbrent = format!("{}\nZBRENT: fatal error in bracketing\n", relaxed);
    let rz = v.verify(&VaspInput { outcar_text: zbrent });
    assert!(!rz.passed);
    assert!(rz.violations.iter().any(|x| x.code == "VASP_SCF_NOT_CONVERGED"));
}

#[test]
fn vasp_intermediate_nelm_retry_recovery_warns_not_fails() {
    let recovered = "\
NELM = 60
Iteration      1(   1)
Iteration      1(  60)
free  energy   TOTEN  = -49.10 eV
Iteration      2(   1)
Iteration      2(  14)
aborting loop because EDIFF is reached
free  energy   TOTEN  = -50.20 eV
POSITION                                       TOTAL-FORCE (eV/Angst)
----
  0.0 0.0 0.0   0.002 0.001 0.000
Voluntary context switches: 42
";
    let rec = VaspVerifier::default().verify(&VaspInput { outcar_text: recovered.into() });
    assert!(rec.passed, "Recovered final ionic step should pass: {:?}", rec.violations);
    assert!(rec.warnings.iter().any(|w| w.code == "VASP_INTERMEDIATE_SCF_RETRY"));
}

#[test]
fn orca_multiblock_freq_and_error_termination() {
    let err_term = "SCF CONVERGED AFTER 10 CYCLES\nFINAL SINGLE POINT ENERGY -76.3\nORCA finished by error termination in SCF\n";
    let r = OrcaVerifier::default().verify(&OrcaInput { orca_out_text: err_term.into() });
    assert!(!r.passed);
    assert!(r.violations.iter().any(|v| v.code == "ORCA_INCOMPLETE_RUN"));

    // Intermediate SCF retry in geometry opt followed by final SCF & opt convergence
    let opt_recov = "Geometry Optimization Run\nSCF NOT CONVERGED\nSCF CONVERGED AFTER 18 CYCLES\nTHE OPTIMIZATION HAS CONVERGED\nFINAL SINGLE POINT ENERGY -76.432\nORCA TERMINATED NORMALLY\n";
    let ro = OrcaVerifier::default().verify(&OrcaInput { orca_out_text: opt_recov.into() });
    assert!(ro.passed, "Recovered ORCA opt should pass: {:?}", ro.violations);
    assert!(ro.warnings.iter().any(|w| w.code == "ORCA_INTERMEDIATE_SCF_RETRY"));
}

#[test]
fn lammps_explicit_nve_vs_nvt_and_out_of_range_atoms() {
    let oora = "Step Temp TotEng\n0 300.0 -1000.0\n10 350.0 -990.0\nERROR on proc 0: Out of range atoms - cannot compute PPPM\nTotal wall time: 0:00:01\n";
    let r = LammpsVerifier::default().verify(&LammpsInput { log_text: oora.into() });
    assert!(!r.passed);
    assert!(r.violations.iter().any(|v| v.code == "LAMMPS_INCOMPLETE_OR_LOST_ATOMS"));

    // Explicit NVE enforces strict 5% drift even on a ramp
    let ramp = "Step Temp TotEng\n0 100.0 -1200.0\n250 280.0 -1020.0\n500 298.0 -1002.0\n750 301.0 -1000.5\n1000 299.5 -1001.0\nLoop time of 1.0 on 1 procs\nTotal wall time: 0:00:01\n";
    let rnve = LammpsVerifier::new(LammpsContractConfig {
        ensemble: LammpsEnsemble::Nve,
        ..LammpsContractConfig::default()
    })
    .verify(&LammpsInput { log_text: ramp.into() });
    assert!(!rnve.passed);
    assert!(rnve.violations.iter().any(|v| v.code == "LAMMPS_ENERGY_DRIFT_EXCEEDED"));
}

#[test]
fn openfoam_industrial_non_ortho_profile_and_negative_min_volume() {
    let mesh = "Mesh non-orthogonality Max: 68.2 average: 14.0\nMax skewness = 1.9 OK.\nMax aspect ratio = 15.0 OK.\nMesh OK.\n";
    let inp = CfdVerifier::input_from_logs(Some(mesh), None, 1e-5);
    assert!(!CfdVerifier::default().verify(&inp).passed);

    let industrial = CfdVerifier::new(CfdContractConfig {
        max_non_orthogonality_deg: 70.0,
        ..CfdContractConfig::default()
    });
    assert!(industrial.verify(&inp).passed);

    let inv = "Min volume = -1.2e-09. Max volume = 1.0e-05.\n";
    let (_, _, _, nv) = parse_openfoam_checkmesh(inv);
    assert_eq!(nv, 1);
}

#[test]
fn openfoam_solver_fatal_and_non_monotonic_gci() {
    let fatal = "Time = 0.01\nSolving for Ux, Initial residual = 0.1, Final residual = 1e-6, No Iterations 5\nFOAM FATAL ERROR: matrix singular\n";
    let sm = parse_openfoam_solver_log(fatal);
    assert!(sm.saw_fatal_error);
    assert!(!sm.saw_end_marker);

    let inp = CfdInput {
        three_grid_gci: Some(ThreeGridGci {
            coarse: 10.0,
            medium: 11.0,
            fine: 10.5,
            refinement_ratio_r: 2.0,
        }),
        ..CfdInput::default()
    };
    let rec = CfdVerifier::default().verify(&inp);
    assert!(!rec.passed);
    assert!(rec.violations.iter().any(|v| v.code == "CFD_GCI_NON_MONOTONIC"));
}

#[test]
fn ml_empty_predictions_and_sha256_case_insensitive_hex() {
    let payload = b"artifact-bytes".to_vec();
    let upper_hex = sha256_hex(&payload).to_ascii_uppercase();
    let rec_ok = MlParityVerifier::default().verify(&MlParityInput {
        train_groups: vec!["A".into()],
        val_groups: vec!["B".into()],
        predictions: vec![0.5],
        artifact_metric: 0.9,
        table_metric: 0.9,
        prose_metric: 0.9,
        artifact_payload: payload.clone(),
        declared_sha256: Some(upper_hex),
    });
    assert!(rec_ok.passed);

    let rec_empty = MlParityVerifier::default().verify(&MlParityInput {
        train_groups: vec!["A".into()],
        val_groups: vec!["B".into()],
        predictions: vec![],
        artifact_metric: 0.9,
        table_metric: 0.9,
        prose_metric: 0.9,
        artifact_payload: payload,
        declared_sha256: None,
    });
    assert!(!rec_empty.passed);
    assert!(rec_empty.violations.iter().any(|v| v.code == "ML_EMPTY_PREDICTIONS"));
}

#[test]
fn json_parser_rejects_malformed_and_handles_surrogates() {
    assert!(parse_json("{unquoted: 1}").is_err());
    assert!(parse_json(r#"{"a": 1} trailing"#).is_err());
    let ok = parse_json(r#"{"sym":"\u03B5","pair":"\uD83D\uDE80"}"#).unwrap();
    assert_eq!(ok.get_str("sym"), Some("ε"));
    assert_eq!(ok.get_str("pair"), Some("🚀"));
}

#[test]
fn adversarial_malformed_line_linear_time_guard() {
    // Pathological repeated tokens that trigger catastrophic backtracking in naive regexes
    let hostile_line = format!(
        "estimated scf accuracy {} < 1.0e-09 Ry\n",
        "a".repeat(250_000)
    );
    let log = format!(
        "Program PWSCF v.7.6\n{}convergence has been achieved in 10 iterations\n! total energy = -100.0 Ry\nTotal force = 0.0001 Ry/au\nJOB DONE.\n",
        hostile_line
    );
    let t0 = Instant::now();
    let rec = DftVerifier::default().verify(&DftInput {
        pw_out_text: log,
        ecut_sweep: vec![],
    });
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert!(elapsed_ms < 250.0, "Non-linear slowdown detected: {:.2} ms", elapsed_ms);
    assert!(!rec.artifact_sha256.is_empty());
}

#[test]
fn real_solver_header_false_positive_guards() {
    // 1. ORCA decorative asterisk dividers must NOT trigger non-finite overflow
    assert!(!has_non_finite_token("************************************************************"));
    // 2. VASP static-run Nose-frequenzy header must NOT trigger non-finite overflow
    assert!(!has_non_finite_token(
        "estimated Nose-frequenzy (Omega)   =  0.10E-29 period in steps =****** mass=  -0.186E-27a."
    ));
    // 3. True inline Fortran overflow mask MUST trigger
    assert!(has_non_finite_token("! total energy = ****** Ry"));

    // 4. OpenFOAM 14 sigFpe startup banner and PISO intermediate corrector must NOT false-fail
    let of14 = "\
sigFpe : Enabling floating point exception trapping (FOAM_SIGFPE).
Time = 0.002s
Courant Number mean: 0.05 max: 0.42
smoothSolver:  Solving for Ux, Initial residual = 0.14, Final residual = 8.7e-08, No Iterations 44
DICPCG:  Solving for p, Initial residual = 0.47, Final residual = 0.00258, No Iterations 49
DICPCG:  Solving for p, Initial residual = 0.38, Final residual = 5.1e-08, No Iterations 73
time step continuity errors : sum local = 1.4e-10, global = -8.2e-20, cumulative = -5.6e-20
End
";
    let v = CfdVerifier::new(CfdContractConfig {
        require_solver_end: true,
        ..CfdContractConfig::default()
    });
    let inp = CfdVerifier::input_from_logs(None, Some(of14), 0.0);
    let rec = v.verify(&inp);
    assert!(rec.passed, "Valid OpenFOAM 14 PISO log must pass: {:?}", rec.violations);
}
