//! Deterministic plane-wave DFT / DFT+U contract verifier (Quantum ESPRESSO `pw.x`)
//! plus VASP, ORCA, and LAMMPS Tier-1 contract verifiers (v0.3.0).
//!
//! Enforces physics-aware Tier-1 invariants with multi-step SCF state tracking:
//! 1. Token-level non-finite guard (`NaN`, `Inf`, Fortran overflow `******`)
//! 2. Final electronic SCF convergence (distinguishing intermediate retry recovery from terminal failure)
//! 3. Converged total energy banner (`!    total energy = ... Ry`) & finite value
//! 4. Estimated SCF accuracy bound (`<= max_scf_accuracy_ry`, default `1e-6` Ry)
//! 5. Final residual force norm bound (`<= max_total_force_ry_au`, default `0.01` Ry/au)
//! 6. Optional cell stress pressure ceiling (`|P| <= max_stress_kbar`) & BFGS relaxation check
//! 7. Optional plane-wave cutoff (`ecutwfc`) / k-grid convergence sweep delta
//! 8. Clean solver termination (`JOB DONE.` without fatal routine errors)

pub mod extra_solvers;
pub use extra_solvers::{
    lammps_energy_drift_ok, lammps_temperature_bounds_ok, LammpsContractConfig, LammpsEnsemble,
    LammpsInput, LammpsRegime, LammpsVerifier, OrcaContractConfig, OrcaInput, OrcaVerifier,
    VaspContractConfig, VaspInput, VaspVerifier,
};

use sciverify_core::{GateReceipt, VerifierGate, Violation};
use std::time::Instant;

/// Threshold configuration for Quantum ESPRESSO `pw.x` verification.
#[derive(Debug, Clone)]
pub struct DftContractConfig {
    pub max_scf_accuracy_ry: f64,
    pub max_total_force_ry_au: f64,
    pub max_ecut_delta_ry: f64,
    pub max_stress_kbar: Option<f64>,
    pub require_job_done: bool,
    pub require_bfgs_converged_for_relax: bool,
    /// Enforce residual force threshold even on single-point `scf` runs (default: `false`;
    /// by default force convergence is gated strictly on ionic relaxation runs so displaced
    /// single-point snapshots for phonons, NEB, or uMLIP training do not false-fail).
    pub require_force_for_scf: bool,
}

impl DftContractConfig {
    /// Fail-closed contract configuration soundness check (rejects NaN/Inf/negative bounds).
    pub fn is_valid(&self) -> bool {
        self.max_scf_accuracy_ry.is_finite()
            && self.max_scf_accuracy_ry >= 0.0
            && self.max_total_force_ry_au.is_finite()
            && self.max_total_force_ry_au >= 0.0
            && self.max_ecut_delta_ry.is_finite()
            && self.max_ecut_delta_ry >= 0.0
            && self
                .max_stress_kbar
                .map_or(true, |p| p.is_finite() && p >= 0.0)
    }
}

/// Pure, Kani-verified non-negative upper-bound scalar check for DFT accuracy & force norms.
#[inline]
pub fn dft_non_negative_bound_ok(val: f64, max_bound: f64) -> bool {
    val.is_finite() && max_bound.is_finite() && max_bound >= 0.0 && val >= 0.0 && val <= max_bound
}

/// Pure, Kani-verified cutoff sweep convergence step check (requires strictly increasing ecut).
#[inline]
pub fn dft_ecut_step_ok(ecut_prev: f64, e_prev: f64, ecut_last: f64, e_last: f64, max_delta: f64) -> (bool, bool, f64) {
    let mono_ecut = ecut_prev.is_finite() && ecut_last.is_finite() && ecut_last > ecut_prev;
    if !e_prev.is_finite() || !e_last.is_finite() {
        return (mono_ecut, false, f64::NAN);
    }
    let delta = (e_last - e_prev).abs();
    let conv_ok = max_delta.is_finite()
        && max_delta >= 0.0
        && delta.is_finite()
        && delta <= max_delta;
    (mono_ecut, conv_ok, delta)
}

impl Default for DftContractConfig {
    fn default() -> Self {
        Self {
            max_scf_accuracy_ry: 1.0e-6,
            max_total_force_ry_au: 1.0e-2,
            max_ecut_delta_ry: 5.0e-3,
            max_stress_kbar: None,
            require_job_done: true,
            require_bfgs_converged_for_relax: false,
            require_force_for_scf: false,
        }
    }
}

/// Input artifact bundle for DFT contract checking.
#[derive(Debug, Clone)]
pub struct DftInput {
    pub pw_out_text: String,
    /// Optional `(ecut_ry, total_energy_ry)` convergence sweep ordered by increasing cutoff.
    pub ecut_sweep: Vec<(f64, f64)>,
}

/// Deterministic plane-wave DFT verifier gate.
#[derive(Debug, Clone, Default)]
pub struct DftVerifier {
    pub config: DftContractConfig,
}

impl DftVerifier {
    pub fn new(config: DftContractConfig) -> Self {
        Self { config }
    }
}

fn parse_first_float_after(line: &str, needle: &str) -> Option<f64> {
    let idx = line.find(needle)?;
    let rest = &line[idx + needle.len()..];
    for tok in rest.split_whitespace() {
        let cleaned = tok.trim_matches(|c: char| c == '=' || c == '<' || c == '>' || c == ',');
        if cleaned.is_empty() {
            continue;
        }
        // Fortran 'D' exponent compatibility (e.g., 1.2D-09)
        let norm = cleaned.replace('D', "E").replace('d', "e");
        if let Ok(val) = norm.parse::<f64>() {
            return Some(val);
        }
    }
    None
}

impl VerifierGate<DftInput> for DftVerifier {
    fn domain_name(&self) -> &'static str {
        "dft_pwscf"
    }

    fn verify(&self, input: &DftInput) -> GateReceipt {
        let started = Instant::now();
        let mut violations = Vec::new();
        let mut warnings = Vec::new();
        let mut metrics = Vec::new();
        let mut checks_run = 0usize;

        let text = &input.pw_out_text;
        let mut last_scf_converged: Option<bool> = None;
        let mut scf_converged_count: usize = 0;
        let mut scf_failed_count: usize = 0;
        let mut saw_job_done = false;
        let mut saw_fatal_error = false;
        let mut is_relax_run = false;
        let mut bfgs_converged = false;
        let mut last_converged_energy: Option<f64> = None;
        let mut last_scf_accuracy: Option<f64> = None;
        let mut last_total_force: Option<f64> = None;
        let mut last_pressure_kbar: Option<f64> = None;
        let mut saw_nan = false;

        for line in text.lines() {
            let trimmed = line.trim();
            if !saw_nan && sciverify_core::line_has_non_finite_token(trimmed) {
                saw_nan = true;
            }
            if trimmed.contains("convergence has been achieved") {
                scf_converged_count += 1;
                last_scf_converged = Some(true);
            }
            if trimmed.contains("convergence NOT achieved") {
                scf_failed_count += 1;
                last_scf_converged = Some(false);
            }
            if trimmed.contains("Error in routine") || trimmed.contains("CRASH") {
                saw_fatal_error = true;
            }
            if trimmed.contains("BFGS Geometry Optimization") || trimmed.contains("number of bfgs steps") {
                is_relax_run = true;
            }
            if trimmed.contains("bfgs converged in") || trimmed.contains("Begin final coordinates") {
                bfgs_converged = true;
            }
            if trimmed.contains("JOB DONE.") {
                saw_job_done = true;
            }
            if trimmed.starts_with('!') && trimmed.contains("total energy") {
                if let Some(e) = parse_first_float_after(trimmed, "total energy") {
                    last_converged_energy = Some(e);
                }
            }
            let lower = trimmed.to_ascii_lowercase();
            if lower.contains("estimated scf accuracy") {
                if let Some(acc) = parse_first_float_after(&lower, "estimated scf accuracy") {
                    last_scf_accuracy = Some(acc);
                }
            }
            if trimmed.starts_with("Total force") {
                if let Some(f) = parse_first_float_after(trimmed, "Total force") {
                    last_total_force = Some(f);
                }
            }
            if lower.contains("total   stress") || (lower.contains("stress") && trimmed.contains("P=")) {
                if let Some(p) = parse_first_float_after(trimmed, "P=") {
                    last_pressure_kbar = Some(p);
                }
            }
        }

        metrics.push(("scf_steps_converged".to_string(), scf_converged_count as f64));
        metrics.push(("scf_steps_failed".to_string(), scf_failed_count as f64));

        // Check 0: Fail-closed contract configuration soundness guard
        if !self.config.is_valid() {
            checks_run += 1;
            violations.push(Violation::hard(
                "DFT_INVALID_CONTRACT_CONFIG",
                "DFT contract configuration contains NaN, Infinity, or negative threshold.",
            ));
        }

        // Check 1: NaN / Inf / Fortran overflow guard
        checks_run += 1;
        if saw_nan {
            violations.push(Violation::hard(
                "DFT_NON_FINITE_OUTPUT",
                "Solver log contains NaN, Infinity, or Fortran overflow token.",
            ));
        }

        // Check 2: Fatal routine error guard
        if saw_fatal_error {
            checks_run += 1;
            violations.push(Violation::hard(
                "DFT_FATAL_SOLVER_ERROR",
                "Quantum ESPRESSO emitted a fatal routine error.",
            ));
        }

        // Check 3: Final electronic SCF convergence (multi-step state machine)
        checks_run += 1;
        if last_scf_converged != Some(true) {
            violations.push(Violation::hard(
                "DFT_SCF_NOT_CONVERGED",
                "Final electronic self-consistent field cycle did not reach convergence.",
            ));
        } else if scf_failed_count > 0 {
            warnings.push(Violation::soft(
                "DFT_INTERMEDIATE_SCF_RETRY",
                "An intermediate electronic SCF step failed before subsequent convergence recovery.",
            ));
        }

        // Check 4: Converged total energy banner (`! total energy = ...`)
        checks_run += 1;
        match last_converged_energy {
            Some(e) if e.is_finite() => metrics.push(("total_energy_ry".to_string(), e)),
            _ => violations.push(Violation::hard(
                "DFT_MISSING_CONVERGED_ENERGY",
                "Missing converged '! total energy =' banner in pw.x output.",
            )),
        }

        // Check 5: SCF accuracy ceiling (rejects negative or non-finite accuracy)
        checks_run += 1;
        if let Some(acc) = last_scf_accuracy {
            metrics.push(("scf_accuracy_ry".to_string(), acc));
            if !dft_non_negative_bound_ok(acc, self.config.max_scf_accuracy_ry) {
                violations.push(Violation::hard_metric(
                    "DFT_SCF_ACCURACY_EXCEEDED",
                    "Estimated SCF accuracy is negative, non-finite, or exceeds configured tolerance.",
                    acc,
                    self.config.max_scf_accuracy_ry,
                    "Ry",
                ));
            }
        } else {
            warnings.push(Violation::soft(
                "DFT_SCF_ACCURACY_UNREPORTED",
                "Estimated SCF accuracy line not present in log excerpt.",
            ));
        }

        // Check 6: Residual force bound (enforced strictly on relaxation runs or explicit opt-in)
        if let Some(force) = last_total_force {
            metrics.push(("total_force_ry_au".to_string(), force));
            if is_relax_run || self.config.require_force_for_scf {
                checks_run += 1;
                if !dft_non_negative_bound_ok(force, self.config.max_total_force_ry_au) {
                    violations.push(Violation::hard_metric(
                        "DFT_RESIDUAL_FORCE_EXCEEDED",
                        "Total atomic residual force is negative, non-finite, or exceeds relaxation tolerance.",
                        force,
                        self.config.max_total_force_ry_au,
                        "Ry/au",
                    ));
                }
            }
        }

        // Check 7: Optional stress pressure bound (vc-relax)
        if let Some(p_kbar) = last_pressure_kbar {
            metrics.push(("pressure_kbar".to_string(), p_kbar));
            if let Some(max_p) = self.config.max_stress_kbar {
                checks_run += 1;
                if !dft_non_negative_bound_ok(p_kbar.abs(), max_p) {
                    violations.push(Violation::hard_metric(
                        "DFT_STRESS_PRESSURE_EXCEEDED",
                        "Hydrostatic cell stress exceeds vc-relax tolerance.",
                        p_kbar.abs(),
                        max_p,
                        "kbar",
                    ));
                }
            }
        }

        // Check 8: Optional BFGS ionic convergence check
        if is_relax_run {
            metrics.push(("bfgs_converged".to_string(), if bfgs_converged { 1.0 } else { 0.0 }));
            if self.config.require_bfgs_converged_for_relax {
                checks_run += 1;
                if !bfgs_converged {
                    violations.push(Violation::hard(
                        "DFT_RELAX_NOT_CONVERGED",
                        "Ionic relaxation exhausted steps before BFGS convergence.",
                    ));
                }
            }
        }

        // Check 9: Cutoff sweep convergence delta (enforces strictly increasing ecut grid)
        if input.ecut_sweep.len() >= 2 {
            checks_run += 1;
            let n = input.ecut_sweep.len();
            let all_strictly_increasing = input
                .ecut_sweep
                .windows(2)
                .all(|w| w[0].0.is_finite() && w[1].0.is_finite() && w[1].0 > w[0].0);
            let (mono_tail, conv_ok, delta) = dft_ecut_step_ok(
                input.ecut_sweep[n - 2].0,
                input.ecut_sweep[n - 2].1,
                input.ecut_sweep[n - 1].0,
                input.ecut_sweep[n - 1].1,
                self.config.max_ecut_delta_ry,
            );
            metrics.push(("ecut_tail_delta_ry".to_string(), delta));
            if !all_strictly_increasing || !mono_tail {
                violations.push(Violation::hard(
                    "DFT_ECUT_SWEEP_NON_MONOTONIC",
                    "Plane-wave cutoff sweep must use strictly increasing finite ecut values.",
                ));
            }
            if !conv_ok {
                violations.push(Violation::hard_metric(
                    "DFT_ECUT_SWEEP_UNCONVERGED",
                    "Final plane-wave cutoff step energy delta exceeds convergence threshold.",
                    delta,
                    self.config.max_ecut_delta_ry,
                    "Ry",
                ));
            }
        }

        // Check 10: JOB DONE marker
        if self.config.require_job_done {
            checks_run += 1;
            if !saw_job_done {
                violations.push(Violation::hard(
                    "DFT_INCOMPLETE_RUN",
                    "Missing 'JOB DONE.' completion marker.",
                ));
            }
        }

        GateReceipt::finalize(
            self.domain_name(),
            text.as_bytes(),
            started,
            checks_run,
            violations,
            warnings,
            metrics,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_valid_pwscf_passes() {
        let log = "\
Program PWSCF v.7.3 starts
estimated scf accuracy < 1.2E-09 Ry
convergence has been achieved in 18 iterations
!    total energy = -154.321845 Ry
Total force = 0.00042 Ry/au
JOB DONE.
";
        let v = DftVerifier::default();
        let rec = v.verify(&DftInput {
            pw_out_text: log.to_string(),
            ecut_sweep: vec![(50.0, -154.3205), (60.0, -154.3218)],
        });
        assert!(rec.passed, "Expected pass, got violations: {:?}", rec.violations);
        assert_eq!(rec.reward, 1.0);

        // Converged single-point SCF on a displaced geometry must NOT false-fail residual force
        let scf_displaced = "\
Program PWSCF v.7.6 starts
estimated scf accuracy < 1.2E-09 Ry
convergence has been achieved in 16 iterations
!    total energy = -154.120000 Ry
Total force = 0.143677 Ry/au
JOB DONE.
";
        let rec_sp = v.verify(&DftInput {
            pw_out_text: scf_displaced.to_string(),
            ecut_sweep: vec![],
        });
        assert!(rec_sp.passed, "Single-point SCF on displaced geometry should pass: {:?}", rec_sp.violations);
    }

    #[test]
    fn test_vc_relax_intermediate_retry_recovery_passes_with_warning() {
        let log = "\
Program PWSCF v.7.6 starts
BFGS Geometry Optimization
convergence NOT achieved after 100 iterations: stopping
estimated scf accuracy < 1.5E-08 Ry
convergence has been achieved in 14 iterations
!    total energy = -154.321845 Ry
Total force = 0.00031 Ry/au
total   stress  (Ry/bohr**3)                   (kbar)     P=   -0.12
bfgs converged in 6 scf cycles and 5 bfgs steps
Begin final coordinates
JOB DONE.
";
        let v = DftVerifier::new(DftContractConfig {
            max_stress_kbar: Some(0.5),
            require_bfgs_converged_for_relax: true,
            ..DftContractConfig::default()
        });
        let rec = v.verify(&DftInput {
            pw_out_text: log.to_string(),
            ecut_sweep: vec![],
        });
        assert!(rec.passed, "Expected pass on recovered vc-relax: {:?}", rec.violations);
        assert!(rec.warnings.iter().any(|w| w.code == "DFT_INTERMEDIATE_SCF_RETRY"));
        assert!(rec.metrics.iter().any(|(k, val)| k == "pressure_kbar" && (*val + 0.12).abs() < 1e-6));
    }

    #[test]
    fn test_vc_relax_excessive_stress_and_unconverged_bfgs_fails() {
        let log = "\
Program PWSCF v.7.6 starts
BFGS Geometry Optimization
estimated scf accuracy < 1.5E-08 Ry
convergence has been achieved in 14 iterations
!    total energy = -154.321845 Ry
Total force = 0.00031 Ry/au
total   stress  (Ry/bohr**3)                   (kbar)     P=   14.80
JOB DONE.
";
        let v = DftVerifier::new(DftContractConfig {
            max_stress_kbar: Some(0.5),
            require_bfgs_converged_for_relax: true,
            ..DftContractConfig::default()
        });
        let rec = v.verify(&DftInput {
            pw_out_text: log.to_string(),
            ecut_sweep: vec![],
        });
        assert!(!rec.passed);
        assert!(rec.violations.iter().any(|x| x.code == "DFT_STRESS_PRESSURE_EXCEEDED"));
        assert!(rec.violations.iter().any(|x| x.code == "DFT_RELAX_NOT_CONVERGED"));
    }

    #[test]
    fn test_silent_non_convergence_fails() {
        let log = "\
Program PWSCF v.7.3 starts
convergence NOT achieved after 100 iterations: stopping
total energy = -154.210412 Ry
Total force = 0.00051 Ry/au
JOB DONE.
";
        let v = DftVerifier::default();
        let rec = v.verify(&DftInput {
            pw_out_text: log.to_string(),
            ecut_sweep: vec![],
        });
        assert!(!rec.passed);
        assert_eq!(rec.reward, 0.0);
        assert!(rec.violations.iter().any(|x| x.code == "DFT_SCF_NOT_CONVERGED"));
        assert!(rec.violations.iter().any(|x| x.code == "DFT_MISSING_CONVERGED_ENERGY"));
    }

    #[test]
    fn test_force_and_ecut_violations_caught() {
        let log = "\
Program PWSCF v.7.3 starts
BFGS Geometry Optimization
estimated scf accuracy < 2.0E-08 Ry
convergence has been achieved in 14 iterations
!    total energy = -96.012004 Ry
Total force = 0.08420 Ry/au
JOB DONE.
";
        let v = DftVerifier::default();
        let rec = v.verify(&DftInput {
            pw_out_text: log.to_string(),
            ecut_sweep: vec![(40.0, -95.960), (50.0, -96.012)],
        });
        assert!(!rec.passed);
        assert!(rec.violations.iter().any(|x| x.code == "DFT_RESIDUAL_FORCE_EXCEEDED"));
        assert!(rec.violations.iter().any(|x| x.code == "DFT_ECUT_SWEEP_UNCONVERGED"));
    }

    #[test]
    fn test_vasp_pass_fail_and_late_step_nelm_exhaustion() {
        let ok = "\
Iteration      1(   1)
Iteration      1(  12)
aborting loop because EDIFF is reached
free  energy   TOTEN  = -128.451230 eV
POSITION                                       TOTAL-FORCE (eV/Angst)
-----------------------------------------------------------------------------------
  0.00000  0.00000  0.00000    0.001000   -0.002000    0.001500
General timing and accounting informations for this job:
Voluntary context switches: 120
";
        // Step 1 converged, but Step 2 exhausted NELM without printing "EDIFF is not reached"
        let late_nelm = "\
NELM   =     60
Iteration      1(   1)
aborting loop because EDIFF is reached
free  energy   TOTEN  = -128.100000 eV
Iteration      2(   1)
Iteration      2(  60)
free  energy   TOTEN  = -128.050000 eV
POSITION                                       TOTAL-FORCE (eV/Angst)
-----------------------------------------------------------------------------------
  0.00000  0.00000  0.00000    0.005000    0.000000    0.000000
Voluntary context switches: 120
";
        let v = VaspVerifier::default();
        assert!(v.verify(&VaspInput { outcar_text: ok.into() }).passed);
        let r_late = v.verify(&VaspInput { outcar_text: late_nelm.into() });
        assert!(!r_late.passed, "Late-step VASP NELM exhaustion must fail");
        assert!(r_late.violations.iter().any(|x| x.code == "VASP_SCF_NOT_CONVERGED"));
    }

    #[test]
    fn test_orca_ground_state_vs_transition_state_modes() {
        let ts_log = "\
! B3LYP def2-SVP OptTS Freq
Geometry Optimization Run
SCF CONVERGED AFTER 14 CYCLES
THE OPTIMIZATION HAS CONVERGED
FINAL SINGLE POINT ENERGY     -152.841200
VIBRATIONAL FREQUENCIES
  0:         0.00 cm**-1
  6:      -312.40 cm**-1 ***imaginary mode***
  7:       418.20 cm**-1
THERMOCHEMISTRY
****ORCA TERMINATED NORMALLY****
";
        // Default auto-detect TS expects 1 imaginary mode -> PASS
        let v_auto = OrcaVerifier::default();
        let rec_auto = v_auto.verify(&OrcaInput { orca_out_text: ts_log.into() });
        assert!(rec_auto.passed, "OptTS with 1 imaginary mode should pass: {:?}", rec_auto.violations);

        // Ground-state verifier (auto_detect_ts = false, expected = 0) -> FAIL
        let v_gs = OrcaVerifier::new(OrcaContractConfig {
            min_freq_cm1: -10.0,
            expected_imaginary_modes: 0,
            auto_detect_ts: false,
        });
        let rec_gs = v_gs.verify(&OrcaInput { orca_out_text: ts_log.into() });
        assert!(!rec_gs.passed);
        assert!(rec_gs.violations.iter().any(|x| x.code == "ORCA_IMAGINARY_FREQUENCY"));

        // Second-order saddle point (2 imaginary modes) fails even under OptTS!
        let ts2_log = ts_log.replace("  7:       418.20 cm**-1", "  7:      -85.10 cm**-1 ***imaginary mode***");
        let rec_ts2 = v_auto.verify(&OrcaInput { orca_out_text: ts2_log });
        assert!(!rec_ts2.passed);
        assert!(rec_ts2.violations.iter().any(|x| x.code == "ORCA_TS_IMAGINARY_MODE_MISMATCH"));
    }

    #[test]
    fn test_lammps_minimize_then_production_and_ensemble_awareness() {
        // Minimize block drops energy sharply, then NVE production block conserves energy cleanly
        let min_plus_nve = "\
Step Temp TotEng
0 0.0 -500.0
100 0.0 -1000.0
Loop time of 0.1 on 1 procs
Minimization stats:
  Stopping criterion = energy tolerance
Step Temp TotEng
100 300.0 -1000.0
1100 301.2 -1000.4
Loop time of 1.23 on 4 procs
Total wall time: 0:00:01
";
        let v = LammpsVerifier::default();
        let rec = v.verify(&LammpsInput { log_text: min_plus_nve.into() });
        assert!(rec.passed, "Minimize+NVE must evaluate drift only on production block: {:?}", rec.violations);

        // NVT equilibration ramp with thermostat should not false-reject modest equilibration energy exchange
        let nvt_ramp = "\
fix 1 all nvt temp 300.0 300.0 0.1
Step Temp TotEng
0 100.0 -1200.0
250 280.0 -1020.0
500 298.0 -1002.0
750 301.0 -1000.5
1000 299.5 -1001.0
Loop time of 1.5 on 4 procs
Total wall time: 0:00:02
";
        let rec_nvt = v.verify(&LammpsInput { log_text: nvt_ramp.into() });
        assert!(rec_nvt.passed, "NVT equilibration ramp should pass tail stability check: {:?}", rec_nvt.violations);

        // Unstable NVE timestep blowup must still fail
        let bad_nve = "\
fix 1 all nve
Step Temp TotEng
0 300.0 -1000.0
500 8400.0 -520.0
Loop time of 0.8 on 4 procs
Total wall time: 0:00:01
";
        let rec_bad = v.verify(&LammpsInput { log_text: bad_nve.into() });
        assert!(!rec_bad.passed);
        assert!(rec_bad.violations.iter().any(|x| x.code == "LAMMPS_ENERGY_DRIFT_EXCEEDED"));
        assert!(rec_bad.violations.iter().any(|x| x.code == "LAMMPS_TEMPERATURE_BLOWUP"));

        // Canonical HMC/Langevin with thermal fluctuations passes Q3-vs-Q4 window check
        let hmc_log = "\
fix 1 all nve
fix 2 all hmc 100 6234 1.5 resample yes
Step Temp TotEng
0 1.5 -10.0
100 1.5 -11.2
200 1.5 -10.4
300 1.5 -11.0
400 1.5 -10.1
500 1.5 -11.5
600 1.5 -10.2
700 1.5 -11.4
Loop time of 0.5 on 1 procs
Total wall time: 0:00:01
";
        let rec_hmc = v.verify(&LammpsInput { log_text: hmc_log.into() });
        assert!(rec_hmc.passed, "Canonical HMC thermal noise should pass Q3/Q4 tail check: {:?}", rec_hmc.violations);
    }

    #[test]
    fn test_lammps_non_classical_regimes_and_adversarial_guards() {
        let eff_log = "\
pair_style eff/cut 1000.0
fix 1 all nvt/eff temp 10000.0 10000.0 0.1
Step Temp TotEng
0 30000.0 -33.5
1000 10842.0 -33.2
Loop time of 1.0 on 4 procs
Total wall time: 0:00:01
";
        let r_cls = LammpsVerifier::default().verify(&LammpsInput { log_text: eff_log.into() });
        assert!(!r_cls.passed);
        assert!(r_cls.warnings.iter().any(|w| w.code == "LAMMPS_REGIME_HINT_PLASMA_EFF"));
        let r_eff = LammpsVerifier::new(LammpsContractConfig::from_regime(LammpsRegime::PlasmaEff))
            .verify(&LammpsInput { log_text: eff_log.into() });
        assert!(r_eff.passed, "PlasmaEff should pass 10,842 K eff/cut: {:?}", r_eff.violations);

        let fep_log = "\
Step Temp Press Volume TotEng PotEng v_lambda
0 301.8 533.3 4321.4 -79.14 -422.83 1.0
100000 306.3 5295.6 4321.4 -36.78 -385.57 0.0
Loop time of 93.0 on 4 procs
Total wall time: 0:01:33
";
        let r_fep_cls = LammpsVerifier::default().verify(&LammpsInput { log_text: fep_log.into() });
        assert!(!r_fep_cls.passed);
        assert!(r_fep_cls.warnings.iter().any(|w| w.code == "LAMMPS_REGIME_HINT_ALCHEMICAL_FEP"));
        let r_fep = LammpsVerifier::new(LammpsContractConfig::from_regime(LammpsRegime::AlchemicalFep))
            .verify(&LammpsInput { log_text: fep_log.into() });
        assert!(r_fep.passed, "AlchemicalFep should pass lambda sweep: {:?}", r_fep.violations);

        // Adversarial NaN / negative Kelvin / lost atoms MUST still fail in every regime
        for regime in [
            LammpsRegime::PlasmaEff,
            LammpsRegime::AlchemicalFep,
            LammpsRegime::CoarseRelax,
        ] {
            let v = LammpsVerifier::new(LammpsContractConfig::from_regime(regime));
            assert!(!v.verify(&LammpsInput { log_text: "Step Temp TotEng\n0 -10.0 -1.0\nLoop time of 0.1\nTotal wall time: 0:00:01\n".into() }).passed);
            assert!(!v.verify(&LammpsInput { log_text: "Step Temp TotEng\n0 NaN -1.0\nTotal wall time: 0:00:01\n".into() }).passed);
            assert!(!v.verify(&LammpsInput { log_text: "Step Temp TotEng\n0 300.0 -1.0\nERROR: Lost atoms\nTotal wall time: 0:00:01\n".into() }).passed);
        }
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    fn proof_dft_non_negative_bound_fail_closed() {
        let val: f64 = kani::any();
        let max_b: f64 = kani::any();
        if dft_non_negative_bound_ok(val, max_b) {
            assert!(val.is_finite() && max_b.is_finite());
            assert!(val >= 0.0 && val <= max_b);
        }
    }

    #[kani::proof]
    fn proof_dft_ecut_step_strictly_increasing_and_bounded() {
        let c0: f64 = kani::any();
        let e0: f64 = kani::any();
        let c1: f64 = kani::any();
        let e1: f64 = kani::any();
        let tol: f64 = kani::any();
        let (mono, conv, delta) = dft_ecut_step_ok(c0, e0, c1, e1, tol);
        if mono && conv {
            assert!(c0.is_finite() && c1.is_finite() && c1 > c0);
            assert!(e0.is_finite() && e1.is_finite() && tol.is_finite() && tol >= 0.0);
            assert!(delta.is_finite() && delta <= tol);
        }
    }

    #[kani::proof]
    fn proof_lammps_temperature_and_drift_fail_closed() {
        let t_min: f64 = kani::any();
        let t_max: f64 = kani::any();
        let ceil: f64 = kani::any();
        if lammps_temperature_bounds_ok(t_min, t_max, ceil) {
            assert!(t_min.is_finite() && t_max.is_finite() && ceil.is_finite());
            assert!(t_min >= 0.0 && t_max >= t_min && t_max <= ceil);
        }
        let e0: f64 = kani::any();
        let e1: f64 = kani::any();
        let b: f64 = kani::any();
        let (ok, drift) = lammps_energy_drift_ok(e0, e1, b);
        if ok {
            assert!(e0.is_finite() && e1.is_finite() && b.is_finite() && b >= 0.0);
            assert!(drift.is_finite() && drift >= 0.0 && drift <= b);
        }
    }
}
