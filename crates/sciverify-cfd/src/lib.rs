//! Deterministic CFD discretization, OpenFOAM solver-log residual/Courant/continuity,
//! mass conservation, and Roache 3-grid GCI verifier (v0.3.0).

use sciverify_core::{has_non_finite_token, GateReceipt, VerifierGate, Violation};
use std::time::Instant;

/// Threshold configuration for CFD physical contracts.
#[derive(Debug, Clone)]
pub struct CfdContractConfig {
    pub max_non_orthogonality_deg: f64,
    pub max_skewness: f64,
    pub max_aspect_ratio: f64,
    pub max_final_residual: f64,
    pub max_mass_imbalance_ratio: f64,
    pub max_gci_fine_pct: f64,
    pub safety_factor_fs: f64,
    pub max_courant_number: f64,
    pub max_continuity_err: f64,
    pub require_solver_end: bool,
}

impl Default for CfdContractConfig {
    fn default() -> Self {
        Self {
            max_non_orthogonality_deg: 65.0,
            max_skewness: 4.0,
            max_aspect_ratio: 100.0,
            max_final_residual: 1.0e-4,
            max_mass_imbalance_ratio: 1.0e-2,
            max_gci_fine_pct: 5.0,
            safety_factor_fs: 1.25,
            max_courant_number: 1.0,
            max_continuity_err: 1.0e-4,
            require_solver_end: false,
        }
    }
}

/// Optional Roache 3-grid refinement study (`coarse`, `medium`, `fine`) with uniform refinement ratio `r`.
#[derive(Debug, Clone, Copy)]
pub struct ThreeGridGci {
    pub coarse: f64,
    pub medium: f64,
    pub fine: f64,
    pub refinement_ratio_r: f64,
}

/// Extracted OpenFOAM solver telemetry from `icoFoam`, `simpleFoam`, `pimpleFoam`, or `foamRun`.
#[derive(Debug, Clone, Default)]
pub struct OpenFoamSolverMetrics {
    pub last_step_max_final_residual: Option<f64>,
    pub max_courant_number: Option<f64>,
    pub last_continuity_global_err: Option<f64>,
    pub last_continuity_cumulative_err: Option<f64>,
    pub time_steps_seen: usize,
    pub saw_fatal_error: bool,
    pub saw_non_finite: bool,
    pub saw_end_marker: bool,
}

/// Structured CFD verification input (extracted from `checkMesh` / solver logs or telemetry).
#[derive(Debug, Clone)]
pub struct CfdInput {
    pub max_non_orthogonality_deg: f64,
    pub max_skewness: f64,
    pub max_aspect_ratio: f64,
    pub negative_volume_cells: u64,
    pub final_residual: f64,
    pub mass_flow_in: Option<f64>,
    pub mass_flow_out: Option<f64>,
    pub three_grid_gci: Option<ThreeGridGci>,
    pub courant_max: Option<f64>,
    pub continuity_err: Option<f64>,
    pub solver_fatal_error: bool,
    pub solver_non_finite: bool,
    pub solver_incomplete: bool,
    /// Optional raw log bytes (concatenated checkMesh + solver log) for cryptographic SHA-256 anchoring.
    pub raw_payload_bytes: Option<Vec<u8>>,
}

impl Default for CfdInput {
    fn default() -> Self {
        Self {
            max_non_orthogonality_deg: 0.0,
            max_skewness: 0.0,
            max_aspect_ratio: 1.0,
            negative_volume_cells: 0,
            final_residual: 0.0,
            mass_flow_in: None,
            mass_flow_out: None,
            three_grid_gci: None,
            courant_max: None,
            continuity_err: None,
            solver_fatal_error: false,
            solver_non_finite: false,
            solver_incomplete: false,
            raw_payload_bytes: None,
        }
    }
}

/// Parse OpenFOAM `checkMesh` log snippets into core mesh quality metrics.
pub fn parse_openfoam_checkmesh(log_text: &str) -> (f64, f64, f64, u64) {
    let mut non_ortho = 0.0_f64;
    let mut skew = 0.0_f64;
    let mut aspect = 1.0_f64;
    let mut neg_vol = 0_u64;

    for line in log_text.lines() {
        let lower = line.to_ascii_lowercase();
        if lower.contains("mesh non-orthogonality max:") {
            if let Some(v) = extract_number_after(&lower, "max:") {
                non_ortho = non_ortho.max(v);
            }
        } else if lower.contains("max skewness =") {
            if let Some(v) = extract_number_after(&lower, "max skewness =") {
                skew = skew.max(v);
            }
        } else if lower.contains("max aspect ratio =") {
            if let Some(v) = extract_number_after(&lower, "max aspect ratio =") {
                aspect = aspect.max(v);
            }
        } else if (lower.contains("negative volume") || lower.contains("zero or negative volume"))
            && lower.contains("cell")
        {
            for tok in lower.split_whitespace() {
                if let Ok(n) = tok.parse::<u64>() {
                    if n > 0 {
                        neg_vol = neg_vol.saturating_add(n);
                        break;
                    }
                }
            }
        } else if lower.contains("min volume =") {
            if let Some(v) = extract_number_after(&lower, "min volume =") {
                if v <= 0.0 && neg_vol == 0 {
                    neg_vol = 1;
                }
            }
        }
    }
    (non_ortho, skew, aspect, neg_vol)
}

/// Parse OpenFOAM solver logs (`icoFoam`, `simpleFoam`, `pimpleFoam`, `foamRun`) in a single O(N) pass.
/// Tracks the final corrector residual per field within each timestep (handling PISO/PIMPLE multi-correctors).
pub fn parse_openfoam_solver_log(log_text: &str) -> OpenFoamSolverMetrics {
    let mut m = OpenFoamSolverMetrics::default();
    let mut step_field_residuals: Vec<(String, f64)> = Vec::new();

    let flush_step = |fields: &mut Vec<(String, f64)>, out: &mut Option<f64>| {
        if !fields.is_empty() {
            let step_max = fields
                .iter()
                .map(|(_, v)| *v)
                .fold(0.0_f64, f64::max);
            *out = Some(step_max);
            fields.clear();
        }
    };

    for line in log_text.lines() {
        let t = line.trim();
        if has_non_finite_token(t) {
            m.saw_non_finite = true;
        }
        let lower = t.to_ascii_lowercase();
        if t.starts_with("Time = ") {
            flush_step(&mut step_field_residuals, &mut m.last_step_max_final_residual);
            m.time_steps_seen += 1;
        }
        if t.contains("Solving for ") && t.contains("Final residual =") {
            if let (Some(field), Some(r)) = (
                t.split_once("Solving for ")
                    .and_then(|(_, rest)| rest.split(',').next())
                    .map(|s| s.trim().to_string()),
                extract_number_after(t, "Final residual ="),
            ) {
                if let Some(slot) = step_field_residuals.iter_mut().find(|(k, _)| *k == field) {
                    slot.1 = r;
                } else {
                    step_field_residuals.push((field, r));
                }
            }
        }
        if lower.contains("courant number") && lower.contains("max:") {
            if let Some(c) = extract_number_after(&lower, "max:") {
                m.max_courant_number = Some(m.max_courant_number.map_or(c, |prev| prev.max(c)));
            }
        }
        if lower.contains("time step continuity errors") {
            if let Some(g) = extract_number_after(&lower, "global =") {
                m.last_continuity_global_err = Some(g.abs());
            }
            if let Some(cum) = extract_number_after(&lower, "cumulative =") {
                m.last_continuity_cumulative_err = Some(cum.abs());
            }
        }
        let is_sigfpe_banner = lower.contains("enabling floating point exception");
        if t.contains("FOAM FATAL ERROR")
            || t.contains("FOAM FATAL IO ERROR")
            || (!is_sigfpe_banner && lower.contains("floating point exception"))
            || lower.contains("foam aborting")
        {
            m.saw_fatal_error = true;
        }
        if t == "End" {
            m.saw_end_marker = true;
        }
    }
    flush_step(&mut step_field_residuals, &mut m.last_step_max_final_residual);
    m
}

fn extract_number_after(text: &str, marker: &str) -> Option<f64> {
    let idx = text.find(marker)?;
    let rest = &text[idx + marker.len()..];
    for tok in rest.split_whitespace() {
        let cleaned = tok
            .trim_matches(|c: char| {
                !c.is_ascii_digit() && c != '.' && c != '-' && c != '+' && c != 'e' && c != 'E'
            })
            .trim_end_matches('.');
        if let Ok(v) = cleaned.parse::<f64>() {
            return Some(v);
        }
    }
    None
}

/// Deterministic CFD verifier gate.
#[derive(Debug, Clone, Default)]
pub struct CfdVerifier {
    pub config: CfdContractConfig,
}

impl CfdVerifier {
    pub fn new(config: CfdContractConfig) -> Self {
        Self { config }
    }

    /// Build a combined `CfdInput` directly from optional `checkMesh` and solver log texts.
    pub fn input_from_logs(
        checkmesh_text: Option<&str>,
        solver_log_text: Option<&str>,
        fallback_residual: f64,
    ) -> CfdInput {
        let (no, sk, ar, nv) = checkmesh_text
            .map(parse_openfoam_checkmesh)
            .unwrap_or((0.0, 0.0, 1.0, 0));
        let mut inp = CfdInput {
            max_non_orthogonality_deg: no,
            max_skewness: sk,
            max_aspect_ratio: ar,
            negative_volume_cells: nv,
            final_residual: fallback_residual,
            ..CfdInput::default()
        };
        if let Some(s_txt) = solver_log_text {
            let sm = parse_openfoam_solver_log(s_txt);
            if let Some(res) = sm.last_step_max_final_residual {
                inp.final_residual = res;
            }
            inp.courant_max = sm.max_courant_number;
            inp.continuity_err = sm.last_continuity_global_err;
            inp.solver_fatal_error = sm.saw_fatal_error;
            inp.solver_non_finite = sm.saw_non_finite;
            inp.solver_incomplete = !sm.saw_end_marker;
        }
        if let Some(m_txt) = checkmesh_text {
            if has_non_finite_token(m_txt) {
                inp.solver_non_finite = true;
            }
            if m_txt.contains("FOAM FATAL") {
                inp.solver_fatal_error = true;
            }
        }
        if checkmesh_text.is_some() || solver_log_text.is_some() {
            let mut raw = Vec::new();
            if let Some(m_txt) = checkmesh_text {
                raw.extend_from_slice(m_txt.as_bytes());
            }
            if let Some(s_txt) = solver_log_text {
                raw.extend_from_slice(s_txt.as_bytes());
            }
            inp.raw_payload_bytes = Some(raw);
        }
        inp
    }
}

impl VerifierGate<CfdInput> for CfdVerifier {
    fn domain_name(&self) -> &'static str {
        "cfd_openfoam"
    }

    fn verify(&self, input: &CfdInput) -> GateReceipt {
        let started = Instant::now();
        let mut violations = Vec::new();
        let warnings = Vec::new();
        let mut metrics = Vec::new();
        let mut checks_run = 0usize;

        let fingerprint = format!(
            "no={:.6};sk={:.6};ar={:.6};nv={};res={:.6e};mi={:?};mo={:?};co={:?};ce={:?};fe={};nf={};inc={}",
            input.max_non_orthogonality_deg,
            input.max_skewness,
            input.max_aspect_ratio,
            input.negative_volume_cells,
            input.final_residual,
            input.mass_flow_in,
            input.mass_flow_out,
            input.courant_max,
            input.continuity_err,
            input.solver_fatal_error,
            input.solver_non_finite,
            input.solver_incomplete,
        );

        // Check 0: Solver fatal / non-finite / incomplete guards
        if input.solver_non_finite {
            checks_run += 1;
            violations.push(Violation::hard(
                "CFD_NON_FINITE_OUTPUT",
                "OpenFOAM log contains NaN, Infinity, or numeric overflow token.",
            ));
        }
        if input.solver_fatal_error {
            checks_run += 1;
            violations.push(Violation::hard(
                "CFD_FATAL_SOLVER_ERROR",
                "OpenFOAM emitted a FOAM FATAL ERROR or floating-point exception.",
            ));
        }
        if self.config.require_solver_end && input.solver_incomplete {
            checks_run += 1;
            violations.push(Violation::hard(
                "CFD_INCOMPLETE_RUN",
                "OpenFOAM solver log is missing the final 'End' termination marker.",
            ));
        }

        // Check 1: Non-orthogonality
        checks_run += 1;
        metrics.push((
            "max_non_orthogonality_deg".to_string(),
            input.max_non_orthogonality_deg,
        ));
        if !input.max_non_orthogonality_deg.is_finite()
            || input.max_non_orthogonality_deg > self.config.max_non_orthogonality_deg
        {
            violations.push(Violation::hard_metric(
                "CFD_MESH_NON_ORTHOGONALITY",
                "Mesh max non-orthogonality exceeds solver stability bound.",
                input.max_non_orthogonality_deg,
                self.config.max_non_orthogonality_deg,
                "deg",
            ));
        }

        // Check 2: Skewness
        checks_run += 1;
        metrics.push(("max_skewness".to_string(), input.max_skewness));
        if !input.max_skewness.is_finite() || input.max_skewness > self.config.max_skewness {
            violations.push(Violation::hard_metric(
                "CFD_MESH_SKEWNESS",
                "Mesh max skewness exceeds quality limit.",
                input.max_skewness,
                self.config.max_skewness,
                "ratio",
            ));
        }

        // Check 3: Aspect ratio
        checks_run += 1;
        metrics.push(("max_aspect_ratio".to_string(), input.max_aspect_ratio));
        if !input.max_aspect_ratio.is_finite()
            || input.max_aspect_ratio > self.config.max_aspect_ratio
        {
            violations.push(Violation::hard_metric(
                "CFD_MESH_ASPECT_RATIO",
                "Mesh max aspect ratio exceeds quality limit.",
                input.max_aspect_ratio,
                self.config.max_aspect_ratio,
                "ratio",
            ));
        }

        // Check 4: Negative volume cells
        checks_run += 1;
        metrics.push((
            "negative_volume_cells".to_string(),
            input.negative_volume_cells as f64,
        ));
        if input.negative_volume_cells > 0 {
            violations.push(Violation::hard_metric(
                "CFD_NEGATIVE_VOLUME_CELLS",
                "Mesh contains inverted or negative-volume cells.",
                input.negative_volume_cells as f64,
                0.0,
                "cells",
            ));
        }

        // Check 5: Final solver residual
        checks_run += 1;
        metrics.push(("final_residual".to_string(), input.final_residual));
        if !input.final_residual.is_finite()
            || input.final_residual > self.config.max_final_residual
        {
            violations.push(Violation::hard_metric(
                "CFD_RESIDUAL_UNCONVERGED",
                "Final solver residual exceeds convergence threshold.",
                input.final_residual,
                self.config.max_final_residual,
                "residual",
            ));
        }

        // Check 6: Courant number bound (transient runs)
        if let Some(co) = input.courant_max {
            checks_run += 1;
            metrics.push(("max_courant_number".to_string(), co));
            if !co.is_finite() || co > self.config.max_courant_number {
                violations.push(Violation::hard_metric(
                    "CFD_COURANT_EXCEEDED",
                    "Maximum Courant number exceeds CFL stability bound.",
                    co,
                    self.config.max_courant_number,
                    "CFL",
                ));
            }
        }

        // Check 7: Global continuity error
        if let Some(ce) = input.continuity_err {
            checks_run += 1;
            metrics.push(("continuity_global_err".to_string(), ce));
            if !ce.is_finite() || ce > self.config.max_continuity_err {
                violations.push(Violation::hard_metric(
                    "CFD_CONTINUITY_ERROR_EXCEEDED",
                    "Time-step continuity error exceeds conservation threshold.",
                    ce,
                    self.config.max_continuity_err,
                    "err",
                ));
            }
        }

        // Check 8: Mass-flux conservation
        if let (Some(m_in), Some(m_out)) = (input.mass_flow_in, input.mass_flow_out) {
            checks_run += 1;
            let rel_err = (m_in - m_out).abs() / m_in.abs().max(1.0e-12);
            metrics.push(("mass_imbalance_ratio".to_string(), rel_err));
            if !rel_err.is_finite() || rel_err > self.config.max_mass_imbalance_ratio {
                violations.push(Violation::hard_metric(
                    "CFD_MASS_CONSERVATION_BREACH",
                    "Inlet-outlet mass flux imbalance exceeds conservation limit.",
                    rel_err,
                    self.config.max_mass_imbalance_ratio,
                    "ratio",
                ));
            }
        }

        // Check 9: Roache 3-grid GCI mesh independence
        if let Some(gci) = input.three_grid_gci {
            checks_run += 1;
            let eps21 = (gci.fine - gci.medium).abs();
            let eps32 = (gci.medium - gci.coarse).abs();
            let r = gci.refinement_ratio_r;
            let monotonic_sign = (gci.fine - gci.medium) * (gci.medium - gci.coarse) >= 0.0;

            if !monotonic_sign || r <= 1.0 {
                violations.push(Violation::hard(
                    "CFD_GCI_NON_MONOTONIC",
                    "Three-grid study is oscillatory or has invalid refinement ratio (cannot establish Roache GCI).",
                ));
            } else if eps21 <= 1.0e-12 {
                metrics.push(("roache_gci_fine_pct".to_string(), 0.0));
            } else if eps32 <= eps21 {
                violations.push(Violation::hard(
                    "CFD_GCI_NON_MONOTONIC",
                    "Three-grid study is non-convergent (coarse-medium delta <= medium-fine delta).",
                ));
            } else {
                let p = (eps32 / eps21).ln() / r.ln();
                let denom = (r.powf(p) - 1.0).max(1.0e-6);
                let gci_fine_pct =
                    100.0 * self.config.safety_factor_fs * (eps21 / gci.fine.abs().max(1.0e-12))
                        / denom;
                metrics.push(("roache_observed_order_p".to_string(), p));
                metrics.push(("roache_gci_fine_pct".to_string(), gci_fine_pct));
                if !gci_fine_pct.is_finite() || gci_fine_pct > self.config.max_gci_fine_pct {
                    violations.push(Violation::hard_metric(
                        "CFD_ROACHE_GCI_EXCEEDED",
                        "Roache fine-grid GCI exceeds mesh-independence threshold.",
                        gci_fine_pct,
                        self.config.max_gci_fine_pct,
                        "pct",
                    ));
                }
            }
        }

        let hash_bytes = input
            .raw_payload_bytes
            .as_deref()
            .unwrap_or(fingerprint.as_bytes());
        GateReceipt::finalize(
            self.domain_name(),
            hash_bytes,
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
    fn test_valid_cfd_and_roache_gci_passes() {
        let v = CfdVerifier::default();
        let rec = v.verify(&CfdInput {
            max_non_orthogonality_deg: 41.2,
            max_skewness: 1.35,
            max_aspect_ratio: 18.4,
            negative_volume_cells: 0,
            final_residual: 1.4e-5,
            mass_flow_in: Some(0.012500),
            mass_flow_out: Some(0.012496),
            three_grid_gci: Some(ThreeGridGci {
                coarse: 10.42,
                medium: 10.18,
                fine: 10.12,
                refinement_ratio_r: 2.0,
            }),
            ..CfdInput::default()
        });
        assert!(rec.passed, "Expected pass, got: {:?}", rec.violations);
    }

    #[test]
    fn test_mesh_mass_and_gci_failures_caught() {
        let v = CfdVerifier::default();
        let rec = v.verify(&CfdInput {
            max_non_orthogonality_deg: 78.4,
            max_skewness: 1.80,
            max_aspect_ratio: 20.0,
            negative_volume_cells: 2,
            final_residual: 4.2e-3,
            mass_flow_in: Some(0.0500),
            mass_flow_out: Some(0.0468),
            three_grid_gci: Some(ThreeGridGci {
                coarse: 18.5,
                medium: 15.9,
                fine: 14.2,
                refinement_ratio_r: 2.0,
            }),
            ..CfdInput::default()
        });
        assert!(!rec.passed);
        assert_eq!(rec.violations.len(), 5);
    }

    #[test]
    fn test_openfoam_solver_log_courant_continuity_and_residual() {
        let ok_solver = "\
Time = 0.05
Courant Number mean: 0.14 max: 0.62
smoothSolver:  Solving for Ux, Initial residual = 0.0012, Final residual = 3.2e-07, No Iterations 3
GAMG:  Solving for p, Initial residual = 0.0045, Final residual = 8.1e-07, No Iterations 4
time step continuity errors : sum local = 1.2e-09, global = -4.1e-18, cumulative = 2.5e-17
End
";
        let v = CfdVerifier::new(CfdContractConfig {
            require_solver_end: true,
            ..CfdContractConfig::default()
        });
        let inp_ok = CfdVerifier::input_from_logs(None, Some(ok_solver), 0.0);
        let rec_ok = v.verify(&inp_ok);
        assert!(rec_ok.passed, "Expected clean solver log pass: {:?}", rec_ok.violations);
        assert_eq!(
            rec_ok.artifact_sha256,
            sciverify_core::sha256::sha256_hex(ok_solver.as_bytes())
        );

        let bad_solver = "\
Time = 0.10
Courant Number mean: 0.91 max: 2.84
smoothSolver:  Solving for Ux, Initial residual = 0.25, Final residual = 4.5e-02, No Iterations 100
time step continuity errors : sum local = 0.04, global = 0.012, cumulative = 0.09
End
";
        let inp_bad = CfdVerifier::input_from_logs(None, Some(bad_solver), 0.0);
        let rec_bad = v.verify(&inp_bad);
        assert!(!rec_bad.passed);
        assert!(rec_bad.violations.iter().any(|x| x.code == "CFD_COURANT_EXCEEDED"));
        assert!(rec_bad.violations.iter().any(|x| x.code == "CFD_RESIDUAL_UNCONVERGED"));
        assert!(rec_bad.violations.iter().any(|x| x.code == "CFD_CONTINUITY_ERROR_EXCEEDED"));
    }

    #[test]
    fn test_openfoam_checkmesh_parser() {
        let sample = "\
Checking geometry...
    Mesh non-orthogonality Max: 52.8 average: 11.4
    Max skewness = 2.10 OK.
    Max aspect ratio = 24.0 OK.
";
        let (no, sk, ar, nv) = parse_openfoam_checkmesh(sample);
        assert!((no - 52.8).abs() < 1e-6);
        assert!((sk - 2.10).abs() < 1e-6);
        assert!((ar - 24.0).abs() < 1e-6);
        assert_eq!(nv, 0);
    }
}
