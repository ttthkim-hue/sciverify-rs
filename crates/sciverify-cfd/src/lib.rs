//! Deterministic CFD discretization, OpenFOAM solver-log residual/Courant/continuity,
//! mass conservation, and Roache 3-grid GCI verifier (v0.3.0).

use sciverify_core::{has_non_finite_token, hypot3, line_has_non_finite_token, nan_safe_max, GateReceipt, VerifierGate, Violation};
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

impl CfdContractConfig {
    /// Fail-closed contract configuration soundness check (rejects NaN/Inf/negative thresholds).
    pub fn is_valid(&self) -> bool {
        self.max_non_orthogonality_deg.is_finite()
            && self.max_non_orthogonality_deg >= 0.0
            && self.max_non_orthogonality_deg <= 180.0
            && self.max_skewness.is_finite()
            && self.max_skewness >= 0.0
            && self.max_aspect_ratio.is_finite()
            && self.max_aspect_ratio >= 1.0
            && self.max_final_residual.is_finite()
            && self.max_final_residual >= 0.0
            && self.max_mass_imbalance_ratio.is_finite()
            && self.max_mass_imbalance_ratio >= 0.0
            && self.max_gci_fine_pct.is_finite()
            && self.max_gci_fine_pct >= 0.0
            && self.safety_factor_fs.is_finite()
            && self.safety_factor_fs > 0.0
            && self.max_courant_number.is_finite()
            && self.max_courant_number >= 0.0
            && self.max_continuity_err.is_finite()
            && self.max_continuity_err >= 0.0
    }
}

/// Pure, Kani-verified mesh & residual bound predicate (fail-closed on NaN/Inf/negative/bad config).
#[inline]
pub fn cfd_scalar_metric_ok(value: f64, min_allowed: f64, max_allowed: f64) -> bool {
    value.is_finite()
        && min_allowed.is_finite()
        && max_allowed.is_finite()
        && min_allowed <= max_allowed
        && value >= min_allowed
        && value <= max_allowed
}

/// Pure, Kani-verified overflow-free Roache 3-grid GCI monotonicity & finiteness pre-check.
/// Replaces `(fine - medium) * (medium - coarse) >= 0.0` (which overflows `0.0 * Inf -> NaN`
/// on extreme finite doubles) with exact comparison monotonicity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GciPrecheck {
    Invalid,
    ConvergedExactZero,
    NonConvergent,
    ComputeOrder,
}

#[inline]
pub fn evaluate_roache_gci_precheck(
    coarse: f64,
    medium: f64,
    fine: f64,
    r: f64,
    safety_factor_fs: f64,
    max_gci_fine_pct: f64,
) -> GciPrecheck {
    if !coarse.is_finite()
        || !medium.is_finite()
        || !fine.is_finite()
        || !r.is_finite()
        || !safety_factor_fs.is_finite()
        || !max_gci_fine_pct.is_finite()
    {
        return GciPrecheck::Invalid;
    }
    if r <= 1.0 || safety_factor_fs <= 0.0 || max_gci_fine_pct < 0.0 {
        return GciPrecheck::Invalid;
    }
    let monotonic = (fine >= medium && medium >= coarse) || (fine <= medium && medium <= coarse);
    if !monotonic {
        return GciPrecheck::Invalid;
    }
    let eps21 = (fine - medium).abs();
    let eps32 = (medium - coarse).abs();
    if !eps21.is_finite() || !eps32.is_finite() {
        return GciPrecheck::Invalid;
    }
    if eps21 <= 1.0e-12 {
        return GciPrecheck::ConvergedExactZero;
    }
    if eps32 <= eps21 {
        return GciPrecheck::NonConvergent;
    }
    let ratio = eps32 / eps21;
    if !ratio.is_finite() || ratio <= 1.0 {
        return GciPrecheck::Invalid;
    }
    GciPrecheck::ComputeOrder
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
    /// Raw outward-normal signed patch fluxes (e.g., OpenFOAM `surfaceFieldValue`), where
    /// balanced flow satisfies `signed_flux_in + signed_flux_out == 0`.
    pub signed_flux_in: Option<f64>,
    pub signed_flux_out: Option<f64>,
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
            signed_flux_in: None,
            signed_flux_out: None,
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

/// Parse the last valid numeric row from an OpenFOAM `postProcessing/` ASCII data file
/// (`volFieldValue`, `surfaceFieldValue`, `probes`, etc.), skipping `#` comments and blanks.
/// Supports both scalar columns (`time value`) and parenthesized 3-vectors (`time (vx vy vz)`),
/// returning the overflow-safe Euclidean norm `hypot3(vx, vy, vz)` when `col_idx` selects a vector.
pub fn parse_openfoam_postprocessing_last(text: &str, col_idx: usize) -> Option<f64> {
    let mut last_val: Option<f64> = None;
    for line in text.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        // Build logical columns while keeping parenthesized tuples `(vx vy vz)` grouped
        let mut cols: Vec<&str> = Vec::new();
        let mut rest = t;
        while !rest.is_empty() {
            rest = rest.trim_start();
            if rest.is_empty() {
                break;
            }
            if rest.starts_with('(') {
                if let Some(close) = rest.find(')') {
                    cols.push(&rest[..=close]);
                    rest = &rest[close + 1..];
                    continue;
                } else {
                    break;
                }
            }
            let end = rest.find(|c: char| c.is_whitespace()).unwrap_or(rest.len());
            cols.push(&rest[..end]);
            rest = &rest[end..];
        }
        let Some(tok) = cols.get(col_idx) else {
            continue;
        };
        if tok.starts_with('(') && tok.ends_with(')') {
            let inner = &tok[1..tok.len() - 1];
            let nums: Vec<f64> = inner
                .split_whitespace()
                .filter_map(|s| s.parse::<f64>().ok())
                .collect();
            if nums.len() == 3 {
                last_val = Some(hypot3(nums[0], nums[1], nums[2]));
            } else if let Some(&v) = nums.first() {
                last_val = Some(v);
            }
        } else if let Ok(v) = tok.parse::<f64>() {
            last_val = Some(v);
        }
    }
    last_val
}

/// Pure, Kani-verified signed patch-flux admissibility precheck (division-free for exact CBMC proofs).
/// Rejects non-finite fluxes, invalid negative tolerance, and any same-sign non-zero outward-normal
/// mass source/sink (`q_in` and `q_out` both positive or both negative).
#[inline]
pub fn openfoam_signed_flux_precheck_ok(q_in: f64, q_out: f64, max_imb: f64) -> bool {
    if !q_in.is_finite() || !q_out.is_finite() || !max_imb.is_finite() || max_imb < 0.0 {
        return false;
    }
    if q_in != 0.0 && q_out != 0.0 && q_in.is_sign_positive() == q_out.is_sign_positive() {
        return false;
    }
    true
}

/// Pure scale-invariant signed patch-flux imbalance ratio:
/// `|q_in + q_out| / max(|q_in|, |q_out|)` computed via pre-scaling to prevent overflow.
/// Returns `0.0` for balanced opposite-sign flux (`q_in == -q_out`), `>= 1.0` for any
/// same-sign non-zero source/sink pair (e.g., `2.0` for `+q, +q`), and `NaN` on non-finite input.
#[inline]
pub fn openfoam_signed_flux_imbalance(q_in: f64, q_out: f64) -> f64 {
    if !q_in.is_finite() || !q_out.is_finite() {
        return f64::NAN;
    }
    let scale = q_in.abs().max(q_out.abs());
    if scale == 0.0 {
        return 0.0;
    }
    ((q_in / scale) + (q_out / scale)).abs()
}

/// Parse inlet/outlet OpenFOAM `surfaceFieldValue` patch-flux files preserving raw signs
/// `(q_in, q_out)` so outward-normal mass conservation checks reject same-sign mass sources.
pub fn parse_openfoam_flux_pair(
    inlet_text: &str,
    outlet_text: &str,
    col_idx: usize,
) -> Option<(f64, f64)> {
    let m_in = parse_openfoam_postprocessing_last(inlet_text, col_idx)?;
    let m_out = parse_openfoam_postprocessing_last(outlet_text, col_idx)?;
    Some((m_in, m_out))
}

/// Build a standalone native disk-parsed CFD patch-flux receipt directly from two OpenFOAM
/// `surfaceFieldValue` `.dat` files and an optional solver log (no 3-grid GCI inputs required).
pub fn verify_cfd_flux_native(
    inlet_flux_text: &str,
    outlet_flux_text: &str,
    col_idx: usize,
    solver_log_text: Option<&str>,
    config: CfdContractConfig,
) -> GateReceipt {
    let mut inp = CfdVerifier::input_from_logs(None, solver_log_text, 0.0);
    if let Some((qi, qo)) = parse_openfoam_flux_pair(inlet_flux_text, outlet_flux_text, col_idx) {
        inp.signed_flux_in = Some(qi);
        inp.signed_flux_out = Some(qo);
    } else {
        inp.signed_flux_in = Some(f64::NAN);
        inp.signed_flux_out = Some(f64::NAN);
    }
    let mut raw = Vec::new();
    raw.extend_from_slice(inlet_flux_text.as_bytes());
    raw.extend_from_slice(outlet_flux_text.as_bytes());
    if let Some(st) = solver_log_text {
        raw.extend_from_slice(st.as_bytes());
    }
    inp.raw_payload_bytes = Some(raw);
    CfdVerifier::new(config).verify(&inp)
}

/// Build a native disk-parsed CFD receipt from three OpenFOAM `postProcessing/` QoI files,
/// an optional solver log, and optional inlet/outlet patch-flux files (zero caller-supplied floats).
pub fn verify_cfd_gci_native(
    coarse_pp_text: &str,
    medium_pp_text: &str,
    fine_pp_text: &str,
    refinement_ratio_r: f64,
    col_idx: usize,
    solver_log_text: Option<&str>,
    inlet_flux_text: Option<&str>,
    outlet_flux_text: Option<&str>,
    config: CfdContractConfig,
) -> GateReceipt {
    let coarse = parse_openfoam_postprocessing_last(coarse_pp_text, col_idx).unwrap_or(f64::NAN);
    let medium = parse_openfoam_postprocessing_last(medium_pp_text, col_idx).unwrap_or(f64::NAN);
    let fine = parse_openfoam_postprocessing_last(fine_pp_text, col_idx).unwrap_or(f64::NAN);
    let mut inp = CfdVerifier::input_from_logs(None, solver_log_text, 0.0);
    inp.three_grid_gci = Some(ThreeGridGci {
        coarse,
        medium,
        fine,
        refinement_ratio_r,
    });
    if let (Some(it), Some(ot)) = (inlet_flux_text, outlet_flux_text) {
        if let Some((qi, qo)) = parse_openfoam_flux_pair(it, ot, col_idx) {
            inp.signed_flux_in = Some(qi);
            inp.signed_flux_out = Some(qo);
        } else {
            inp.signed_flux_in = Some(f64::NAN);
            inp.signed_flux_out = Some(f64::NAN);
        }
    }
    let mut raw = Vec::new();
    raw.extend_from_slice(coarse_pp_text.as_bytes());
    raw.extend_from_slice(medium_pp_text.as_bytes());
    raw.extend_from_slice(fine_pp_text.as_bytes());
    if let Some(st) = solver_log_text {
        raw.extend_from_slice(st.as_bytes());
    }
    if let Some(it) = inlet_flux_text {
        raw.extend_from_slice(it.as_bytes());
    }
    if let Some(ot) = outlet_flux_text {
        raw.extend_from_slice(ot.as_bytes());
    }
    inp.raw_payload_bytes = Some(raw);
    let mut rec = CfdVerifier::new(config).verify(&inp);
    rec.metrics.push(("native_qoi_coarse".to_string(), coarse));
    rec.metrics.push(("native_qoi_medium".to_string(), medium));
    rec.metrics.push(("native_qoi_fine".to_string(), fine));
    rec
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
                .fold(0.0_f64, nan_safe_max);
            *out = Some(step_max);
            fields.clear();
        }
    };

    for line in log_text.lines() {
        let t = line.trim();
        if !m.saw_non_finite && line_has_non_finite_token(t) {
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

        // Check -1: Fail-closed contract configuration validity (rejects NaN/Inf/negative thresholds)
        if !self.config.is_valid() {
            checks_run += 1;
            violations.push(Violation::hard(
                "CFD_INVALID_CONTRACT_CONFIG",
                "CFD contract configuration contains NaN, Infinity, or out-of-range threshold.",
            ));
        }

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
        if !cfd_scalar_metric_ok(
            input.max_non_orthogonality_deg,
            0.0,
            self.config.max_non_orthogonality_deg,
        ) {
            violations.push(Violation::hard_metric(
                "CFD_MESH_NON_ORTHOGONALITY",
                "Mesh max non-orthogonality is negative, non-finite, or exceeds solver stability bound.",
                input.max_non_orthogonality_deg,
                self.config.max_non_orthogonality_deg,
                "deg",
            ));
        }

        // Check 2: Skewness
        checks_run += 1;
        metrics.push(("max_skewness".to_string(), input.max_skewness));
        if !cfd_scalar_metric_ok(input.max_skewness, 0.0, self.config.max_skewness) {
            violations.push(Violation::hard_metric(
                "CFD_MESH_SKEWNESS",
                "Mesh max skewness is negative, non-finite, or exceeds quality limit.",
                input.max_skewness,
                self.config.max_skewness,
                "ratio",
            ));
        }

        // Check 3: Aspect ratio
        checks_run += 1;
        metrics.push(("max_aspect_ratio".to_string(), input.max_aspect_ratio));
        if !cfd_scalar_metric_ok(input.max_aspect_ratio, 1.0, self.config.max_aspect_ratio) {
            violations.push(Violation::hard_metric(
                "CFD_MESH_ASPECT_RATIO",
                "Mesh max aspect ratio is below 1.0, non-finite, or exceeds quality limit.",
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
        if !cfd_scalar_metric_ok(input.final_residual, 0.0, self.config.max_final_residual) {
            violations.push(Violation::hard_metric(
                "CFD_RESIDUAL_UNCONVERGED",
                "Final solver residual is negative, non-finite, or exceeds convergence threshold.",
                input.final_residual,
                self.config.max_final_residual,
                "residual",
            ));
        }

        // Check 6: Courant number bound (transient runs)
        if let Some(co) = input.courant_max {
            checks_run += 1;
            metrics.push(("max_courant_number".to_string(), co));
            if !cfd_scalar_metric_ok(co, 0.0, self.config.max_courant_number) {
                violations.push(Violation::hard_metric(
                    "CFD_COURANT_EXCEEDED",
                    "Maximum Courant number is negative, non-finite, or exceeds CFL stability bound.",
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
            if !cfd_scalar_metric_ok(ce, 0.0, self.config.max_continuity_err) {
                violations.push(Violation::hard_metric(
                    "CFD_CONTINUITY_ERROR_EXCEEDED",
                    "Time-step continuity error is negative, non-finite, or exceeds conservation threshold.",
                    ce,
                    self.config.max_continuity_err,
                    "err",
                ));
            }
        }

        // Check 8: Mass-flux conservation (signed outward-normal preferred; scale-invariant & NaN-safe)
        if let (Some(qi), Some(qo)) = (input.signed_flux_in, input.signed_flux_out) {
            checks_run += 1;
            let pre_ok = openfoam_signed_flux_precheck_ok(qi, qo, self.config.max_mass_imbalance_ratio);
            let rel_err = openfoam_signed_flux_imbalance(qi, qo);
            metrics.push(("signed_flux_in".to_string(), qi));
            metrics.push(("signed_flux_out".to_string(), qo));
            metrics.push(("mass_imbalance_ratio".to_string(), rel_err));
            if !pre_ok || !cfd_scalar_metric_ok(rel_err, 0.0, self.config.max_mass_imbalance_ratio) {
                violations.push(Violation::hard_metric(
                    "CFD_MASS_CONSERVATION_BREACH",
                    "Signed patch-flux imbalance (|q_in + q_out| / max(|q_in|, |q_out|)) exceeds conservation limit or has identical sign (mass source/sink).",
                    rel_err,
                    self.config.max_mass_imbalance_ratio,
                    "ratio",
                ));
            }
        } else if let (Some(m_in), Some(m_out)) = (input.mass_flow_in, input.mass_flow_out) {
            checks_run += 1;
            let rel_err = if !m_in.is_finite() || !m_out.is_finite() || m_in < 0.0 || m_out < 0.0 {
                f64::NAN
            } else {
                let scale = m_in.abs().max(m_out.abs());
                if scale == 0.0 {
                    0.0
                } else {
                    ((m_in / scale) - (m_out / scale)).abs()
                }
            };
            metrics.push(("mass_imbalance_ratio".to_string(), rel_err));
            if !cfd_scalar_metric_ok(rel_err, 0.0, self.config.max_mass_imbalance_ratio) {
                violations.push(Violation::hard_metric(
                    "CFD_MASS_CONSERVATION_BREACH",
                    "Inlet-outlet mass flux imbalance exceeds conservation limit (or contains negative/non-finite magnitude).",
                    rel_err,
                    self.config.max_mass_imbalance_ratio,
                    "ratio",
                ));
            }
        }

        // Check 9: Roache 3-grid GCI mesh independence (Kani-verified fail-closed & overflow-free)
        if let Some(gci) = input.three_grid_gci {
            checks_run += 1;
            match evaluate_roache_gci_precheck(
                gci.coarse,
                gci.medium,
                gci.fine,
                gci.refinement_ratio_r,
                self.config.safety_factor_fs,
                self.config.max_gci_fine_pct,
            ) {
                GciPrecheck::Invalid => {
                    violations.push(Violation::hard(
                        "CFD_GCI_NON_MONOTONIC",
                        "Three-grid study is oscillatory, non-finite, or has invalid refinement ratio (cannot establish Roache GCI).",
                    ));
                }
                GciPrecheck::ConvergedExactZero => {
                    metrics.push(("roache_gci_fine_pct".to_string(), 0.0));
                }
                GciPrecheck::NonConvergent => {
                    violations.push(Violation::hard(
                        "CFD_GCI_NON_MONOTONIC",
                        "Three-grid study is non-convergent (coarse-medium delta <= medium-fine delta).",
                    ));
                }
                GciPrecheck::ComputeOrder => {
                    let eps21 = (gci.fine - gci.medium).abs();
                    let eps32 = (gci.medium - gci.coarse).abs();
                    let r = gci.refinement_ratio_r;
                    let p = (eps32 / eps21).ln() / r.ln();
                    let denom = (r.powf(p) - 1.0).max(1.0e-6);
                    let gci_fine_pct =
                        100.0 * self.config.safety_factor_fs * (eps21 / gci.fine.abs().max(1.0e-12))
                            / denom;
                    metrics.push(("roache_observed_order_p".to_string(), p));
                    metrics.push(("roache_gci_fine_pct".to_string(), gci_fine_pct));
                    if !cfd_scalar_metric_ok(gci_fine_pct, 0.0, self.config.max_gci_fine_pct) {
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

    #[test]
    fn test_native_openfoam_postprocessing_gci_and_flux_pair() {
        let pp_c = "# Time\tmag(U)\n0.0\t0.000000\n0.5\t0.18212041\n";
        let pp_m = "# Time\tmag(U)\n0.0\t0.000000\n0.5\t0.18659118\n";
        let pp_f = "# Time\tmag(U)\n0.0\t0.000000\n0.5\t0.18807931\n";
        let flux_in = "# Time\tsum(phi)\n0.5\t-0.012500\n";
        let flux_out = "# Time\tsum(phi)\n0.5\t0.012497\n";
        let solver = "Time = 0.5\nCourant Number mean: 0.12 max: 0.74\nsmoothSolver:  Solving for Ux, Initial residual = 0.001, Final residual = 9.0e-08, No Iterations 3\ntime step continuity errors : sum local = 1.0e-18, global = 5.5e-20, cumulative = 1.0e-19\nEnd\n";

        let rec = verify_cfd_gci_native(
            pp_c,
            pp_m,
            pp_f,
            2.0,
            1,
            Some(solver),
            Some(flux_in),
            Some(flux_out),
            CfdContractConfig {
                require_solver_end: true,
                ..CfdContractConfig::default()
            },
        );
        assert!(rec.passed, "Expected native GCI pass: {:?}", rec.violations);
        let gci = rec
            .metrics
            .iter()
            .find(|(k, _)| k == "roache_gci_fine_pct")
            .map(|(_, v)| *v)
            .unwrap();
        assert!(gci > 0.45 && gci < 0.55, "Unexpected GCI={}", gci);

        // Vector column `(vx vy vz)` parsing
        let pp_vec = "# Time\tU\n0.5\t(0.3 0.4 0.0)\n";
        let mag = parse_openfoam_postprocessing_last(pp_vec, 1).unwrap();
        assert!((mag - 0.5).abs() < 1e-12);
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    fn proof_cfd_scalar_metric_fail_closed() {
        let v: f64 = kani::any();
        let lo: f64 = 0.0;
        let hi: f64 = kani::any();
        if cfd_scalar_metric_ok(v, lo, hi) {
            assert!(v.is_finite() && hi.is_finite());
            assert!(v >= 0.0 && v <= hi);
        }
    }

    #[kani::proof]
    fn proof_roache_gci_precheck_sound_and_overflow_free() {
        let coarse: f64 = kani::any();
        let medium: f64 = kani::any();
        let fine: f64 = kani::any();
        let r: f64 = kani::any();
        let fs: f64 = kani::any();
        let max_gci: f64 = kani::any();
        let res = evaluate_roache_gci_precheck(coarse, medium, fine, r, fs, max_gci);
        if matches!(res, GciPrecheck::ConvergedExactZero | GciPrecheck::ComputeOrder) {
            assert!(coarse.is_finite() && medium.is_finite() && fine.is_finite());
            assert!(r.is_finite() && r > 1.0);
            assert!(fs.is_finite() && fs > 0.0);
            assert!(max_gci.is_finite() && max_gci >= 0.0);
            assert!((fine >= medium && medium >= coarse) || (fine <= medium && medium <= coarse));
        }
    }

    #[kani::proof]
    fn proof_openfoam_signed_flux_rejects_same_sign_source() {
        let q_in: f64 = kani::any();
        let q_out: f64 = kani::any();
        let max_imb: f64 = kani::any();
        if openfoam_signed_flux_precheck_ok(q_in, q_out, max_imb) {
            assert!(q_in.is_finite() && q_out.is_finite() && max_imb.is_finite() && max_imb >= 0.0);
            if q_in != 0.0 && q_out != 0.0 {
                assert!(q_in.is_sign_positive() != q_out.is_sign_positive());
            }
        }
        // Explicitly confirm same-sign non-zero pairs are always rejected even with huge tolerance
        if q_in.is_finite() && q_out.is_finite() && q_in != 0.0 && q_out != 0.0
            && q_in.is_sign_positive() == q_out.is_sign_positive()
        {
            assert!(!openfoam_signed_flux_precheck_ok(q_in, q_out, max_imb));
        }
    }
}
