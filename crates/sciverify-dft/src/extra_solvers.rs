//! Deterministic Tier-1 contract verifiers for VASP, ORCA, and LAMMPS (v0.3.0).
//!
//! Physics-aware state machines handling per-ionic-step VASP electronic convergence,
//! ORCA transition-state (`expected_imaginary_modes`) vs ground-state spectra,
//! and LAMMPS multi-block (`minimize` + `run`) and ensemble-aware (`NVE`/`NVT`/`NPT`) drift.

use sciverify_core::{has_non_finite_token, hypot3, line_has_non_finite_token, nan_safe_max, nan_safe_min, GateReceipt, VerifierGate, Violation};
use std::time::Instant;

// Non-finite check delegated directly to sciverify_core::has_non_finite_token (SWAR single-pass).

// ============================================================================
// 1. VASP (OUTCAR / OSZICAR)
// ============================================================================

#[derive(Debug, Clone)]
pub struct VaspContractConfig {
    pub max_force_ev_a: f64,
    pub require_termination: bool,
    pub require_ionic_convergence: bool,
}

impl VaspContractConfig {
    pub fn is_valid(&self) -> bool {
        self.max_force_ev_a.is_finite() && self.max_force_ev_a >= 0.0
    }
}

impl Default for VaspContractConfig {
    fn default() -> Self {
        Self {
            max_force_ev_a: 0.02,
            require_termination: true,
            require_ionic_convergence: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct VaspInput {
    pub outcar_text: String,
}

#[derive(Debug, Clone, Default)]
pub struct VaspVerifier {
    pub config: VaspContractConfig,
}

impl VaspVerifier {
    pub fn new(config: VaspContractConfig) -> Self {
        Self { config }
    }
}

fn parse_vasp_iteration(trimmed: &str) -> Option<(usize, usize)> {
    // Matches e.g. "--- Iteration      2(  15) ---" or "Iteration      2(  15)"
    let idx = trimmed.find("Iteration")?;
    let rest = trimmed[idx + "Iteration".len()..].trim_start();
    let open = rest.find('(')?;
    let close = rest[open + 1..].find(')')?;
    let ionic = rest[..open].trim().parse::<usize>().ok()?;
    let elec = rest[open + 1..open + 1 + close].trim().parse::<usize>().ok()?;
    Some((ionic, elec))
}

impl VerifierGate<VaspInput> for VaspVerifier {
    fn domain_name(&self) -> &'static str {
        "dft_vasp"
    }

    fn verify(&self, input: &VaspInput) -> GateReceipt {
        let started = Instant::now();
        let mut violations = Vec::new();
        let mut warnings = Vec::new();
        let mut metrics = Vec::new();
        let mut checks_run = 0usize;

        let text = &input.outcar_text;
        let saw_nan = has_non_finite_token(text);
        let mut saw_term = false;

        let mut any_ediff_reached = false;
        let mut current_step_ediff = false;
        let mut current_ionic_step: Option<usize> = None;
        let mut ionic_steps_seen: usize = 0;
        let mut intermediate_scf_failures: usize = 0;
        let mut nelm_limit: Option<usize> = None;
        let mut last_step_max_elec: usize = 0;
        let mut saw_fatal_error = false;
        let mut reached_required_accuracy = false;

        let mut last_toten: Option<f64> = None;
        let mut max_force: Option<f64> = None;
        let mut in_force_block = false;

        for line in text.lines() {
            let t = line.trim();
            if t.is_empty() {
                continue;
            }
            if in_force_block {
                if t.starts_with("----") {
                    continue;
                }
                let mut it = t.split_whitespace();
                let first = it.next();
                if first.is_none() {
                    continue;
                }
                let _c1 = it.next();
                let _c2 = it.next();
                if let (Some(s3), Some(s4), Some(s5)) = (it.next(), it.next(), it.next()) {
                    if let (Ok(fx), Ok(fy), Ok(fz)) = (
                        s3.parse::<f64>(),
                        s4.parse::<f64>(),
                        s5.parse::<f64>(),
                    ) {
                        let fnorm = hypot3(fx, fy, fz);
                        max_force = Some(nan_safe_max(max_force.unwrap_or(0.0), fnorm));
                        continue;
                    } else {
                        in_force_block = false;
                    }
                } else {
                    in_force_block = false;
                }
            }
            if t.len() < 8 {
                continue;
            }
            let b0 = t.as_bytes()[0];
            match b0 {
                b'V' => {
                    if !saw_term && t.starts_with("Voluntary context switches:") {
                        saw_term = true;
                    } else if t.contains("VERY BAD NEWS! internal error") {
                        saw_fatal_error = true;
                        current_step_ediff = false;
                    }
                }
                b'G' => {
                    if !saw_term && t.starts_with("General timing and accounting") {
                        saw_term = true;
                    }
                }
                b'P' => {
                    if t.starts_with("POSITION") && t.contains("TOTAL-FORCE") {
                        in_force_block = true;
                        max_force = Some(0.0);
                    }
                }
                b'N' => {
                    if t.contains("NELM") && t.contains('=') {
                        if let Some(eq_idx) = t.find('=') {
                            if let Some(tok) = t[eq_idx + 1..].split_whitespace().next() {
                                let clean = tok.trim_end_matches(';');
                                if let Ok(n) = clean.parse::<usize>() {
                                    if n > 0 {
                                        nelm_limit = Some(n);
                                    }
                                }
                            }
                        }
                    }
                }
                b'-' | b'I' => {
                    if t.contains("aborting loop because EDIFF is reached") {
                        any_ediff_reached = true;
                        current_step_ediff = true;
                    } else if let Some((ionic, elec)) = parse_vasp_iteration(t) {
                        if current_ionic_step != Some(ionic) {
                            if current_ionic_step.is_some() && !current_step_ediff {
                                intermediate_scf_failures += 1;
                            }
                            current_ionic_step = Some(ionic);
                            ionic_steps_seen += 1;
                            current_step_ediff = false;
                            last_step_max_elec = elec;
                        } else {
                            last_step_max_elec = last_step_max_elec.max(elec);
                        }
                    }
                }
                b'a' => {
                    if t.contains("aborting loop because EDIFF is reached") {
                        any_ediff_reached = true;
                        current_step_ediff = true;
                    }
                }
                b'E' | b'Z' | b'B' => {
                    if t.contains("EDIFF is not reached")
                        || t.contains("ZBRENT: fatal error")
                        || t.contains("Error EDDDAV")
                        || t.contains("BRIONS problems")
                    {
                        saw_fatal_error = true;
                        current_step_ediff = false;
                    }
                }
                b'r' => {
                    if t.contains("reached required accuracy - stopping structural energy minimisation") {
                        reached_required_accuracy = true;
                    }
                }
                b'f' => {
                    if t.starts_with("free  energy   TOTEN") || t.starts_with("free energy TOTEN") {
                        if let Some(eq_idx) = t.find('=') {
                            if let Some(tok) = t[eq_idx + 1..].split_whitespace().next() {
                                if let Ok(v) = tok.parse::<f64>() {
                                    last_toten = Some(v);
                                }
                            }
                        }
                    }
                }
                _ => {
                    // Rare fallback for indented/prefixed NELM or fatal/abort lines
                    if b0 == b' ' {
                        continue;
                    }
                    if t.len() >= 18 && t.as_bytes()[1] == b' ' && t.contains("NELM") && t.contains('=') {
                        if let Some(eq_idx) = t.find('=') {
                            if let Some(tok) = t[eq_idx + 1..].split_whitespace().next() {
                                if let Ok(n) = tok.trim_end_matches(';').parse::<usize>() {
                                    if n > 0 { nelm_limit = Some(n); }
                                }
                            }
                        }
                    }
                }
            }
        }

        if ionic_steps_seen > 0 {
            metrics.push(("ionic_steps".into(), ionic_steps_seen as f64));
        }
        if let Some(nelm) = nelm_limit {
            metrics.push(("nelm_limit".into(), nelm as f64));
            metrics.push(("last_step_elec_iters".into(), last_step_max_elec as f64));
        }
        metrics.push((
            "ionic_ediffg_reached".into(),
            if reached_required_accuracy { 1.0 } else { 0.0 },
        ));

        if !self.config.is_valid() {
            checks_run += 1;
            violations.push(Violation::hard(
                "VASP_INVALID_CONTRACT_CONFIG",
                "VASP contract configuration contains NaN, Infinity, or negative force bound.",
            ));
        }

        checks_run += 1;
        if saw_nan {
            violations.push(Violation::hard(
                "VASP_NON_FINITE_OUTPUT",
                "VASP OUTCAR contains NaN, Infinity, or Fortran overflow token.",
            ));
        }

        checks_run += 1;
        let final_scf_ok = any_ediff_reached && current_step_ediff && !saw_fatal_error;
        if !final_scf_ok {
            violations.push(Violation::hard(
                "VASP_SCF_NOT_CONVERGED",
                "Final electronic SCF step did not reach EDIFF or encountered a fatal solver error.",
            ));
        } else if intermediate_scf_failures > 0 {
            warnings.push(Violation::soft(
                "VASP_INTERMEDIATE_SCF_RETRY",
                "An earlier ionic step hit NELM before subsequent electronic convergence recovery.",
            ));
        }

        checks_run += 1;
        match last_toten {
            Some(e) if e.is_finite() => metrics.push(("toten_ev".into(), e)),
            _ => violations.push(Violation::hard(
                "VASP_MISSING_TOTAL_ENERGY",
                "Missing finite TOTEN energy.",
            )),
        }

        if let Some(mf) = max_force {
            checks_run += 1;
            metrics.push(("max_force_ev_a".into(), mf));
            if !mf.is_finite() || mf < 0.0 || !self.config.is_valid() || mf > self.config.max_force_ev_a {
                violations.push(Violation::hard_metric(
                    "VASP_RESIDUAL_FORCE_EXCEEDED",
                    "Max atomic force exceeds VASP relaxation threshold.",
                    mf,
                    self.config.max_force_ev_a,
                    "eV/A",
                ));
            }
        }

        if self.config.require_ionic_convergence && ionic_steps_seen > 1 {
            checks_run += 1;
            if !reached_required_accuracy {
                violations.push(Violation::hard(
                    "VASP_IONIC_NOT_CONVERGED",
                    "VASP ionic relaxation did not reach EDIFFG required accuracy.",
                ));
            }
        }

        if self.config.require_termination {
            checks_run += 1;
            if !saw_term {
                violations.push(Violation::hard(
                    "VASP_INCOMPLETE_RUN",
                    "Missing VASP timing/termination footer.",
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

// ============================================================================
// 2. ORCA (Quantum Chemistry — Ground-State & Transition-State Aware)
// ============================================================================

#[derive(Debug, Clone)]
pub struct OrcaContractConfig {
    pub min_freq_cm1: f64,
    pub expected_imaginary_modes: usize,
    pub auto_detect_ts: bool,
}

impl OrcaContractConfig {
    pub fn is_valid(&self) -> bool {
        self.min_freq_cm1.is_finite()
    }
}

impl Default for OrcaContractConfig {
    fn default() -> Self {
        Self {
            min_freq_cm1: -10.0,
            expected_imaginary_modes: 0,
            auto_detect_ts: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct OrcaInput {
    pub orca_out_text: String,
}

#[derive(Debug, Clone, Default)]
pub struct OrcaVerifier {
    pub config: OrcaContractConfig,
}

impl OrcaVerifier {
    pub fn new(config: OrcaContractConfig) -> Self {
        Self { config }
    }
}

impl VerifierGate<OrcaInput> for OrcaVerifier {
    fn domain_name(&self) -> &'static str {
        "qchem_orca"
    }

    fn verify(&self, input: &OrcaInput) -> GateReceipt {
        let started = Instant::now();
        let mut violations = Vec::new();
        let mut warnings = Vec::new();
        let mut metrics = Vec::new();
        let mut checks_run = 0usize;

        let text = &input.orca_out_text;
        let saw_nan = has_non_finite_token(text);
        let mut saw_abort = false;
        let mut saw_norm_marker = false;
        let mut needs_opt = false;
        let mut saw_opt_ok = false;

        let mut detected_ts = false;
        let mut saw_shark_auxdens_nan = false;
        let mut last_scf_converged: Option<bool> = None;
        let mut scf_failed_count: usize = 0;
        let mut final_energy: Option<f64> = None;
        let mut in_freq = false;
        let mut current_freqs: Vec<f64> = Vec::new();
        let mut last_freq_block: Vec<f64> = Vec::new();

        for line in text.lines() {
            let t = line.trim();
            if t.len() < 5 {
                continue;
            }
            if in_freq {
                if t.contains("cm**-1") {
                    let rhs = t.split_once(':').map(|(_, rest)| rest).unwrap_or(t);
                    for tok in rhs.split_whitespace() {
                        if let Ok(freq) = tok.parse::<f64>() {
                            current_freqs.push(freq);
                            break;
                        }
                    }
                    continue;
                } else if t.starts_with("NORMAL MODES")
                    || t.starts_with("THERMOCHEMISTRY")
                    || t.starts_with("IR SPECTRUM")
                    || (t.starts_with("----") && !current_freqs.is_empty())
                {
                    if !current_freqs.is_empty() {
                        last_freq_block = current_freqs.clone();
                    }
                    in_freq = false;
                }
            }
            let b0 = t.as_bytes()[0];
            match b0 {
                b'P' => {
                    if t.starts_with("P|") && t.contains('>') && t.contains("...") && t.to_ascii_lowercase().contains("nan") {
                        saw_shark_auxdens_nan = true;
                    }
                }
                b'S' => {
                    if t.contains("SCF CONVERGED AFTER") {
                        last_scf_converged = Some(true);
                    } else if t.contains("SCF NOT CONVERGED") {
                        last_scf_converged = Some(false);
                        scf_failed_count += 1;
                    }
                }
                b'T' => {
                    if !saw_opt_ok && t.contains("THE OPTIMIZATION HAS CONVERGED") {
                        saw_opt_ok = true;
                    } else if !saw_abort && t.contains("The optimization did not converge") {
                        saw_abort = true;
                    } else if t.contains("This wavefunction IS NOT CONVERGED") {
                        last_scf_converged = Some(false);
                        scf_failed_count += 1;
                    } else if !detected_ts && t.to_ascii_lowercase().contains("transition state optimization") {
                        detected_ts = true;
                    }
                }
                b'F' => {
                    if t.starts_with("FINAL SINGLE POINT ENERGY") {
                        if let Some(tok) = t.split_whitespace().last() {
                            if let Ok(v) = tok.parse::<f64>() {
                                final_energy = Some(v);
                            }
                        }
                    }
                }
                b'V' => {
                    if t.starts_with("VIBRATIONAL FREQUENCIES") {
                        in_freq = true;
                        current_freqs.clear();
                    }
                }
                b'O' | b'*' => {
                    if !saw_norm_marker && t.contains("ORCA TERMINATED NORMALLY") {
                        saw_norm_marker = true;
                    } else if !saw_abort && t.contains("ORCA finished by error termination") {
                        saw_abort = true;
                    } else if !saw_opt_ok && t.contains("HURRAY") {
                        saw_opt_ok = true;
                    } else if !saw_abort && t.contains("ABORTING THE RUN") {
                        saw_abort = true;
                    } else if !needs_opt && t.contains("GEOMETRY OPTIMIZATION CYCLE") {
                        needs_opt = true;
                    } else if t.contains("SCF CONVERGED AFTER") {
                        last_scf_converged = Some(true);
                    } else if t.contains("SCF NOT CONVERGED") {
                        last_scf_converged = Some(false);
                        scf_failed_count += 1;
                    }
                }
                b'A' => {
                    if !saw_abort && t.contains("ABORTING THE RUN") {
                        saw_abort = true;
                    }
                }
                b'G' => {
                    if !needs_opt && (t.contains("Geometry Optimization Run") || t.contains("GEOMETRY OPTIMIZATION CYCLE")) {
                        needs_opt = true;
                    }
                }
                b'H' => {
                    if !saw_opt_ok && t.contains("HURRAY") {
                        saw_opt_ok = true;
                    }
                }
                b'!' => {
                    if !detected_ts && t.to_ascii_lowercase().contains("optts") {
                        detected_ts = true;
                    }
                }
                b'|' => {
                    if !detected_ts {
                        let lower = t.to_ascii_lowercase();
                        if lower.contains("optts") || lower.contains("saddle point optimization") || lower.contains("transition state optimization") {
                            detected_ts = true;
                        }
                    }
                }
                b's' | b't' => {
                    if !detected_ts {
                        let lower = t.to_ascii_lowercase();
                        if lower.contains("transition state optimization") || lower.contains("saddle point optimization") {
                            detected_ts = true;
                        }
                    }
                }
                _ => {}
            }
        }
        if !current_freqs.is_empty() {
            last_freq_block = current_freqs;
        }
        let saw_norm = saw_norm_marker && !saw_abort;

        let expected_imag = if self.config.expected_imaginary_modes > 0 {
            self.config.expected_imaginary_modes
        } else if self.config.auto_detect_ts && detected_ts {
            1
        } else {
            0
        };

        if !self.config.is_valid() {
            checks_run += 1;
            violations.push(Violation::hard(
                "ORCA_INVALID_CONTRACT_CONFIG",
                "ORCA contract configuration contains non-finite frequency threshold.",
            ));
        }

        if saw_shark_auxdens_nan {
            warnings.push(Violation::soft(
                "ORCA_BENIGN_SHARK_AUXDENS_NAN",
                "ORCA 6.0 SHARK Auxbasis Hermite Density verbose printout emitted benign '-nan' diagnostic lines.",
            ));
        }
        checks_run += 1;
        if saw_nan {
            violations.push(Violation::hard(
                "ORCA_NON_FINITE_OUTPUT",
                "ORCA output contains NaN, Infinity, or overflow token.",
            ));
        }
        checks_run += 1;
        if !saw_norm {
            violations.push(Violation::hard(
                "ORCA_INCOMPLETE_RUN",
                "Missing ORCA normal termination banner or error termination detected.",
            ));
        }
        checks_run += 1;
        if last_scf_converged != Some(true) {
            violations.push(Violation::hard(
                "ORCA_SCF_NOT_CONVERGED",
                "Final ORCA SCF cycle did not converge.",
            ));
        } else if scf_failed_count > 0 {
            warnings.push(Violation::soft(
                "ORCA_INTERMEDIATE_SCF_RETRY",
                "An intermediate SCF cycle failed before subsequent convergence.",
            ));
        }
        checks_run += 1;
        match final_energy {
            Some(e) if e.is_finite() => metrics.push(("final_energy_eh".into(), e)),
            _ => violations.push(Violation::hard(
                "ORCA_MISSING_ENERGY",
                "Missing finite FINAL SINGLE POINT ENERGY.",
            )),
        }
        if needs_opt {
            checks_run += 1;
            if !saw_opt_ok {
                violations.push(Violation::hard(
                    "ORCA_OPT_NOT_CONVERGED",
                    "ORCA geometry optimization did not converge.",
                ));
            }
        }
        if !last_freq_block.is_empty() {
            checks_run += 1;
            let min_freq = last_freq_block
                .iter()
                .copied()
                .fold(f64::INFINITY, nan_safe_min);
            let any_non_finite_freq = last_freq_block.iter().any(|f| !f.is_finite());
            let imag_count = last_freq_block
                .iter()
                .filter(|&&f| f.is_finite() && f < self.config.min_freq_cm1)
                .count();
            metrics.push(("min_freq_cm1".into(), min_freq));
            metrics.push(("imaginary_mode_count".into(), imag_count as f64));
            metrics.push(("expected_imaginary_modes".into(), expected_imag as f64));
            if any_non_finite_freq {
                violations.push(Violation::hard(
                    "ORCA_NON_FINITE_OUTPUT",
                    "ORCA vibrational frequency block contains NaN or Infinity.",
                ));
            } else if imag_count != expected_imag {
                if expected_imag == 0 {
                    violations.push(Violation::hard_metric(
                        "ORCA_IMAGINARY_FREQUENCY",
                        "Negative/imaginary vibrational mode detected on ground-state minimum.",
                        min_freq,
                        self.config.min_freq_cm1,
                        "cm^-1",
                    ));
                } else {
                    violations.push(Violation::hard_metric(
                        "ORCA_TS_IMAGINARY_MODE_MISMATCH",
                        "Observed imaginary vibrational mode count does not match transition-state contract.",
                        imag_count as f64,
                        expected_imag as f64,
                        "modes",
                    ));
                }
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

// ============================================================================
// 3. LAMMPS (Molecular Dynamics — Multi-Block & Ensemble-Aware)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LammpsEnsemble {
    Auto,
    Nve,
    Nvt,
    Npt,
}

/// Named physics-regime contract profiles for classical and specialized LAMMPS workflows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LammpsRegime {
    /// Strict classical atomic MD (default; fails closed on >5% NVE or >25% NVT/NPT drift, T > 5000 K).
    Classical,
    /// Electron force field (`eff/cut`) plasma/warm-dense-matter dynamics (ceiling 50,000 K).
    PlasmaEff,
    /// Alchemical free-energy perturbation (`v_lambda` / `adapt/fep` Hamiltonian coupling sweep).
    AlchemicalFep,
    /// Coarse-grained nucleic-acid / soft-matter relaxation (`oxDNA3`, `hybrid/overlay`).
    CoarseRelax,
}

impl LammpsRegime {
    pub fn as_str(&self) -> &'static str {
        match self {
            LammpsRegime::Classical => "classical",
            LammpsRegime::PlasmaEff => "plasma-eff",
            LammpsRegime::AlchemicalFep => "alchemical-fep",
            LammpsRegime::CoarseRelax => "coarse-relax",
        }
    }

    pub fn id(&self) -> f64 {
        match self {
            LammpsRegime::Classical => 0.0,
            LammpsRegime::PlasmaEff => 1.0,
            LammpsRegime::AlchemicalFep => 2.0,
            LammpsRegime::CoarseRelax => 3.0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct LammpsContractConfig {
    pub max_rel_energy_drift: f64,
    pub max_thermostatted_tail_drift: f64,
    pub max_temp_k: f64,
    /// Dimensionless reduced-temperature ceiling (`T*`) automatically enforced on `units lj` logs
    /// when `max_temp_k` remains at its default `5000.0` value.
    pub max_temp_lj: f64,
    /// When `false` (`alchemical-fep` or `coarse-relax`), finite total-energy drift is recorded
    /// for observability and exempted with a soft diagnostic warning instead of an ad-hoc cap.
    pub enforce_energy_conservation: bool,
    pub ensemble: LammpsEnsemble,
    pub regime: LammpsRegime,
}

impl LammpsContractConfig {
    /// Construct a regime-calibrated fail-closed LAMMPS contract configuration.
    pub fn from_regime(regime: LammpsRegime) -> Self {
        match regime {
            LammpsRegime::Classical => Self::default(),
            LammpsRegime::PlasmaEff => Self {
                max_rel_energy_drift: 0.05,
                max_thermostatted_tail_drift: 0.25,
                max_temp_k: 50_000.0,
                max_temp_lj: 100.0,
                enforce_energy_conservation: true,
                ensemble: LammpsEnsemble::Auto,
                regime,
            },
            LammpsRegime::AlchemicalFep => Self {
                max_rel_energy_drift: 0.05,
                max_thermostatted_tail_drift: 0.25,
                max_temp_k: 5_000.0,
                max_temp_lj: 100.0,
                enforce_energy_conservation: false,
                ensemble: LammpsEnsemble::Auto,
                regime,
            },
            LammpsRegime::CoarseRelax => Self {
                max_rel_energy_drift: 0.05,
                max_thermostatted_tail_drift: 0.25,
                max_temp_k: 5_000.0,
                max_temp_lj: 100.0,
                enforce_energy_conservation: false,
                ensemble: LammpsEnsemble::Auto,
                regime,
            },
        }
    }

    pub fn is_valid(&self) -> bool {
        self.max_rel_energy_drift.is_finite()
            && self.max_rel_energy_drift >= 0.0
            && self.max_thermostatted_tail_drift.is_finite()
            && self.max_thermostatted_tail_drift >= 0.0
            && self.max_temp_k.is_finite()
            && self.max_temp_k > 0.0
            && self.max_temp_lj.is_finite()
            && self.max_temp_lj > 0.0
    }
}

/// Pure, Kani-verified LAMMPS temperature safety predicate (rejects negative Kelvin & NaN/Inf).
#[inline]
pub fn lammps_temperature_bounds_ok(min_temp_k: f64, max_temp_k: f64, ceiling_k: f64) -> bool {
    min_temp_k.is_finite()
        && max_temp_k.is_finite()
        && ceiling_k.is_finite()
        && ceiling_k > 0.0
        && min_temp_k >= 0.0
        && max_temp_k >= min_temp_k
        && max_temp_k <= ceiling_k
}

/// Pure, Kani-verified LAMMPS relative energy drift predicate (fail-closed on NaN/Inf/bad bound).
#[inline]
pub fn lammps_energy_drift_ok(e_start: f64, e_end: f64, max_bound: f64) -> (bool, f64) {
    if !e_start.is_finite() || !e_end.is_finite() || !max_bound.is_finite() || max_bound < 0.0 {
        return (false, f64::NAN);
    }
    let drift = (e_end - e_start).abs() / e_start.abs().max(1.0);
    let ok = drift.is_finite() && drift >= 0.0 && drift <= max_bound;
    (ok, drift)
}

impl Default for LammpsContractConfig {
    fn default() -> Self {
        Self {
            max_rel_energy_drift: 0.05,
            max_thermostatted_tail_drift: 0.25,
            max_temp_k: 5000.0,
            max_temp_lj: 100.0,
            enforce_energy_conservation: true,
            ensemble: LammpsEnsemble::Auto,
            regime: LammpsRegime::Classical,
        }
    }
}

#[derive(Debug, Clone)]
pub struct LammpsInput {
    pub log_text: String,
}

#[derive(Debug, Clone, Default)]
pub struct LammpsVerifier {
    pub config: LammpsContractConfig,
}

impl LammpsVerifier {
    pub fn new(config: LammpsContractConfig) -> Self {
        Self { config }
    }
}

#[derive(Debug, Clone, Default)]
struct ThermoBlock {
    energies: Vec<f64>,
    temps: Vec<f64>,
    is_minimization: bool,
}

impl VerifierGate<LammpsInput> for LammpsVerifier {
    fn domain_name(&self) -> &'static str {
        "md_lammps"
    }

    fn verify(&self, input: &LammpsInput) -> GateReceipt {
        let started = Instant::now();
        let mut violations = Vec::new();
        let mut warnings = Vec::new();
        let mut metrics = Vec::new();
        let mut checks_run = 0usize;

        let text = &input.log_text;
        let mut saw_nan = false;
        let saw_lost = text.contains("Lost atoms")
            || text.contains("ERROR:")
            || text.contains("Out of range atoms")
            || text.contains("Non-numeric pressure")
            || text.contains("Non-numeric box");
        let saw_done = text.contains("Total wall time:") || text.contains("Loop time of");

        // Auto-detect non-classical physics hints to surface explicit Tier-2 regime guidance
        let hint_plasma_eff = text.contains("eff/cut") || text.contains("nvt/eff") || text.contains("temp/eff");
        let hint_fep = text.contains("adapt/fep") || text.contains("v_lambda");
        let hint_coarse = text.contains("oxdna3") || text.contains("oxdna/") || text.contains("atom_style hybrid bond ellipsoid oxdna");
        if self.config.regime == LammpsRegime::Classical {
            if hint_plasma_eff {
                warnings.push(Violation::soft(
                    "LAMMPS_REGIME_HINT_PLASMA_EFF",
                    "Detected electron force-field (eff/cut) log; re-run with --regime plasma-eff if high-T electron dynamics are expected.",
                ));
            }
            if hint_fep {
                warnings.push(Violation::soft(
                    "LAMMPS_REGIME_HINT_ALCHEMICAL_FEP",
                    "Detected alchemical lambda-sweep (FEP) columns; re-run with --regime alchemical-fep if Hamiltonian coupling drift is expected.",
                ));
            }
            if hint_coarse {
                warnings.push(Violation::soft(
                    "LAMMPS_REGIME_HINT_COARSE_RELAX",
                    "Detected coarse-grained oxDNA3 model; re-run with --regime coarse-relax if macromolecular relaxation drift is expected.",
                ));
            }
        }

        let mut detected_thermostat = false;
        let mut is_lj_units = false;
        let mut e_idx: Option<usize> = None;
        let mut t_idx: Option<usize> = None;
        let mut blocks: Vec<ThermoBlock> = Vec::new();
        let mut cur_block: Option<ThermoBlock> = None;

        for line in text.lines() {
            if !saw_nan && line_has_non_finite_token(line) {
                saw_nan = true;
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let first_b = trimmed.as_bytes()[0];
            if first_b == b'u' || first_b == b'U' {
                let mut uit = trimmed.split_whitespace();
                if uit.next().map(|s| s.eq_ignore_ascii_case("units")) == Some(true) {
                    if let Some(unit_tok) = uit.next() {
                        is_lj_units = unit_tok.eq_ignore_ascii_case("lj");
                    }
                }
            }
            if first_b == b'f' || first_b == b'F' {
                let lower = trimmed.to_ascii_lowercase();
                if lower.starts_with("fix ")
                    && (lower.contains(" nvt")
                        || lower.contains(" npt")
                        || lower.contains(" langevin")
                        || lower.contains(" temp/berendsen")
                        || lower.contains(" temp/csvr")
                        || lower.contains(" temp/rescale")
                        || lower.contains(" hmc")
                        || lower.contains(" gld")
                        || lower.contains(" gle"))
                {
                    detected_thermostat = true;
                }
            }
            if trimmed.starts_with("Minimization stats:") || trimmed.starts_with("Stopping criterion") {
                if let Some(last) = blocks.last_mut() {
                    last.is_minimization = true;
                }
                continue;
            }
            if trimmed.starts_with("Step") {
                let mut it = trimmed.split_whitespace();
                if it.next() == Some("Step") {
                    if let Some(prev) = cur_block.take() {
                        if !prev.energies.is_empty() || !prev.temps.is_empty() {
                            blocks.push(prev);
                        }
                    }
                    e_idx = None;
                    t_idx = None;
                    for (idx, col) in it.enumerate() {
                        if col == "TotEng" {
                            e_idx = Some(idx + 1);
                        } else if col == "Temp" {
                            t_idx = Some(idx + 1);
                        }
                    }
                    cur_block = Some(ThermoBlock::default());
                    continue;
                }
            }
            if trimmed.starts_with("Loop") {
                if trimmed.split_whitespace().next() == Some("Loop") {
                    e_idx = None;
                    t_idx = None;
                    if let Some(prev) = cur_block.take() {
                        if !prev.energies.is_empty() || !prev.temps.is_empty() {
                            blocks.push(prev);
                        }
                    }
                    continue;
                }
            }
            if (first_b.is_ascii_digit() || first_b == b'-') && (e_idx.is_some() || t_idx.is_some()) {
                if let Some(ref mut blk) = cur_block {
                    let mut it = trimmed.split_whitespace();
                    if let Some(c0) = it.next() {
                        if c0.parse::<i64>().is_ok() {
                            let need_max = e_idx.unwrap_or(0).max(t_idx.unwrap_or(0));
                            for idx in 1..=need_max {
                                let Some(tok) = it.next() else { break };
                                if Some(idx) == e_idx {
                                    if let Ok(ev) = tok.parse::<f64>() {
                                        blk.energies.push(ev);
                                    }
                                }
                                if Some(idx) == t_idx {
                                    if let Ok(tv) = tok.parse::<f64>() {
                                        blk.temps.push(tv);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if let Some(prev) = cur_block.take() {
            if !prev.energies.is_empty() || !prev.temps.is_empty() {
                blocks.push(prev);
            }
        }

        let effective_thermostat = match self.config.ensemble {
            LammpsEnsemble::Nve => false,
            LammpsEnsemble::Nvt | LammpsEnsemble::Npt => true,
            LammpsEnsemble::Auto => detected_thermostat,
        };

        // Select final non-minimization production block (fallback to last block if all are min)
        let prod_block = blocks
            .iter()
            .rev()
            .find(|b| !b.is_minimization)
            .or_else(|| blocks.last());

        metrics.push(("n_thermo_blocks".into(), blocks.len() as f64));
        metrics.push((
            "thermostatted_ensemble".into(),
            if effective_thermostat { 1.0 } else { 0.0 },
        ));
        metrics.push(("lammps_regime_id".into(), self.config.regime.id()));
        metrics.push(("lammps_units_lj".into(), if is_lj_units { 1.0 } else { 0.0 }));
        metrics.push((
            "energy_conservation_checked".into(),
            if self.config.enforce_energy_conservation { 1.0 } else { 0.0 },
        ));
        if !self.config.enforce_energy_conservation {
            warnings.push(Violation::soft(
                "LAMMPS_ENERGY_CONSERVATION_EXEMPT_REGIME",
                "Total-energy conservation bound is exempted for this non-conservative regime (alchemical-fep / coarse-relax); finite thermo, lost-atom, footer, and temperature checks remain hard-enforced.",
            ));
        }

        if !self.config.is_valid() {
            checks_run += 1;
            violations.push(Violation::hard(
                "LAMMPS_INVALID_CONTRACT_CONFIG",
                "LAMMPS contract configuration contains NaN, Infinity, or non-positive threshold.",
            ));
        }

        checks_run += 1;
        if saw_nan {
            violations.push(Violation::hard(
                "LAMMPS_NON_FINITE_OUTPUT",
                "LAMMPS log contains NaN, Infinity, or overflow token.",
            ));
        }
        checks_run += 1;
        if saw_lost || !saw_done {
            violations.push(Violation::hard(
                "LAMMPS_INCOMPLETE_OR_LOST_ATOMS",
                "LAMMPS aborted, lost atoms, or missed wall-time footer.",
            ));
        }
        if let Some(blk) = prod_block {
            if blk.energies.len() >= 2 {
                checks_run += 1;
                let (e_start, e_end, bound) = if effective_thermostat && blk.energies.len() >= 8 {
                    // Compare Q3 vs Q4 window averages in canonical ensembles to separate true drift from thermal noise
                    let n = blk.energies.len();
                    let q2 = n / 2;
                    let q3 = (3 * n) / 4;
                    let mean_q3 = blk.energies[q2..q3].iter().sum::<f64>() / (q3 - q2) as f64;
                    let mean_q4 = blk.energies[q3..n].iter().sum::<f64>() / (n - q3) as f64;
                    (mean_q3, mean_q4, self.config.max_thermostatted_tail_drift)
                } else if effective_thermostat && blk.energies.len() >= 4 {
                    let mid = blk.energies.len() / 2;
                    (
                        blk.energies[mid],
                        *blk.energies.last().unwrap(),
                        self.config.max_thermostatted_tail_drift,
                    )
                } else {
                    (
                        blk.energies[0],
                        *blk.energies.last().unwrap(),
                        self.config.max_rel_energy_drift,
                    )
                };
                let (drift_ok, drift) = lammps_energy_drift_ok(e_start, e_end, bound);
                metrics.push(("rel_energy_drift".into(), drift));
                if self.config.enforce_energy_conservation {
                    if !drift_ok {
                        violations.push(Violation::hard_metric(
                            "LAMMPS_ENERGY_DRIFT_EXCEEDED",
                            "Total energy drift exceeds thermodynamic stability bound.",
                            drift,
                            bound,
                            "rel",
                        ));
                    }
                } else if !drift.is_finite() {
                    violations.push(Violation::hard_metric(
                        "LAMMPS_ENERGY_DRIFT_EXCEEDED",
                        "Computed relative energy drift is non-finite even in a non-conservative regime.",
                        drift,
                        bound,
                        "rel",
                    ));
                }
            }
            if !blk.temps.is_empty() {
                checks_run += 1;
                let min_temp = blk
                    .temps
                    .iter()
                    .copied()
                    .fold(f64::INFINITY, nan_safe_min);
                let max_temp = blk
                    .temps
                    .iter()
                    .copied()
                    .fold(f64::NEG_INFINITY, nan_safe_max);
                metrics.push(("max_temp_k".into(), max_temp));
                if is_lj_units {
                    metrics.push(("max_temp_reduced".into(), max_temp));
                }
                let (temp_ceiling, temp_unit) =
                    if is_lj_units && (self.config.max_temp_k - 5000.0).abs() < 1.0e-9 {
                        (self.config.max_temp_lj, "T*")
                    } else {
                        (self.config.max_temp_k, "K")
                    };
                if !min_temp.is_finite() || min_temp < 0.0 {
                    violations.push(Violation::hard_metric(
                        "LAMMPS_INVALID_TEMPERATURE",
                        "MD temperature is negative or non-finite.",
                        min_temp,
                        0.0,
                        temp_unit,
                    ));
                } else if !lammps_temperature_bounds_ok(min_temp, max_temp, temp_ceiling) {
                    violations.push(Violation::hard_metric(
                        "LAMMPS_TEMPERATURE_BLOWUP",
                        "MD temperature exceeds physical ceiling.",
                        max_temp,
                        temp_ceiling,
                        temp_unit,
                    ));
                }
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
