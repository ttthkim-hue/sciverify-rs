//! Core contract primitives for Verifier-Gated Invariant Convergence (VGIC).
//!
//! Zero external crate dependencies: compiles cleanly in offline/air-gapped HPC
//! and review environments with sub-millisecond verification latency.

pub mod json;
pub mod sha256;

use std::fmt;
use std::time::Instant;

/// Contract enforcement tier distinguishing hard physical invariants from soft priors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContractTier {
    /// Universal numerical, physical, or cryptographic invariant (strictly fail-closed).
    Tier1Hard,
    /// Empirical domain prior (emits human-review alert without silent deletion).
    Tier2SoftPrior,
}

/// Structured counterexample emitted on contract violation for zero-cost agent rollback.
#[derive(Debug, Clone, PartialEq)]
pub struct Violation {
    pub code: String,
    pub tier: ContractTier,
    pub message: String,
    pub observed: Option<f64>,
    pub threshold: Option<f64>,
    pub unit: Option<String>,
}

impl Violation {
    pub fn hard(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            tier: ContractTier::Tier1Hard,
            message: message.into(),
            observed: None,
            threshold: None,
            unit: None,
        }
    }

    pub fn hard_metric(
        code: impl Into<String>,
        message: impl Into<String>,
        observed: f64,
        threshold: f64,
        unit: impl Into<String>,
    ) -> Self {
        Self {
            code: code.into(),
            tier: ContractTier::Tier1Hard,
            message: message.into(),
            observed: Some(observed),
            threshold: Some(threshold),
            unit: Some(unit.into()),
        }
    }

    pub fn soft(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            tier: ContractTier::Tier2SoftPrior,
            message: message.into(),
            observed: None,
            threshold: None,
            unit: None,
        }
    }
}

/// Machine-auditable deterministic verification receipt.
#[derive(Debug, Clone)]
pub struct GateReceipt {
    pub domain: String,
    pub passed: bool,
    pub reward: f64,
    pub artifact_sha256: String,
    pub elapsed_us: u128,
    pub checks_run: usize,
    pub violations: Vec<Violation>,
    pub warnings: Vec<Violation>,
    pub metrics: Vec<(String, f64)>,
}

impl GateReceipt {
    /// Construct a finalized receipt from collected violations and warnings.
    pub fn finalize(
        domain: impl Into<String>,
        artifact_bytes: &[u8],
        started: Instant,
        checks_run: usize,
        violations: Vec<Violation>,
        warnings: Vec<Violation>,
        metrics: Vec<(String, f64)>,
    ) -> Self {
        let passed = violations.is_empty();
        Self {
            domain: domain.into(),
            passed,
            reward: if passed { 1.0 } else { 0.0 },
            artifact_sha256: sha256::sha256_hex(artifact_bytes),
            elapsed_us: started.elapsed().as_micros(),
            checks_run,
            violations,
            warnings,
            metrics,
        }
    }

    /// Serialize receipt to deterministic compact JSON (zero external serializer deps).
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(512);
        out.push('{');
        out.push_str(&format!("\"domain\":\"{}\",", json_escape(&self.domain)));
        out.push_str(&format!("\"passed\":{},", self.passed));
        out.push_str(&format!("\"reward\":{:.1},", self.reward));
        out.push_str(&format!("\"artifact_sha256\":\"{}\",", self.artifact_sha256));
        out.push_str(&format!("\"elapsed_ms\":{:.4},", (self.elapsed_us as f64) / 1000.0));
        out.push_str(&format!("\"checks_run\":{},", self.checks_run));

        out.push_str("\"metrics\":{");
        for (idx, (k, v)) in self.metrics.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push_str(&format!("\"{}\":{}", json_escape(k), format_json_f64(*v)));
        }
        out.push_str("},\"violations\":[");
        for (idx, v) in self.violations.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            write_violation_json(&mut out, v);
        }
        out.push_str("],\"warnings\":[");
        for (idx, w) in self.warnings.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            write_violation_json(&mut out, w);
        }
        out.push_str("]}");
        out
    }

    /// Emit a minimal RO-Crate 1.1 provenance JSON-LD block anchored to `artifact_sha256`.
    pub fn to_rocrate_json(&self, artifact_name: &str) -> String {
        format!(
            "{{\"@context\":\"https://w3id.org/ro/crate/1.1/context\",\"@graph\":[\
{{\"@id\":\"ro-crate-metadata.json\",\"@type\":\"CreativeWork\",\"conformsTo\":{{\"@id\":\"https://w3id.org/ro/crate/1.1\"}},\"about\":{{\"@id\":\"./\"}}}},\
{{\"@id\":\"./\",\"@type\":\"Dataset\",\"hasPart\":[{{\"@id\":\"{}\"}}]}},\
{{\"@id\":\"{}\",\"@type\":\"File\",\"sha256\":\"{}\",\"sciverifyDomain\":\"{}\",\"sciverifyChecksRun\":{},\"sciverifyReward\":{:.1},\"sciverifyPassed\":{}}}]}}",
            json_escape(artifact_name),
            json_escape(artifact_name),
            self.artifact_sha256,
            json_escape(&self.domain),
            self.checks_run,
            self.reward,
            self.passed
        )
    }
}

fn write_violation_json(out: &mut String, v: &Violation) {
    let tier_str = match v.tier {
        ContractTier::Tier1Hard => "tier1_hard",
        ContractTier::Tier2SoftPrior => "tier2_soft_prior",
    };
    out.push('{');
    out.push_str(&format!("\"code\":\"{}\",", json_escape(&v.code)));
    out.push_str(&format!("\"tier\":\"{}\",", tier_str));
    out.push_str(&format!("\"message\":\"{}\"", json_escape(&v.message)));
    if let Some(obs) = v.observed {
        if obs.is_finite() {
            out.push_str(&format!(",\"observed\":{}", format_json_f64(obs)));
        }
    }
    if let Some(thr) = v.threshold {
        if thr.is_finite() {
            out.push_str(&format!(",\"threshold\":{}", format_json_f64(thr)));
        }
    }
    if let Some(ref u) = v.unit {
        out.push_str(&format!(",\"unit\":\"{}\"", json_escape(u)));
    }
    out.push('}');
}

/// Line- and token-level guard for non-finite IEEE-754 tokens and Fortran fixed-width overflow
/// masks (`******`). Avoids false positives on chemical formulas (`NaNO3`), decorative horizontal
/// asterisk banners (`************`), and VASP's benign static-run Nosé-thermostat header.
pub fn has_non_finite_token(text: &str) -> bool {
    // Fast prefilter: skip line/token splitting completely when no candidate marker exists.
    if !text.contains("NaN")
        && !text.contains("nan")
        && !text.contains("NAN")
        && !text.contains("Inf")
        && !text.contains("inf")
        && !text.contains("INF")
        && !text.contains("******")
    {
        return false;
    }
    for line in text.lines() {
        if !line.contains("NaN")
            && !line.contains("nan")
            && !line.contains("NAN")
            && !line.contains("Inf")
            && !line.contains("inf")
            && !line.contains("INF")
            && !line.contains("******")
        {
            continue;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        // Ignore pure decorative separator/banner lines (e.g., ORCA/VASP `**************`)
        if trimmed
            .bytes()
            .all(|b| matches!(b, b'*' | b'-' | b'=' | b' ' | b'#' | b'/' | b'\\' | b'+'))
        {
            continue;
        }
        // Ignore VASP's benign unused Nosé-thermostat header printed on static (non-MD) runs
        if trimmed.contains("Nose-frequenzy") && trimmed.contains("period in steps") {
            continue;
        }
        let hit = trimmed
            .split(|c: char| {
                c.is_whitespace()
                    || matches!(c, '=' | ':' | ',' | ';' | '(' | ')' | '[' | ']' | '{' | '}')
            })
            .any(|tok| {
                let t = tok.trim_matches(|c: char| {
                    !c.is_alphanumeric() && c != '-' && c != '+' && c != '*'
                });
                matches!(
                    t,
                    "NaN" | "nan" | "NAN" | "-NaN" | "+NaN" | "Inf" | "inf" | "INF" | "-Inf"
                        | "+Inf" | "-inf" | "+inf" | "Infinity" | "-Infinity" | "+Infinity"
                ) || ((6..=16).contains(&t.len()) && t.bytes().all(|b| b == b'*'))
            });
        if hit {
            return true;
        }
    }
    false
}

fn format_json_f64(v: f64) -> String {
    if !v.is_finite() {
        return "null".to_string();
    }
    if v == 0.0 {
        return "0.0".to_string();
    }
    let av = v.abs();
    if av < 1.0e-3 || av >= 1.0e9 {
        format!("{:.6e}", v)
    } else {
        format!("{:.6}", v)
    }
}

pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

/// Generic trait implemented by every deterministic scientific domain verifier.
pub trait VerifierGate<Input> {
    fn domain_name(&self) -> &'static str;
    fn verify(&self, input: &Input) -> GateReceipt;
}

impl fmt::Display for GateReceipt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "[{}] {} ({:.4} ms, {} violations, sha256={}..)",
            self.domain,
            if self.passed { "PASS" } else { "FAIL" },
            (self.elapsed_us as f64) / 1000.0,
            self.violations.len(),
            &self.artifact_sha256[..12]
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rocrate_and_header_safe_non_finite_guard() {
        let receipt = GateReceipt::finalize(
            "dft_pwscf",
            b"JOB DONE.\n",
            Instant::now(),
            7,
            vec![],
            vec![],
            vec![
                ("total_energy_ry".to_string(), -15.8421),
                ("final_residual".to_string(), 9.05685e-8),
            ],
        );
        assert!(receipt.passed);
        assert_eq!(receipt.reward, 1.0);
        let j = receipt.to_json();
        assert!(j.contains("\"domain\":\"dft_pwscf\""));
        assert!(j.contains("\"passed\":true"));
        assert!(j.contains("\"final_residual\":9.056850e-8"), "Expected sci notation, got: {}", j);
        let roc = receipt.to_rocrate_json("pw.out");
        assert!(roc.contains("https://w3id.org/ro/crate/1.1"));
        assert!(roc.contains(&receipt.artifact_sha256));
        assert!(!has_non_finite_token("******************\nestimated Nose-frequenzy = 0.00 period in steps =******\nNaNO3\n"));
        assert!(has_non_finite_token("total energy = ****** Ry\n"));
    }
}
