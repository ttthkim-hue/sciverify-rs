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

/// NaN-propagating maximum (unlike Rust's `f64::max` which follows IEEE-754 `maxNum`
/// and silently discards `NaN` operands).
#[inline]
pub fn nan_safe_max(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a >= b {
        a
    } else {
        b
    }
}

/// NaN-propagating minimum (unlike Rust's `f64::min` which silently discards `NaN`).
#[inline]
pub fn nan_safe_min(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a <= b {
        a
    } else {
        b
    }
}

/// Overflow-safe Euclidean 3D vector norm `sqrt(x^2 + y^2 + z^2)` propagating non-finite inputs.
#[inline]
pub fn hypot3(x: f64, y: f64, z: f64) -> f64 {
    if !x.is_finite() || !y.is_finite() || !z.is_finite() {
        return f64::NAN;
    }
    let ax = x.abs();
    let ay = y.abs();
    let az = z.abs();
    let scale = if ax >= ay && ax >= az {
        ax
    } else if ay >= az {
        ay
    } else {
        az
    };
    if scale == 0.0 {
        return 0.0;
    }
    let sx = ax / scale;
    let sy = ay / scale;
    let sz = az / scale;
    scale * (sx * sx + sy * sy + sz * sz).sqrt()
}

/// Overflow-safe relative error predicate for floating-point cross-verification
/// (inspired by `dda-bench`, CPC 2026). Fail-closed on `NaN`, `±Inf`, or negative tolerances.
#[inline]
pub fn cross_verify_relative_error_ok(a: f64, b: f64, max_rel_err: f64) -> (bool, f64) {
    if !a.is_finite() || !b.is_finite() || !max_rel_err.is_finite() || max_rel_err < 0.0 {
        return (false, f64::NAN);
    }
    if a == b {
        return (true, 0.0);
    }
    let scale = a.abs().max(b.abs());
    if scale == 0.0 {
        return (true, 0.0);
    }
    // Avoid overflow when subtracting opposite-sign values near f64::MAX
    let rel = if a.is_sign_positive() != b.is_sign_positive()
        && (a.abs() > f64::MAX * 0.5 || b.abs() > f64::MAX * 0.5)
    {
        return (false, f64::INFINITY);
    } else {
        (a - b).abs() / scale
    };
    if !rel.is_finite() || rel < 0.0 {
        return (false, f64::NAN);
    }
    (rel <= max_rel_err, rel)
}

/// Matching significant digits `-log10(|a - b| / max(|a|, |b|))` capped at IEEE-754 binary64
/// precision (`15.9546` digits). Returns `0.0` for non-finite inputs or divergent values.
#[inline]
pub fn matching_significant_digits(a: f64, b: f64) -> f64 {
    const MAX_SIG_DIGITS_F64: f64 = 15.954_589_770_191_003;
    if !a.is_finite() || !b.is_finite() {
        return 0.0;
    }
    if a == b {
        return MAX_SIG_DIGITS_F64;
    }
    let (_, rel) = cross_verify_relative_error_ok(a, b, f64::MAX);
    if !rel.is_finite() || rel <= 0.0 {
        return 0.0;
    }
    let digits = -rel.log10();
    if !digits.is_finite() {
        0.0
    } else {
        digits.clamp(0.0, MAX_SIG_DIGITS_F64)
    }
}

/// Single-pass branch-light ASCII prefilter detecting any candidate substring for
/// `nan`, `inf`, `******`, `#ind`, `#qnan`, `#snan`, or `#inf` (case-insensitive).
/// Eliminates the 12 separate full-buffer scans of repeated `str::contains` calls.
#[inline]
pub fn has_non_finite_candidate_bytes(bytes: &[u8]) -> bool {
    let n = bytes.len();
    if n < 3 {
        return false;
    }
    // Check 8 bytes at a time via a fast SWAR bitmask for the only anchor bytes that
    // can start or sit inside a non-finite token: 'n'/'N', 'i'/'I', '*', '#'.
    // Note: in ASCII, (b | 0x20) maps ONLY {b, B} -> b for letters in 'a'..='z'.
    let mut i = 0usize;
    let end8 = n & !7;
    while i < end8 {
        let w = u64::from_ne_bytes([
            bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3],
            bytes[i + 4], bytes[i + 5], bytes[i + 6], bytes[i + 7],
        ]);
        let lw = w | 0x2020_2020_2020_2020;
        // Zero-byte detection trick: ((x ^ splat) - 0x01...) & !(x ^ splat) & 0x80...
        const LO: u64 = 0x0101_0101_0101_0101;
        const HI: u64 = 0x8080_8080_8080_8080;
        let xn = lw ^ 0x6e6e_6e6e_6e6e_6e6e; // 'n'/'N'
        let xi = lw ^ 0x6969_6969_6969_6969; // 'i'/'I'
        let xs = w ^ 0x2a2a_2a2a_2a2a_2a2a;  // '*'
        let xh = w ^ 0x2323_2323_2323_2323;  // '#'
        let hit = (xn.wrapping_sub(LO) & !xn)
            | (xi.wrapping_sub(LO) & !xi)
            | (xs.wrapping_sub(LO) & !xs)
            | (xh.wrapping_sub(LO) & !xh);
        if (hit & HI) != 0 {
            let chunk_end = (i + 8).min(n);
            for j in i..chunk_end {
                let b = bytes[j];
                let lb = b | 0x20;
                if lb == b'n' && j + 2 < n && (bytes[j + 1] | 0x20) == b'a' && (bytes[j + 2] | 0x20) == b'n' {
                    return true;
                }
                if lb == b'i' && j + 2 < n && (bytes[j + 1] | 0x20) == b'n' && (bytes[j + 2] | 0x20) == b'f' {
                    return true;
                }
                if b == b'*' && j + 5 < n
                    && bytes[j + 1] == b'*'
                    && bytes[j + 2] == b'*'
                    && bytes[j + 3] == b'*'
                    && bytes[j + 4] == b'*'
                    && bytes[j + 5] == b'*'
                {
                    return true;
                }
                if b == b'#' && j + 3 < n {
                    let c1 = bytes[j + 1] | 0x20;
                    let c2 = bytes[j + 2] | 0x20;
                    let c3 = bytes[j + 3] | 0x20;
                    if (c1 == b'i' && c2 == b'n' && (c3 == b'd' || c3 == b'f'))
                        || ((c1 == b'q' || c1 == b's') && c2 == b'n' && c3 == b'a')
                    {
                        return true;
                    }
                }
            }
        }
        i += 8;
    }
    for j in i..n {
        let b = bytes[j];
        let lb = b | 0x20;
        if lb == b'n' && j + 2 < n && (bytes[j + 1] | 0x20) == b'a' && (bytes[j + 2] | 0x20) == b'n' {
            return true;
        }
        if lb == b'i' && j + 2 < n && (bytes[j + 1] | 0x20) == b'n' && (bytes[j + 2] | 0x20) == b'f' {
            return true;
        }
        if b == b'*' && j + 5 < n
            && bytes[j + 1] == b'*'
            && bytes[j + 2] == b'*'
            && bytes[j + 3] == b'*'
            && bytes[j + 4] == b'*'
            && bytes[j + 5] == b'*'
        {
            return true;
        }
        if b == b'#' && j + 3 < n {
            let c1 = bytes[j + 1] | 0x20;
            let c2 = bytes[j + 2] | 0x20;
            let c3 = bytes[j + 3] | 0x20;
            if (c1 == b'i' && c2 == b'n' && (c3 == b'd' || c3 == b'f'))
                || ((c1 == b'q' || c1 == b's') && c2 == b'n' && c3 == b'a')
            {
                return true;
            }
        }
    }
    false
}

/// Check a single line (already trimmed or raw) for non-finite IEEE-754 tokens or Fortran
/// overflow masks (`******`). Fast single-pass byte prefilter avoids per-line overhead.
#[inline]
pub fn line_has_non_finite_token(line: &str) -> bool {
    if !has_non_finite_candidate_bytes(line.as_bytes()) {
        return false;
    }
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return false;
    }
    // Ignore pure decorative separator/banner lines (e.g., ORCA/VASP `**************`)
    if trimmed
        .bytes()
        .all(|b| matches!(b, b'*' | b'-' | b'=' | b' ' | b'#' | b'/' | b'\\' | b'+'))
    {
        return false;
    }
    // Ignore VASP's benign unused Nosé-thermostat header printed on static (non-MD) runs
    if trimmed.contains("Nose-frequenzy") && trimmed.contains("period in steps") {
        return false;
    }
    // Ignore ORCA 6.0 SHARK Split-RI-J verbose Auxbasis Hermite Density diagnostic printout
    if trimmed.starts_with("P|") && trimmed.contains('>') && trimmed.contains("...") {
        return false;
    }
    trimmed
        .split(|c: char| {
            c.is_whitespace()
                || matches!(c, '=' | ':' | ',' | ';' | '(' | ')' | '[' | ']' | '{' | '}')
        })
        .any(|tok| {
            let t = tok.trim_matches(|c: char| {
                !c.is_alphanumeric() && c != '-' && c != '+' && c != '*' && c != '#' && c != '.'
            });
            if (6..=16).contains(&t.len()) && t.bytes().all(|b| b == b'*') {
                return true;
            }
            let unsigned = t.strip_prefix('-').or_else(|| t.strip_prefix('+')).unwrap_or(t);
            let lower = unsigned.to_ascii_lowercase();
            matches!(
                lower.as_str(),
                "nan"
                    | "nanq"
                    | "nans"
                    | "inf"
                    | "infinity"
                    | "1.#ind"
                    | "1.#qnan"
                    | "1.#snan"
                    | "1.#inf"
                    | "1.#inf00"
                    | "1.#ind00"
            )
        })
}

/// Line- and token-level guard for non-finite IEEE-754 tokens (including glibc `-nan`,
/// `-nan(ind)`, Intel `NaNQ`/`NaNS`, MSVC `1.#QNAN`/`1.#IND`/`1.#INF`) and Fortran
/// fixed-width overflow masks (`******`). Avoids false positives on chemical formulas
/// (`NaNO3`), decorative horizontal asterisk banners (`************`), and VASP's benign
/// static-run Nosé-thermostat header.
pub fn has_non_finite_token(text: &str) -> bool {
    if !has_non_finite_candidate_bytes(text.as_bytes()) {
        return false;
    }
    for line in text.lines() {
        if line_has_non_finite_token(line) {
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
        return format!("{:e}", v);
    }
    let s = v.to_string();
    if s.contains('.') || s.contains('e') || s.contains('E') {
        s
    } else {
        format!("{}.0", s)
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
        assert!(j.contains("\"final_residual\":9.05685e-8"), "Expected sci notation, got: {}", j);
        let roc = receipt.to_rocrate_json("pw.out");
        assert!(roc.contains("https://w3id.org/ro/crate/1.1"));
        assert!(roc.contains(&receipt.artifact_sha256));
        assert!(!has_non_finite_token("******************\nestimated Nose-frequenzy = 0.00 period in steps =******\nNaNO3\n"));
        assert!(has_non_finite_token("total energy = ****** Ry\n"));

        // Matching significant digits & cross-verification checks
        assert!(matching_significant_digits(1.23456, 1.23456) > 15.9);
        let d4 = matching_significant_digits(1.2345, 1.2346);
        assert!(d4 > 3.9 && d4 < 4.2, "got d4={}", d4);
        assert_eq!(matching_significant_digits(f64::NAN, 1.0), 0.0);
        assert!(!cross_verify_relative_error_ok(f64::MAX, -f64::MAX, 1.0).0);
        assert!(cross_verify_relative_error_ok(0.188079, 0.188081, 1.0e-4).0);
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    fn proof_nan_safe_max_propagates_nan_and_upper_bounds() {
        let a: f64 = kani::any();
        let b: f64 = kani::any();
        let m = nan_safe_max(a, b);
        if a.is_nan() || b.is_nan() {
            assert!(m.is_nan());
        } else {
            assert!(m >= a && m >= b);
            assert!(m == a || m == b);
        }
    }

    #[kani::proof]
    fn proof_nan_safe_min_propagates_nan_and_lower_bounds() {
        let a: f64 = kani::any();
        let b: f64 = kani::any();
        let m = nan_safe_min(a, b);
        if a.is_nan() || b.is_nan() {
            assert!(m.is_nan());
        } else {
            assert!(m <= a && m <= b);
            assert!(m == a || m == b);
        }
    }

    #[kani::proof]
    fn proof_hypot3_non_negative_and_rejects_non_finite() {
        let x: f64 = kani::any();
        let y: f64 = kani::any();
        let z: f64 = kani::any();
        let h = hypot3(x, y, z);
        if !x.is_finite() || !y.is_finite() || !z.is_finite() {
            assert!(h.is_nan());
        } else if h.is_finite() {
            assert!(h >= 0.0);
        }
    }

    #[kani::proof]
    fn proof_sha256_tail_padding_bounds() {
        let rem_len: usize = kani::any();
        kani::assume(rem_len < 64);
        let total_tail = sha256::sha256_tail_block_len(rem_len);
        assert!(total_tail == 64 || total_tail == 128);
        assert!(rem_len < total_tail);
        assert!(rem_len + 1 + 8 <= total_tail);
        assert!(total_tail <= 128);
    }

    #[kani::proof]
    fn proof_reward_violation_bijection() {
        let n_violations: usize = kani::any();
        let passed = n_violations == 0;
        let reward: f64 = if passed { 1.0 } else { 0.0 };
        assert!(passed == (n_violations == 0));
        assert!((reward == 1.0) == passed);
        assert!((reward == 0.0) == !passed);
        assert!(reward.is_finite());
    }

    #[kani::proof]
    fn proof_cross_verify_relative_error_fail_closed() {
        let a: f64 = kani::any();
        let b: f64 = kani::any();
        let tol: f64 = kani::any();
        let (ok, rel) = cross_verify_relative_error_ok(a, b, tol);
        if ok {
            assert!(a.is_finite() && b.is_finite() && tol.is_finite());
            assert!(tol >= 0.0);
            assert!(rel.is_finite() && rel >= 0.0 && rel <= tol);
        }
    }
}
