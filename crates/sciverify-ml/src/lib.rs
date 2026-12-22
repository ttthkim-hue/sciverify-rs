//! Deterministic scientific ML and claim-to-artifact parity contract verifier.
//!
//! Enforces Tier-1 invariants:
//! 1. Strict group-split disjointness (`train_groups ∩ val_groups == ∅`)
//! 2. Prediction array finiteness (zero `NaN` / `±Inf`, non-empty)
//! 3. Three-way numerical parity (`artifact_metric == table_metric == prose_metric` within `parity_tol`)
//! 4. Cryptographic artifact manifest integrity (`sha256(payload) == declared_sha256`)

use sciverify_core::{sha256::sha256_hex, GateReceipt, VerifierGate, Violation};
use std::collections::HashSet;
use std::time::Instant;

/// Threshold configuration for scientific ML & parity contracts.
#[derive(Debug, Clone)]
pub struct MlContractConfig {
    pub parity_abs_tol: f64,
    pub require_non_empty_preds: bool,
}

impl MlContractConfig {
    /// Fail-closed configuration guard rejecting NaN, Inf, or negative parity tolerance.
    pub fn is_valid(&self) -> bool {
        self.parity_abs_tol.is_finite() && self.parity_abs_tol >= 0.0
    }
}

/// Pure, Kani-verified triangle-closed three-way numerical parity check.
/// Enforces ALL 3 pairwise bounds (`|a-t| <= tol`, `|t-p| <= tol`, `|a-p| <= tol`)
/// eliminating the naive 2-edge `2*tol` triangle-inequality drift loophole.
#[inline]
pub fn check_three_way_parity(
    artifact: f64,
    table: f64,
    prose: f64,
    tol: f64,
) -> (bool, bool, bool, f64, f64, f64) {
    let valid_tol = tol.is_finite() && tol >= 0.0;
    let drift_at = if artifact.is_finite() && table.is_finite() {
        (artifact - table).abs()
    } else {
        f64::NAN
    };
    let drift_tp = if table.is_finite() && prose.is_finite() {
        (table - prose).abs()
    } else {
        f64::NAN
    };
    let drift_ap = if artifact.is_finite() && prose.is_finite() {
        (artifact - prose).abs()
    } else {
        f64::NAN
    };
    let ok_at = valid_tol && drift_at.is_finite() && drift_at <= tol;
    let ok_tp = valid_tol && drift_tp.is_finite() && drift_tp <= tol;
    let ok_ap = valid_tol && drift_ap.is_finite() && drift_ap <= tol;
    (ok_at, ok_tp, ok_ap, drift_at, drift_tp, drift_ap)
}

impl Default for MlContractConfig {
    fn default() -> Self {
        Self {
            parity_abs_tol: 1.0e-6,
            require_non_empty_preds: true,
        }
    }
}

/// Structured input for scientific ML & provenance auditing.
#[derive(Debug, Clone)]
pub struct MlParityInput {
    pub train_groups: Vec<String>,
    pub val_groups: Vec<String>,
    pub predictions: Vec<f64>,
    pub artifact_metric: f64,
    pub table_metric: f64,
    pub prose_metric: f64,
    pub artifact_payload: Vec<u8>,
    pub declared_sha256: Option<String>,
}

/// Deterministic ML & numerical parity verifier gate.
#[derive(Debug, Clone, Default)]
pub struct MlParityVerifier {
    pub config: MlContractConfig,
}

impl MlParityVerifier {
    pub fn new(config: MlContractConfig) -> Self {
        Self { config }
    }
}

impl VerifierGate<MlParityInput> for MlParityVerifier {
    fn domain_name(&self) -> &'static str {
        "ml_parity"
    }

    fn verify(&self, input: &MlParityInput) -> GateReceipt {
        let started = Instant::now();
        let mut violations = Vec::new();
        let warnings = Vec::new();
        let mut metrics = Vec::new();
        let mut checks_run = 0usize;

        // Check 0: Fail-closed contract config guard
        if !self.config.is_valid() {
            checks_run += 1;
            violations.push(Violation::hard(
                "ML_INVALID_CONTRACT_CONFIG",
                "ML parity tolerance is NaN, Infinity, or negative.",
            ));
        }

        // Check 1: Group-disjointness (anti-leakage)
        checks_run += 1;
        let train_set: HashSet<&str> = input.train_groups.iter().map(String::as_str).collect();
        let leaked: Vec<&str> = input
            .val_groups
            .iter()
            .map(String::as_str)
            .filter(|g| train_set.contains(g))
            .collect();
        metrics.push(("leaked_group_count".to_string(), leaked.len() as f64));
        if !leaked.is_empty() {
            violations.push(Violation::hard_metric(
                "ML_GROUP_FOLD_LEAKAGE",
                format!("Group overlap between train and validation splits: {:?}", leaked),
                leaked.len() as f64,
                0.0,
                "groups",
            ));
        }

        // Check 2: Prediction array finiteness & non-emptiness
        checks_run += 1;
        let non_finite_cnt = input.predictions.iter().filter(|x| !x.is_finite()).count();
        metrics.push(("prediction_count".to_string(), input.predictions.len() as f64));
        metrics.push(("non_finite_prediction_count".to_string(), non_finite_cnt as f64));
        if self.config.require_non_empty_preds && input.predictions.is_empty() {
            violations.push(Violation::hard(
                "ML_EMPTY_PREDICTIONS",
                "Prediction array is empty.",
            ));
        }
        if non_finite_cnt > 0 {
            violations.push(Violation::hard_metric(
                "ML_NON_FINITE_PREDICTIONS",
                "Predictions contain NaN or Inf values.",
                non_finite_cnt as f64,
                0.0,
                "rows",
            ));
        }

        // Checks 3-5: Triangle-closed three-way numerical parity (Artifact <-> Table <-> Prose)
        let (ok_at, ok_tp, ok_ap, drift_at, drift_tp, drift_ap) = check_three_way_parity(
            input.artifact_metric,
            input.table_metric,
            input.prose_metric,
            self.config.parity_abs_tol,
        );

        checks_run += 1;
        metrics.push(("artifact_table_drift".to_string(), drift_at));
        if !ok_at {
            violations.push(Violation::hard_metric(
                "PARITY_ARTIFACT_TABLE_DRIFT",
                "Reported table metric diverges from executed artifact metric.",
                drift_at,
                self.config.parity_abs_tol,
                "abs_diff",
            ));
        }

        checks_run += 1;
        metrics.push(("table_prose_drift".to_string(), drift_tp));
        if !ok_tp {
            violations.push(Violation::hard_metric(
                "PARITY_TABLE_PROSE_DRIFT",
                "Manuscript prose claim diverges from table metric.",
                drift_tp,
                self.config.parity_abs_tol,
                "abs_diff",
            ));
        }

        checks_run += 1;
        metrics.push(("artifact_prose_drift".to_string(), drift_ap));
        if !ok_ap {
            violations.push(Violation::hard_metric(
                "PARITY_ARTIFACT_PROSE_DRIFT",
                "Manuscript prose claim diverges from executed artifact metric (triangle closure breach).",
                drift_ap,
                self.config.parity_abs_tol,
                "abs_diff",
            ));
        }

        // Check 5: Cryptographic SHA-256 manifest match
        if let Some(ref declared) = input.declared_sha256 {
            checks_run += 1;
            let actual = sha256_hex(&input.artifact_payload);
            if actual != declared.to_ascii_lowercase() {
                violations.push(Violation::hard(
                    "PROVENANCE_SHA256_MISMATCH",
                    "Declared SHA-256 manifest digest does not match raw artifact bytes.",
                ));
            }
        }

        GateReceipt::finalize(
            self.domain_name(),
            &input.artifact_payload,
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
    fn test_valid_ml_parity_passes() {
        let payload = b"{\"metric\":0.8742,\"preds\":[0.12,0.45,0.89]}".to_vec();
        let digest = sha256_hex(&payload);
        let v = MlParityVerifier::default();
        let rec = v.verify(&MlParityInput {
            train_groups: vec!["G1".into(), "G2".into()],
            val_groups: vec!["G3".into(), "G4".into()],
            predictions: vec![0.12, 0.45, 0.89],
            artifact_metric: 0.8742,
            table_metric: 0.8742,
            prose_metric: 0.8742,
            artifact_payload: payload,
            declared_sha256: Some(digest),
        });
        assert!(rec.passed, "Expected pass, got: {:?}", rec.violations);
    }

    #[test]
    fn test_leakage_nan_parity_and_hash_failures_caught() {
        let payload = b"{\"metric\":0.8742}".to_vec();
        let v = MlParityVerifier::default();
        let rec = v.verify(&MlParityInput {
            train_groups: vec!["G1".into(), "G2".into()],
            val_groups: vec!["G2".into(), "G3".into()],
            predictions: vec![0.12, f64::NAN, 0.89],
            artifact_metric: 0.8742,
            table_metric: 0.8700,
            prose_metric: 0.8800,
            artifact_payload: payload,
            declared_sha256: Some("0".repeat(64)),
        });
        assert!(!rec.passed);
        assert!(rec.violations.len() >= 5);
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    fn proof_three_way_parity_triangle_closed() {
        let a: f64 = kani::any();
        let t: f64 = kani::any();
        let p: f64 = kani::any();
        let tol: f64 = kani::any();
        let (ok_at, ok_tp, ok_ap, d_at, d_tp, d_ap) = check_three_way_parity(a, t, p, tol);
        if ok_at && ok_tp && ok_ap {
            assert!(tol.is_finite() && tol >= 0.0);
            assert!(a.is_finite() && t.is_finite() && p.is_finite());
            assert!(d_at <= tol && d_tp <= tol && d_ap <= tol);
        }
    }
}
