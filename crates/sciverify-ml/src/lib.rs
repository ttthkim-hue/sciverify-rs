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

        // Check 3: Artifact vs Table numerical parity
        checks_run += 1;
        let drift_at = (input.artifact_metric - input.table_metric).abs();
        metrics.push(("artifact_table_drift".to_string(), drift_at));
        if !drift_at.is_finite() || drift_at > self.config.parity_abs_tol {
            violations.push(Violation::hard_metric(
                "PARITY_ARTIFACT_TABLE_DRIFT",
                "Reported table metric diverges from executed artifact metric.",
                drift_at,
                self.config.parity_abs_tol,
                "abs_diff",
            ));
        }

        // Check 4: Table vs Prose numerical parity
        checks_run += 1;
        let drift_tp = (input.table_metric - input.prose_metric).abs();
        metrics.push(("table_prose_drift".to_string(), drift_tp));
        if !drift_tp.is_finite() || drift_tp > self.config.parity_abs_tol {
            violations.push(Violation::hard_metric(
                "PARITY_TABLE_PROSE_DRIFT",
                "Manuscript prose claim diverges from table metric.",
                drift_tp,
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
        assert_eq!(rec.violations.len(), 5);
    }
}
