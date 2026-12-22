"""Grade v0.4.2 closed-loop benchmark keeping Panel A (symmetric public open-weight)
strictly UNPOOLED from Panel B (supplementary preview Gemini reference).

Fixes C1, C2, M5:
  - Panel A: 48 symmetric, publicly reproducible open-weight trajectories (`qwen3.5:9b`,
    `gemma4:26b-a4b`), `of_02` fixed, exact two-sided Fisher p-values computed in pure Python.
  - Panel B: 48 supplementary preview Gemini trajectories (tail-only baseline, cold CLI)
    reported separately and never pooled with Panel A.
  - Explicitly labels `flawed_committed_silent = 0` under gating as STRUCTURAL by fail-closed
    contract design (`r = 0` prevents downstream commit), distinct from empirical repair rate.
"""
import json
import math
from pathlib import Path

ROOT = Path(r"C:\AI-Native\workspaces\P8_CAREER_PORTFOLIO_HUB\sciverify_full_q1_ssot")
EXP41 = ROOT / "experiments_v041"
EXP42 = ROOT / "experiments_v042"


def fisher_exact_two_sided(a: int, b: int, c: int, d: int) -> float:
    """Exact two-sided Fisher test p-value for 2x2 table [[a, b], [c, d]]."""
    r1, r2 = a + b, c + d
    c1, c2 = a + c, b + d
    n = r1 + r2
    def hyper(k):
        return (math.comb(c1, k) * math.comb(c2, r1 - k)) / math.comb(n, r1)
    p0 = hyper(a)
    lo = max(0, r1 - c2)
    hi = min(r1, c1)
    return min(1.0, sum(hyper(k) for k in range(lo, hi + 1) if hyper(k) <= p0 + 1e-12))


def summarize_group(trajs: list[dict], model_order: list[str]) -> dict:
    summary = {}
    for m in model_order:
        for a in ["baseline", "sciverify_gated"]:
            sub = [x for x in trajs if x["model_slug"] == m and x["arm"] == a]
            fl = [x for x in sub if not x["is_healthy_control"]]
            hc = [x for x in sub if x["is_healthy_control"]]
            fl_pass = sum(1 for x in fl if x["final_passed"])
            fl_cb_fail = sum(1 for x in fl if (not x["final_passed"]) and x["clean_banner"])
            fl_committed = fl_cb_fail if a == "baseline" else 0
            fl_blocked = 0 if a == "baseline" else sum(1 for x in fl if not x["final_passed"])
            hc_pass = sum(1 for x in hc if x["final_passed"])
            hc_pert = sum(1 for x in hc if not x["accepted_run1_unmodified"])
            tot_sol = sum(x["total_solver_ms"] for x in sub)
            tot_ver = sum(x["total_verify_ms"] for x in sub)
            tot_checks = sum(x["solver_runs"] for x in sub) if a == "sciverify_gated" else 0
            summary[f"{m}__{a}"] = {
                "model_display": sub[0]["model_display"],
                "vendor": sub[0]["vendor"],
                "verify_transport": sub[0]["verify_transport"],
                "flawed_tasks": len(fl),
                "flawed_pass": fl_pass,
                "flawed_pass_pct": round(100.0 * fl_pass / max(len(fl), 1), 2),
                "flawed_clean_banner_fail": fl_cb_fail,
                "flawed_committed_silent": fl_committed,
                "flawed_committed_silent_note": "empirical" if a == "baseline" else "structural_by_fail_closed_gate",
                "flawed_blocked_fail_closed": fl_blocked,
                "healthy_tasks": len(hc),
                "healthy_pass": hc_pass,
                "healthy_false_perturb": hc_pert,
                "healthy_false_perturb_pct": round(100.0 * hc_pert / max(len(hc), 1), 2),
                "mean_solver_runs_flawed": round(sum(x["solver_runs"] for x in fl) / max(len(fl), 1), 2),
                "verify_checks": tot_checks,
                "total_solver_ms": round(tot_sol, 1),
                "total_verify_ms": round(tot_ver, 3),
                "verify_overhead_pct": round(100.0 * tot_ver / max(tot_sol, 1.0), 4),
            }
    return summary


def main():
    oll_raw = json.loads((EXP42 / "ollama_symmetric_48traj_v042.json").read_text(encoding="utf-8"))
    panel_a_trajs = []
    for t in oll_raw:
        disp = "Qwen 3.5-9B" if t["model_slug"] == "qwen35_9b" else "Gemma 4-26B-A4B"
        panel_a_trajs.append({
            **t,
            "model_display": disp,
            "verify_transport": "persistent_mcp" if t["arm"] == "sciverify_gated" else "none",
        })
    pa_sum = summarize_group(panel_a_trajs, ["qwen35_9b", "gemma4_26b"])

    # Aggregate Panel A (48 symmetric public trajectories) + exact Fisher p-values
    pa_base = [x for x in panel_a_trajs if x["arm"] == "baseline"]
    pa_gate = [x for x in panel_a_trajs if x["arm"] == "sciverify_gated"]
    b_fl_p = sum(1 for x in pa_base if not x["is_healthy_control"] and x["final_passed"])
    b_fl_f = 18 - b_fl_p
    g_fl_p = sum(1 for x in pa_gate if not x["is_healthy_control"] and x["final_passed"])
    g_fl_f = 18 - g_fl_p
    b_hc_pert = sum(1 for x in pa_base if x["is_healthy_control"] and not x["accepted_run1_unmodified"])
    g_hc_pert = sum(1 for x in pa_gate if x["is_healthy_control"] and not x["accepted_run1_unmodified"])

    pa_agg = {
        "baseline_flawed_pass": b_fl_p,
        "baseline_flawed_fail_silent": b_fl_f,
        "baseline_flawed_pass_pct": round(100.0 * b_fl_p / 18.0, 2),
        "gated_flawed_pass": g_fl_p,
        "gated_flawed_blocked_fail_closed": g_fl_f,
        "gated_flawed_committed_silent": 0,
        "gated_flawed_pass_pct": round(100.0 * g_fl_p / 18.0, 2),
        "fisher_p_flawed_pass": round(fisher_exact_two_sided(b_fl_p, b_fl_f, g_fl_p, g_fl_f), 4),
        "baseline_healthy_perturb": b_hc_pert,
        "gated_healthy_perturb": g_hc_pert,
        "healthy_n_per_arm": 6,
        "fisher_p_healthy_perturb": round(fisher_exact_two_sided(b_hc_pert, 6 - b_hc_pert, g_hc_pert, 6 - g_hc_pert), 4),
        "baseline_solver_ms": round(sum(x["total_solver_ms"] for x in pa_base), 1),
        "gated_solver_ms": round(sum(x["total_solver_ms"] for x in pa_gate), 1),
        "gated_verify_ms": round(sum(x["total_verify_ms"] for x in pa_gate), 3),
        "gated_verify_checks": sum(x["solver_runs"] for x in pa_gate),
        "gated_verify_overhead_pct": round(
            100.0 * sum(x["total_verify_ms"] for x in pa_gate) / max(sum(x["total_solver_ms"] for x in pa_gate), 1.0), 4
        ),
    }

    # Panel B: Supplementary preview Gemini 4 reference (48 trajectories from v0.4.1 JSON, NEVER pooled with Panel A!)
    v41 = json.loads((EXP41 / "cpc_v041_multi_vendor_96traj.json").read_text(encoding="utf-8"))
    panel_b_trajs = [t for t in v41["trajectories"] if t["model_slug"] in ("helium_xhigh", "neon_xhigh")]
    pb_sum = summarize_group(panel_b_trajs, ["helium_xhigh", "neon_xhigh"])

    # Paired transport ablation
    ablation = json.loads((EXP42 / "paired_transport_ablation_v042.json").read_text(encoding="utf-8"))

    out = {
        "version": "0.4.2",
        "panel_a_symmetric_public_openweight": {
            "total_trajectories": len(panel_a_trajs),
            "protocol": "Identical prompt, identical input_file access (incl. fixed of_02 -> system/fvSolution), persistent MCP v0.4.2, think=False, temperature=0.0, num_predict=2048",
            "aggregate": pa_agg,
            "by_model_arm": pa_sum,
            "trajectories": panel_a_trajs,
        },
        "panel_b_supplementary_preview_reference_unpooled": {
            "total_trajectories": len(panel_b_trajs),
            "protocol": "Non-public preview-tier models (Gemini 4 Helium/Neon XHigh), tail-only baseline (input files withheld on run 1), cold CLI subprocess verify (36 flawed carried forward from v0.4.0 + 12 healthy controls). Reported separately; NOT pooled with Panel A.",
            "by_model_arm": pb_sum,
            "trajectories": panel_b_trajs,
        },
        "paired_transport_ablation": ablation,
    }
    dst = EXP42 / "cpc_v042_symmetric_closed_loop.json"
    dst.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("PANEL_A_AGG:", json.dumps(pa_agg, indent=2))
    print("PANEL_A_BY_MODEL:", json.dumps(pa_sum, indent=2))
    print("PANEL_B_BY_MODEL:", json.dumps(pb_sum, indent=2))


if __name__ == "__main__":
    main()
