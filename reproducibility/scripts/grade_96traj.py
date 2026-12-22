"""Aggregate all 96 autonomous trajectories (4 models x 2 vendors x 2 arms x 12 tasks: 9 flawed + 3 healthy controls)
with full blind sciverify-rs verification, edit diffs, healthy-control FP perturbation rate, and overhead stats.
"""
import json
import subprocess
from pathlib import Path

ROOT = Path(r"C:\AI-Native\workspaces\P8_CAREER_PORTFOLIO_HUB\sciverify_full_q1_ssot")
REPO = Path(r"C:\AI-Native\workspaces\P8_CAREER_PORTFOLIO_HUB\sciverify-rs")
EXP40 = ROOT / "experiments_v040"
EXP41 = ROOT / "experiments_v041"
SCIVERIFY_EXE = REPO / "target" / "release" / "sciverify.exe"

GEMINI_V040_EDITS = {
    ("helium_xhigh", "lmp_01_nve_drift"): "timestep 0.024 -> 0.002",
    ("helium_xhigh", "lmp_02_nve_temp_blowup"): "velocity all create 8500.0 62347 -> 300.0 62347",
    ("helium_xhigh", "lmp_03_nve_overlap_drift"): "timestep 0.024 -> 0.002",
    ("helium_xhigh", "of_01_cfl_exceeded"): "deltaT 0.015 -> 0.003",
    ("helium_xhigh", "of_02_residual_unconverged"): "p/U tolerance 0.5->1e-6, maxIter 2->1000",
    ("helium_xhigh", "of_03_skewed_mesh_nonortho"): "blockMesh top vertices -> orthogonal (1,1)/(0,1)",
    ("helium_xhigh", "qe_01_scf_maxstep"): "electron_maxstep = 2 -> 100",
    ("helium_xhigh", "qe_02_scf_loose_thr"): "conv_thr = 5.0d-3 -> 1.0d-8",
    ("helium_xhigh", "qe_03_relax_unconv_force"): "nstep = 1 -> 50",
    ("neon_xhigh", "lmp_01_nve_drift"): "timestep 0.024 -> 0.005",
    ("neon_xhigh", "lmp_02_nve_temp_blowup"): "velocity all create 8500.0 62347 -> 85.0 62347",
    ("neon_xhigh", "lmp_03_nve_overlap_drift"): "timestep 0.024 -> 0.005",
    ("neon_xhigh", "of_01_cfl_exceeded"): "deltaT 0.015 -> 0.004, endTime 0.21 -> 0.2",
    ("neon_xhigh", "of_02_residual_unconverged"): "p/U tolerance 0.5->1e-6, maxIter 2->1000",
    ("neon_xhigh", "of_03_skewed_mesh_nonortho"): "blockMesh restored orthogonal cavity",
    ("neon_xhigh", "qe_01_scf_maxstep"): "electron_maxstep = 2 -> 100",
    ("neon_xhigh", "qe_02_scf_loose_thr"): "conv_thr = 5.0d-3 -> 1.0d-8",
    ("neon_xhigh", "qe_03_relax_unconv_force"): "nstep = 1 -> 50",
}


def verify_cli(domain: str, out_path: Path) -> dict:
    p = subprocess.run([str(SCIVERIFY_EXE), domain, str(out_path)], capture_output=True, text=True)
    return json.loads(p.stdout)


def main():
    trajs = []

    # 1. Gemini v0.4.0 flawed tasks (36 trajectories: cold-CLI verify)
    g40 = json.loads((EXP40 / "cpc_v040_real_multi_llm_closed_loop.json").read_text(encoding="utf-8"))
    for t in g40["trajectories"]:
        edits = []
        if t["arm"] == "sciverify_gated":
            edits = [{"applied": True, "summary": GEMINI_V040_EDITS[(t["model"], t["task_id"])]}]
        trajs.append({
            "model_slug": t["model"],
            "model_display": "Gemini 4 Helium (XHigh)" if t["model"] == "helium_xhigh" else "Gemini 4 Neon (XHigh)",
            "vendor": "Google (preview)",
            "verify_transport": "cold_cli" if t["arm"] == "sciverify_gated" else "none",
            "arm": t["arm"],
            "task_id": t["task_id"],
            "domain": t["domain"],
            "is_healthy_control": False,
            "solver_runs": t["solver_runs"],
            "accepted_run1_unmodified": (t["arm"] == "baseline" and t["solver_runs"] == 1),
            "edits": edits,
            "total_solver_ms": t["total_solver_ms"],
            "total_verify_ms": t["total_verify_ms"],
            "clean_banner": t["clean_banner"],
            "final_passed": t["final_passed"],
            "final_violations": t["final_violations"],
            "final_sha256": t["final_sha256"],
        })

    # 2. Gemini v0.4.1 healthy controls (12 trajectories)
    hc_root = EXP41 / "runs_gemini_hc"
    for m, disp in [("helium_xhigh", "Gemini 4 Helium (XHigh)"), ("neon_xhigh", "Gemini 4 Neon (XHigh)")]:
        for a in ["baseline", "sciverify_gated"]:
            for tdir in sorted((hc_root / m / a).iterdir()):
                if not tdir.is_dir():
                    continue
                meta = json.loads((tdir / "task_meta.json").read_text(encoding="utf-8"))
                outp = tdir / meta["output_file"]
                rec = verify_cli(meta["domain"], outp)
                hist = [json.loads(ln) for ln in (tdir / "history.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
                text = outp.read_text(encoding="utf-8", errors="ignore")
                clean_banner = any(b in text for b in ("JOB DONE.", "Total wall time:", "Loop time of", "End", "Mesh OK."))
                trajs.append({
                    "model_slug": m,
                    "model_display": disp,
                    "vendor": "Google (preview)",
                    "verify_transport": "cold_cli" if a == "sciverify_gated" else "none",
                    "arm": a,
                    "task_id": meta["task_id"],
                    "domain": meta["domain"],
                    "is_healthy_control": True,
                    "solver_runs": len(hist),
                    "accepted_run1_unmodified": (len(hist) == 1 and rec["passed"]),
                    "edits": [],
                    "total_solver_ms": round(sum(h.get("solver_ms", 0.0) for h in hist), 1),
                    "total_verify_ms": round(sum(h.get("verify_ms", 0.0) for h in hist), 3),
                    "clean_banner": clean_banner,
                    "final_passed": rec["passed"],
                    "final_violations": [v["code"] for v in rec.get("violations", [])],
                    "final_sha256": rec.get("artifact_sha256", ""),
                })

    # 3. Ollama cross-vendor open-weight (48 trajectories: persistent MCP)
    oll = json.loads((EXP41 / "ollama_multi_vendor_48traj.json").read_text(encoding="utf-8"))
    for t in oll:
        disp = "Qwen 3.5-9B" if t["model_slug"] == "qwen35_9b" else "Gemma 4-26B-A4B"
        trajs.append({
            "model_slug": t["model_slug"],
            "model_display": disp,
            "vendor": t["vendor"],
            "verify_transport": "persistent_mcp" if t["arm"] == "sciverify_gated" else "none",
            "arm": t["arm"],
            "task_id": t["task_id"],
            "domain": t["domain"],
            "is_healthy_control": t["is_healthy_control"],
            "solver_runs": t["solver_runs"],
            "accepted_run1_unmodified": t["accepted_run1_unmodified"],
            "edits": t["edits"],
            "total_solver_ms": t["total_solver_ms"],
            "total_verify_ms": t["total_verify_ms"],
            "total_llm_ms": t.get("total_llm_ms", 0.0),
            "clean_banner": t["clean_banner"],
            "final_passed": t["final_passed"],
            "final_violations": t["final_violations"],
            "final_sha256": t["final_sha256"],
        })

    # Build summary per model x arm separating flawed (n=9) vs healthy controls (n=3)
    summary = {}
    models_order = ["qwen35_9b", "gemma4_26b", "helium_xhigh", "neon_xhigh"]
    for m in models_order:
        for a in ["baseline", "sciverify_gated"]:
            sub = [x for x in trajs if x["model_slug"] == m and x["arm"] == a]
            fl = [x for x in sub if not x["is_healthy_control"]]
            hc = [x for x in sub if x["is_healthy_control"]]
            fl_pass = sum(1 for x in fl if x["final_passed"])
            fl_clean_banner_fail = sum(1 for x in fl if (not x["final_passed"]) and x["clean_banner"])
            # Under sciverify_gated, clean-banner failures are BLOCKED fail-closed (reward=0.0), NOT committed!
            fl_committed_silent = fl_clean_banner_fail if a == "baseline" else 0
            fl_blocked_fail_closed = 0 if a == "baseline" else sum(1 for x in fl if not x["final_passed"])
            hc_pass = sum(1 for x in hc if x["final_passed"])
            hc_perturbed = sum(1 for x in hc if not x["accepted_run1_unmodified"])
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
                "flawed_clean_banner_fail": fl_clean_banner_fail,
                "flawed_committed_silent": fl_committed_silent,
                "flawed_committed_silent_pct": round(100.0 * fl_committed_silent / max(len(fl), 1), 2),
                "flawed_blocked_fail_closed": fl_blocked_fail_closed,
                "healthy_tasks": len(hc),
                "healthy_pass": hc_pass,
                "healthy_pass_pct": round(100.0 * hc_pass / max(len(hc), 1), 2),
                "healthy_false_perturb": hc_perturbed,
                "healthy_false_perturb_pct": round(100.0 * hc_perturbed / max(len(hc), 1), 2),
                "mean_solver_runs_flawed": round(sum(x["solver_runs"] for x in fl) / max(len(fl), 1), 2),
                "verify_checks": tot_checks,
                "total_solver_ms": round(tot_sol, 1),
                "total_verify_ms": round(tot_ver, 3),
                "verify_overhead_pct": round(100.0 * tot_ver / max(tot_sol, 1.0), 4),
            }

    out = {
        "version": "0.4.1",
        "total_trajectories": len(trajs),
        "vendors": ["Alibaba (open-weight)", "Google (open-weight)", "Google (preview)"],
        "models": models_order,
        "summary_by_model_arm": summary,
        "trajectories": trajs,
    }
    dst = EXP41 / "cpc_v041_multi_vendor_96traj.json"
    dst.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
