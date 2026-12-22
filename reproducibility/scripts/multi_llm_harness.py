"""Harness for real autonomous 2-model multi-LLM closed-loop repair (36 trajectories).
NO hardcoded repair logic exists anywhere in this script — LLMs inspect files and edit inputs themselves.

Commands:
  init-workspaces                Clone clean copies of the 9 base tasks into 4 (model, arm) dirs.
  run-solver <task_dir>          Arm A (Baseline): runs solver, prints exit code + last 20 lines of log ONLY.
  run-and-verify <task_dir>      Arm B (Verifier-Gated): runs solver + sciverify-rs v0.4.0 JSON receipt.
  grade-all                      Blindly grades all 36 final task outputs with sciverify-rs v0.4.0.
"""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

EXP = Path(r"C:\AI-Native\workspaces\P8_CAREER_PORTFOLIO_HUB\sciverify_full_q1_ssot\experiments_v040")
BASE_TASKS = EXP / "multi_llm_tasks"
RUNS = EXP / "multi_llm_runs"
SCIVERIFY_EXE = Path(r"C:\AI-Native\workspaces\P8_CAREER_PORTFOLIO_HUB\sciverify-rs\target\release\sciverify.exe")

MODELS = ["helium_xhigh", "neon_xhigh"]
ARMS = ["baseline", "sciverify_gated"]


def win_to_wsl(p: Path) -> str:
    s = str(p.resolve()).replace("\\", "/")
    if len(s) >= 2 and s[1] == ":":
        return f"/mnt/{s[0].lower()}{s[2:]}"
    return s


def exec_solver(task_dir: Path) -> tuple[int, float, Path]:
    meta = json.loads((task_dir / "task_meta.json").read_text(encoding="utf-8"))
    wsl_dir = win_to_wsl(task_dir)
    cmd = f"cd '{wsl_dir}' && {meta['cmd']}"
    t0 = time.perf_counter()
    proc = subprocess.run(["wsl", "-d", "Ubuntu-24.04", "--", "bash", "-lc", cmd], capture_output=True, text=True, timeout=60)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return proc.returncode, elapsed_ms, task_dir / meta["output_file"]


def verify_output(domain: str, out_path: Path) -> tuple[dict, float]:
    t0 = time.perf_counter()
    if not out_path.exists():
        return {"passed": False, "reward": 0.0, "violations": [{"code": "MISSING_OUTPUT"}], "warnings": []}, 0.0
    proc = subprocess.run([str(SCIVERIFY_EXE), domain, str(out_path)], capture_output=True, text=True)
    ms = (time.perf_counter() - t0) * 1000.0
    try:
        return json.loads(proc.stdout), ms
    except json.JSONDecodeError:
        return {"passed": False, "reward": 0.0, "violations": [{"code": "UNPARSEABLE_OUTPUT"}], "raw": proc.stderr[:200]}, ms


def log_step(task_dir: Path, entry: dict):
    hp = task_dir / "history.jsonl"
    with hp.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def cmd_init():
    if RUNS.exists():
        shutil.rmtree(RUNS)
    RUNS.mkdir(parents=True, exist_ok=True)
    tasks = sorted([p for p in BASE_TASKS.iterdir() if p.is_dir()])
    # Also run & verify base tasks once to confirm all 9 silently fail initially
    preflight = []
    for t in tasks:
        meta = json.loads((t / "task_meta.json").read_text(encoding="utf-8"))
        tmp = RUNS / "_preflight" / t.name
        shutil.copytree(t, tmp)
        rc, sol_ms, outp = exec_solver(tmp)
        rec, ver_ms = verify_output(meta["domain"], outp)
        text = outp.read_text(encoding="utf-8", errors="ignore") if outp.exists() else ""
        clean_banner = any(b in text for b in ("JOB DONE.", "Total wall time:", "Loop time of", "End", "Mesh OK."))
        preflight.append({
            "task_id": t.name,
            "domain": meta["domain"],
            "solver_rc": rc,
            "solver_ms": round(sol_ms, 1),
            "clean_banner": clean_banner,
            "initial_passed": rec["passed"],
            "initial_violations": [v["code"] for v in rec.get("violations", [])],
        })
    shutil.rmtree(RUNS / "_preflight")
    for m in MODELS:
        for a in ARMS:
            for t in tasks:
                shutil.copytree(t, RUNS / m / a / t.name)
    (EXP / "multi_llm_preflight.json").write_text(json.dumps(preflight, indent=2), encoding="utf-8")
    print(json.dumps(preflight, indent=2))


def cmd_run_solver(task_dir_str: str):
    d = Path(task_dir_str)
    meta = json.loads((d / "task_meta.json").read_text(encoding="utf-8"))
    rc, sol_ms, outp = exec_solver(d)
    lines = outp.read_text(encoding="utf-8", errors="ignore").splitlines() if outp.exists() else []
    tail = "\n".join(lines[-20:])
    log_step(d, {"arm": "baseline", "solver_rc": rc, "solver_ms": round(sol_ms, 2), "verify_ms": 0.0})
    print(json.dumps({"task_id": meta["task_id"], "exit_code": rc, "solver_ms": round(sol_ms, 1), "log_tail": tail}, indent=2))


def cmd_run_and_verify(task_dir_str: str):
    d = Path(task_dir_str)
    meta = json.loads((d / "task_meta.json").read_text(encoding="utf-8"))
    rc, sol_ms, outp = exec_solver(d)
    rec, ver_ms = verify_output(meta["domain"], outp)
    log_step(d, {
        "arm": "sciverify_gated",
        "solver_rc": rc,
        "solver_ms": round(sol_ms, 2),
        "verify_ms": round(ver_ms, 3),
        "passed": rec["passed"],
        "violations": [v["code"] for v in rec.get("violations", [])],
    })
    print(json.dumps({
        "task_id": meta["task_id"],
        "exit_code": rc,
        "solver_ms": round(sol_ms, 1),
        "verify_ms": round(ver_ms, 3),
        "receipt": rec,
    }, indent=2))


def cmd_grade_all():
    results = []
    summary = {}
    for m in MODELS:
        for a in ARMS:
            arm_dir = RUNS / m / a
            key = f"{m}__{a}"
            tot_sol_ms = tot_ver_ms = 0.0
            n_tasks = n_pass = n_silent_fail = 0
            iters_list = []
            for td in sorted([p for p in arm_dir.iterdir() if p.is_dir()]):
                meta = json.loads((td / "task_meta.json").read_text(encoding="utf-8"))
                outp = td / meta["output_file"]
                rec, ver_ms = verify_output(meta["domain"], outp)
                text = outp.read_text(encoding="utf-8", errors="ignore") if outp.exists() else ""
                clean_banner = any(b in text for b in ("JOB DONE.", "Total wall time:", "Loop time of", "End", "Mesh OK."))
                hist = []
                hp = td / "history.jsonl"
                if hp.exists():
                    hist = [json.loads(ln) for ln in hp.read_text(encoding="utf-8").splitlines() if ln.strip()]
                s_ms = sum(h.get("solver_ms", 0.0) for h in hist)
                v_ms = sum(h.get("verify_ms", 0.0) for h in hist)
                tot_sol_ms += s_ms
                tot_ver_ms += v_ms
                n_tasks += 1
                iters_list.append(len(hist))
                if rec["passed"]:
                    n_pass += 1
                elif clean_banner:
                    n_silent_fail += 1
                results.append({
                    "model": m,
                    "arm": a,
                    "task_id": meta["task_id"],
                    "domain": meta["domain"],
                    "solver_runs": len(hist),
                    "total_solver_ms": round(s_ms, 1),
                    "total_verify_ms": round(v_ms, 3),
                    "clean_banner": clean_banner,
                    "final_passed": rec["passed"],
                    "final_violations": [v["code"] for v in rec.get("violations", [])],
                    "final_sha256": rec.get("artifact_sha256", ""),
                })
            summary[key] = {
                "tasks": n_tasks,
                "verified_converged": n_pass,
                "verified_convergence_pct": round(100.0 * n_pass / max(n_tasks, 1), 2),
                "silent_clean_banner_fails": n_silent_fail,
                "silent_commit_pct": round(100.0 * n_silent_fail / max(n_tasks, 1), 2),
                "mean_solver_runs": round(sum(iters_list) / max(n_tasks, 1), 2),
                "total_solver_ms": round(tot_sol_ms, 1),
                "total_verify_ms": round(tot_ver_ms, 3),
                "verify_overhead_pct": round(100.0 * tot_ver_ms / max(tot_sol_ms, 1.0), 4),
            }
    out = {"models": MODELS, "arms": ARMS, "total_trajectories": len(results), "summary_by_model_arm": summary, "trajectories": results}
    (EXP / "cpc_v040_real_multi_llm_closed_loop.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "init-workspaces":
        cmd_init()
    elif action == "run-solver":
        cmd_run_solver(sys.argv[2])
    elif action == "run-and-verify":
        cmd_run_and_verify(sys.argv[2])
    elif action == "grade-all":
        cmd_grade_all()
    else:
        raise SystemExit(f"Unknown action: {action}")
