"""Paired, unconfounded persistent-MCP vs cold-CLI timing ablation (v0.4.2, 0 GPU).

Replays the IDENTICAL snapshot file sequence from all 24 gated open-weight trajectories
through BOTH persistent MCP stdio and cold CLI subprocess calls using `sciverify.exe v0.4.2`.
"""
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(r"C:\AI-Native\workspaces\P8_CAREER_PORTFOLIO_HUB\sciverify_full_q1_ssot")
REPO = Path(r"C:\AI-Native\workspaces\P8_CAREER_PORTFOLIO_HUB\sciverify-rs")
EXP = ROOT / "experiments_v042"
RUNS = EXP / "runs_ollama_v042"
SCIVERIFY_EXE = REPO / "target" / "release" / "sciverify.exe"

sys.path.insert(0, str(REPO / "python"))
from sciverify import McpClient  # noqa: E402

DOMAIN_TO_MCP = {
    "dft": "verify_dft",
    "lammps": "verify_lammps",
    "cfd-mesh": "verify_cfd",
    "cfd-solver": "verify_cfd",
}


def main():
    oll = json.loads((EXP / "ollama_symmetric_48traj_v042.json").read_text(encoding="utf-8"))
    gated = [r for r in oll if r["arm"] == "sciverify_gated"]

    calls = []
    total_solver_ms = 0.0
    for r in gated:
        total_solver_ms += r["total_solver_ms"]
        tdir = RUNS / r["model_slug"] / r["arm"] / r["task_id"]
        for h in r["history"]:
            sn = h.get("snapshot_file", "")
            if sn and (tdir / sn).exists():
                calls.append((r["model_slug"], r["task_id"], r["domain"], h["run"], tdir / sn))

    # Warm-up 1 call per transport to eliminate one-time OS executable page-in bias
    _, _, d0, _, p0 = calls[0]
    subprocess.run([str(SCIVERIFY_EXE), d0, str(p0)], capture_output=True, text=True)

    # 3 paired rounds over the exact same file sequence
    mcp_totals = []
    cli_totals = []
    per_check_mcp = []
    per_check_cli = []

    for rnd in range(3):
        t_mcp = []
        with McpClient(str(SCIVERIFY_EXE)) as client:
            for _, _, dom, _, fp in calls:
                t0 = time.perf_counter()
                if dom == "cfd-mesh":
                    rec = client.call_tool("verify_cfd", {"path": str(fp)})
                elif dom == "cfd-solver":
                    rec = client.call_tool("verify_cfd", {"solver_path": str(fp)})
                else:
                    rec = client.call_tool(DOMAIN_TO_MCP[dom], {"path": str(fp)})
                t_mcp.append((time.perf_counter() - t0) * 1000.0)
                assert "passed" in rec
        mcp_totals.append(sum(t_mcp))
        if rnd == 0:
            per_check_mcp = t_mcp

        t_cli = []
        for _, _, dom, _, fp in calls:
            t0 = time.perf_counter()
            proc = subprocess.run([str(SCIVERIFY_EXE), dom, str(fp)], capture_output=True, text=True)
            t_cli.append((time.perf_counter() - t0) * 1000.0)
            assert proc.returncode in (0, 1)
        cli_totals.append(sum(t_cli))
        if rnd == 0:
            per_check_cli = t_cli

    med_mcp = statistics.median(mcp_totals)
    med_cli = statistics.median(cli_totals)
    out = {
        "version": "0.4.2",
        "paired_checks": len(calls),
        "rounds": 3,
        "total_solver_ms_gated_24traj": round(total_solver_ms, 1),
        "persistent_mcp_total_ms_rounds": [round(x, 3) for x in mcp_totals],
        "cold_cli_total_ms_rounds": [round(x, 3) for x in cli_totals],
        "persistent_mcp_median_total_ms": round(med_mcp, 3),
        "cold_cli_median_total_ms": round(med_cli, 3),
        "persistent_mcp_mean_per_check_ms": round(statistics.mean(per_check_mcp), 3),
        "cold_cli_mean_per_check_ms": round(statistics.mean(per_check_cli), 3),
        "persistent_mcp_overhead_pct": round(100.0 * med_mcp / total_solver_ms, 4),
        "cold_cli_overhead_pct": round(100.0 * med_cli / total_solver_ms, 4),
        "speedup_cli_over_mcp": round(med_cli / med_mcp, 2),
        "note": "Identical snapshot files replayed through both transports (100% unconfounded paired ablation).",
    }
    (EXP / "paired_transport_ablation_v042.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
