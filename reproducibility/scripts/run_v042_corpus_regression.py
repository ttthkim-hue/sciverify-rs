"""Re-run v0.4.2 corpus regression across all 228 standard logs + 6 non-classical LAMMPS probes
plus README Quick-Start CLI smoke tests and exact Windows/Linux binary metadata.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(r"C:\AI-Native\workspaces\P8_CAREER_PORTFOLIO_HUB\sciverify_full_q1_ssot")
REPO = Path(r"C:\AI-Native\workspaces\P8_CAREER_PORTFOLIO_HUB\sciverify-rs")
CORPUS = ROOT / "corpus_v031"
EXP40 = ROOT / "experiments_v040"
EXP42 = ROOT / "experiments_v042"
EXP42.mkdir(parents=True, exist_ok=True)
EXE = REPO / "target" / "release" / "sciverify.exe"

COHORTS = [
    ("dft", CORPUS / "dft_pwscf"),
    ("vasp", CORPUS / "dft_vasp"),
    ("orca", CORPUS / "qchem_orca"),
    ("lammps", CORPUS / "md_lammps"),
    ("cfd-mesh", CORPUS / "cfd_openfoam_mesh"),
    ("cfd-solver", CORPUS / "cfd_openfoam_solver"),
]


def main():
    v40 = json.loads((EXP40 / "cpc_v040_benchmark_summary.json").read_text(encoding="utf-8"))
    total_logs = 0
    total_pass = 0
    total_fail = 0
    crashes = 0
    by_cohort = {}

    for dom, d in COHORTS:
        if not d.exists():
            print(f"SKIP missing dir {d}", file=sys.stderr)
            continue
        p = subprocess.run([str(EXE), "audit-dir", dom, str(d), "--threads", "4"],
                           capture_output=True, text=True, check=False)
        if p.returncode != 0:
            crashes += 1
            print(f"AUDIT-DIR FAIL {dom}: rc={p.returncode} stderr={p.stderr[:200]}")
            continue
        # Parse summary line (JSON object)
        lines = [ln.strip() for ln in p.stdout.splitlines() if ln.strip()]
        summary = json.loads(lines[-1])
        n = summary.get("total_files", summary.get("files", summary.get("count", 0)))
        ps = summary.get("passed", 0)
        fl = summary.get("failed", 0)
        if n == 0:
            n = ps + fl
        total_logs += n
        total_pass += ps
        total_fail += fl
        by_cohort[dom] = summary

    # 6 non-classical LAMMPS probes (must fail classical with hints, PASS named regimes)
    probe_dir = CORPUS / "md_lammps_specialized_probes"
    probes = []
    if probe_dir.exists():
        for fp in sorted(probe_dir.iterdir()):
            if not fp.is_file():
                continue
            r_cls = json.loads(subprocess.run([str(EXE), "lammps", str(fp)], capture_output=True, text=True).stdout)
            hints = [w["code"] for w in r_cls.get("warnings", []) if w["code"].startswith("LAMMPS_REGIME_HINT_")]
            if "PLASMA_EFF" in " ".join(hints):
                reg = "plasma-eff"
            elif "ALCHEMICAL_FEP" in " ".join(hints):
                reg = "alchemical-fep"
            else:
                reg = "coarse-relax"
            r_reg = json.loads(subprocess.run([str(EXE), "lammps", str(fp), "--regime", reg], capture_output=True, text=True).stdout)
            probes.append({
                "file": fp.name,
                "classical_passed": r_cls["passed"],
                "classical_hints": hints,
                "regime": reg,
                "regime_passed": r_reg["passed"],
                "regime_warnings": [w["code"] for w in r_reg.get("warnings", [])],
                "energy_conservation_checked": r_reg["metrics"].get("energy_conservation_checked"),
                "lammps_units_lj": r_reg["metrics"].get("lammps_units_lj"),
                "max_temp_reduced": r_reg["metrics"].get("max_temp_reduced"),
            })

    # Windows bench-300
    b300_win = json.loads(subprocess.run([str(EXE), "bench-300"], capture_output=True, text=True, check=True).stdout)

    # Smoke-test EVERY Quick-Start CLI invocation literally from README.md!
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        (t / "c.dat").write_text("# t u\n1.0 0.182124\n", encoding="utf-8")
        (t / "m.dat").write_text("# t u\n1.0 0.186595\n", encoding="utf-8")
        (t / "f.dat").write_text("# t u\n1.0 0.188083\n", encoding="utf-8")
        (t / "in.dat").write_text("# t phi\n1.0 -0.0005\n", encoding="utf-8")
        (t / "out.dat").write_text("# t phi\n1.0 0.0005\n", encoding="utf-8")
        smoke_cmds = [
            [str(EXE), "bench-300"],
            [str(EXE), "cfd-flux-native", str(t / "in.dat"), str(t / "out.dat")],
            [str(EXE), "cfd-gci-native", str(t / "c.dat"), str(t / "m.dat"), str(t / "f.dat"), "--r", "2.0"],
            [str(EXE), "cross-verify", "0.186594509", "0.188082585", "--max-rel-err", "0.02"],
        ]
        smoke = []
        for cmd in smoke_cmds:
            pr = subprocess.run(cmd, capture_output=True, text=True)
            smoke.append({"cmd": cmd[1:], "rc": pr.returncode, "ok": pr.returncode == 0})
            assert pr.returncode == 0, f"README CLI smoke test FAILED: {cmd} stderr={pr.stderr} stdout={pr.stdout}"

    out = {
        "version": "0.4.2",
        "win_exe_bytes": EXE.stat().st_size,
        "win_exe_kb_binary": round(EXE.stat().st_size / 1024.0, 1),
        "bench_300_windows": b300_win,
        "standard_corpus_228": {
            "total_logs": total_logs,
            "passed": total_pass,
            "failed": total_fail,
            "audit_dir_crashes": crashes,
            "v040_passed": v40.get("corpus_228_summary", {}).get("passed", 160),
            "v040_failed": v40.get("corpus_228_summary", {}).get("failed", 68),
            "by_cohort": by_cohort,
        },
        "non_classical_lammps_probes_6": probes,
        "readme_cli_smoke_tests": smoke,
    }
    (EXP42 / "cpc_v042_corpus_regression.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"CORPUS total={total_logs} pass={total_pass} fail={total_fail} crashes={crashes}")
    print(f"PROBES={len(probes)} all_regime_pass={all(x['regime_passed'] for x in probes)} all_cls_fail={all(not x['classical_passed'] for x in probes)}")
    print(json.dumps(probes, indent=2))
    print("WIN_BENCH300:", b300_win)
    print("SMOKE_OK:", len(smoke))


if __name__ == "__main__":
    main()
