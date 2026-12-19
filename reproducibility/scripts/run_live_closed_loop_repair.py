"""Real 30-task live solver-in-the-loop closed-loop verification & repair experiment
for Elsevier Journal of Computational Science (Q1).

Runs REAL Quantum ESPRESSO pw.x (10 tasks), REAL LAMMPS 2024 (10 tasks), and
REAL OpenFOAM 14 blockMesh/checkMesh/icoFoam (10 tasks) in WSL2 (single-core, 0 GPU, $0 API),
comparing Exit-Code Only vs Banner-Only vs sciverify-rs v0.3.0 MCP Closed-Loop Repair.
"""
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

JOCS = Path(r"<WORK_DIR>")
OUT = JOCS / "experiments"
SCIVERIFY_EXE = Path(r"<REPO_DIR>/target\release\sciverify.exe")
sys.path.insert(0, r"<REPO_DIR>/python")

from sciverify import McpClient  # noqa: E402

WSL_WORK = "/tmp/sciverify_live_closed_loop"
WIN_WORK = Path(r"<WORK_DIR>/experiments\_live_repair_logs")


def run_wsl(cmd: str) -> tuple[int, float]:
    t0 = time.perf_counter()
    p = subprocess.run(
        ["wsl", "-d", "Ubuntu-24.04", "--", "bash", "-lc", f"export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''; {cmd}"],
        capture_output=True,
        text=True,
    )
    return p.returncode, time.perf_counter() - t0


def win_to_wsl(p: Path) -> str:
    s = str(p).replace("\\", "/")
    drive = s[0].lower()
    return f"/mnt/{drive}{s[2:]}"


# =============================================================================
# 1. 10 REAL QUANTUM ESPRESSO pw.x CLOSED-LOOP TASKS
# =============================================================================
def run_qe_live(task_id: str, it: int, params: dict) -> tuple[Path, int, float]:
    out_win = WIN_WORK / "qe" / f"{task_id}_iter{it}.out"
    out_win.parent.mkdir(parents=True, exist_ok=True)
    out_wsl = win_to_wsl(out_win)
    cdir = f"{WSL_WORK}/qe/{task_id}_i{it}"
    pseudo = "/usr/share/espresso/pseudo"
    pw_in = f"""&CONTROL
  calculation = '{params["calc"]}',
  prefix = '{task_id}',
  outdir = '{cdir}/tmp',
  pseudo_dir = '{pseudo}',
  tprnfor = .true.,
  nstep = {params["nstep"]},
/
&SYSTEM
  ibrav = 2,
  celldm(1) = {params["celldm"]},
  nat = 2,
  ntyp = 1,
  ecutwfc = {params["ecut"]},
/
&ELECTRONS
  electron_maxstep = {params["emax"]},
  conv_thr = {params["conv_thr"]},
  mixing_beta = {params["beta"]},
/
&IONS
/
ATOMIC_SPECIES
 Si 28.0855 Si.pz-vbc.UPF
ATOMIC_POSITIONS (alat)
 Si 0.00 0.00 0.00
 Si 0.25 0.25 {params["z2"]}
K_POINTS automatic
 2 2 2 0 0 0
"""
    qe_bin = "/root/opt/qe-7.6-cpu-gcc13-openmpi416/bin/pw.x"
    script = f"mkdir -p '{cdir}/tmp' && cat <<'EOF' > '{cdir}/pw.in'\n{pw_in}\nEOF\n{qe_bin} < '{cdir}/pw.in' > '{out_wsl}' 2>&1"
    rc, sec = run_wsl(script)
    return out_win, rc, sec


def repair_qe(params: dict, vcodes: list[str]) -> dict:
    p = dict(params)
    if "DFT_SCF_NOT_CONVERGED" in vcodes or "DFT_MISSING_CONVERGED_ENERGY" in vcodes:
        p["emax"] = max(60, int(p["emax"]) * 4)
        p["beta"] = 0.4
    if "DFT_SCF_ACCURACY_EXCEEDED" in vcodes:
        p["conv_thr"] = "1.0d-8"
        p["emax"] = max(60, int(p["emax"]))
    if "DFT_RESIDUAL_FORCE_EXCEEDED" in vcodes:
        p["calc"] = "relax"
        p["nstep"] = max(15, int(p["nstep"]) * 5)
    return p


# =============================================================================
# 2. 10 REAL LAMMPS 2024 CLOSED-LOOP TASKS
# =============================================================================
def run_lammps_live(task_id: str, it: int, params: dict) -> tuple[Path, int, float]:
    out_win = WIN_WORK / "lammps" / f"{task_id}_iter{it}.log"
    out_win.parent.mkdir(parents=True, exist_ok=True)
    out_wsl = win_to_wsl(out_win)
    cdir = f"{WSL_WORK}/lammps/{task_id}_i{it}"
    if params["mode"] == "lj_nve":
        in_txt = f"""units lj
atom_style atomic
lattice fcc {params["rho"]}
region box block 0 4 0 4 0 4
create_box 1 box
create_atoms 1 box
mass 1 1.0
velocity all create {params["t_init"]} {params["seed"]}
pair_style lj/cut 2.5
pair_coeff 1 1 1.0 1.0 2.5
neighbor 0.3 bin
neigh_modify delay 0 every 1 check yes
fix 1 all nve
timestep {params["dt"]}
thermo 20
thermo_style custom step temp pe ke etotal
run 200
"""
    else:
        in_txt = f"""units metal
atom_style atomic
lattice fcc 5.26
region box block 0 3 0 3 0 3
create_box 1 box
create_atoms 1 box
mass 1 39.948
velocity all create {params["t_init"]} {params["seed"]}
pair_style lj/cut 8.5
pair_coeff 1 1 0.0104 3.40 8.5
fix 1 all nve
timestep {params["dt"]}
thermo 20
thermo_style custom step temp pe ke etotal
run 100
"""
    script = f"mkdir -p '{cdir}' && cat <<'EOF' > '{cdir}/in.lmp'\n{in_txt}\nEOF\ncd '{cdir}' && lmp -in in.lmp -log '{out_wsl}' > /dev/null 2>&1"
    rc, sec = run_wsl(script)
    return out_win, rc, sec


def repair_lammps(params: dict, vcodes: list[str]) -> dict:
    p = dict(params)
    if "LAMMPS_ENERGY_DRIFT_EXCEEDED" in vcodes or "LAMMPS_INCOMPLETE_OR_LOST_ATOMS" in vcodes or "LAMMPS_NON_FINITE_OUTPUT" in vcodes:
        p["dt"] = round(float(p["dt"]) * 0.25, 6)
    if "LAMMPS_TEMPERATURE_BLOWUP" in vcodes:
        p["t_init"] = min(300.0, float(p["t_init"]) * 0.05) if p["mode"] == "metal" else 1.2
        p["dt"] = min(float(p["dt"]), 0.002)
    return p


# =============================================================================
# 3. 10 REAL OPENFOAM 14 CLOSED-LOOP TASKS (MESH + ICOFOAM)
# =============================================================================
def run_openfoam_live(task_id: str, it: int, params: dict) -> tuple[Path, Path, int, float]:
    mesh_win = WIN_WORK / "openfoam" / f"{task_id}_iter{it}_checkMesh.log"
    solv_win = WIN_WORK / "openfoam" / f"{task_id}_iter{it}_icoFoam.log"
    mesh_win.parent.mkdir(parents=True, exist_ok=True)
    cdir = f"{WSL_WORK}/openfoam/{task_id}_i{it}"
    sx = float(params["sx"])
    x2 = f"{1.0 + sx:.4f}"
    x3 = f"{sx:.4f}"
    script = f"""source /opt/openfoam14/etc/bashrc >/dev/null 2>&1
rm -rf '{cdir}' && mkdir -p '{cdir}'/{{0,constant,system}}
cat <<'EOF' > '{cdir}/system/blockMeshDict'
FoamFile {{ version 2.0; format ascii; class dictionary; object blockMeshDict; }}
scale 0.1;
vertices ( (0 0 0) (1 0 0) ({x2} 1 0) ({x3} 1 0) (0 0 0.1) (1 0 0.1) ({x2} 1 0.1) ({x3} 1 0.1) );
blocks ( hex (0 1 2 3 4 5 6 7) (16 16 1) simpleGrading (1 1 1) );
edges ();
boundary (
    movingWall {{ type wall; faces ( (3 7 6 2) ); }}
    fixedWalls {{ type wall; faces ( (0 4 7 3) (2 6 5 1) (1 5 4 0) ); }}
    frontAndBack {{ type empty; faces ( (0 3 2 1) (4 5 6 7) ); }}
);
mergePatchPairs ();
EOF
cat <<'EOF' > '{cdir}/system/controlDict'
FoamFile {{ version 2.0; format ascii; class dictionary; object controlDict; }}
solver incompressibleFluid;
startFrom startTime; startTime 0; stopAt endTime; endTime 0.08;
deltaT {params["dt"]}; writeControl runTime; writeInterval 0.08;
purgeWrite 0; writeFormat ascii; writePrecision 6; writeCompression off;
timeFormat general; timePrecision 6; runTimeModifiable true;
EOF
cat <<'EOF' > '{cdir}/system/fvSchemes'
FoamFile {{ version 2.0; format ascii; class dictionary; object fvSchemes; }}
ddtSchemes {{ default Euler; }}
gradSchemes {{ default Gauss linear; grad(p) Gauss linear; }}
divSchemes {{ default none; div(phi,U) Gauss linear; }}
laplacianSchemes {{ default Gauss linear corrected; }}
interpolationSchemes {{ default linear; }}
snGradSchemes {{ default corrected; }}
EOF
cat <<'EOF' > '{cdir}/system/fvSolution'
FoamFile {{ version 2.0; format ascii; class dictionary; object fvSolution; }}
solvers {{
    p {{ solver PCG; preconditioner DIC; tolerance {params["tol"]}; relTol 0.01; maxIter {params["maxiter"]}; }}
    pFinal {{ solver PCG; preconditioner DIC; tolerance {params["tol"]}; relTol 0; maxIter {params["maxiter"]}; }}
    U {{ solver smoothSolver; smoother symGaussSeidel; tolerance {params["tol"]}; relTol 0; maxIter {params["maxiter"]}; }}
}}
PISO {{ nCorrectors 2; nNonOrthogonalCorrectors 1; pRefCell 0; pRefValue 0; }}
EOF
cat <<'EOF' > '{cdir}/constant/physicalProperties'
FoamFile {{ version 2.0; format ascii; class dictionary; object physicalProperties; }}
viscosityModel constant;
nu [0 2 -1 0 0 0 0] 0.01;
EOF
cp '{cdir}/constant/physicalProperties' '{cdir}/constant/transportProperties'
cat <<'EOF' > '{cdir}/0/p'
FoamFile {{ version 2.0; format ascii; class volScalarField; object p; }}
dimensions [0 2 -2 0 0 0 0]; internalField uniform 0;
boundaryField {{ movingWall {{ type zeroGradient; }} fixedWalls {{ type zeroGradient; }} frontAndBack {{ type empty; }} }}
EOF
cat <<'EOF' > '{cdir}/0/U'
FoamFile {{ version 2.0; format ascii; class volVectorField; object U; }}
dimensions [0 1 -1 0 0 0 0]; internalField uniform (0 0 0);
boundaryField {{ movingWall {{ type fixedValue; value uniform (1 0 0); }} fixedWalls {{ type noSlip; }} frontAndBack {{ type empty; }} }}
EOF
cd '{cdir}' && blockMesh >/dev/null 2>&1 && checkMesh > '{win_to_wsl(mesh_win)}' 2>&1 && icoFoam > '{win_to_wsl(solv_win)}' 2>&1
"""
    rc, sec = run_wsl(script)
    return mesh_win, solv_win, rc, sec


def repair_openfoam(params: dict, vcodes: list[str]) -> dict:
    p = dict(params)
    if "CFD_MESH_NON_ORTHOGONALITY" in vcodes or "CFD_MESH_SKEWNESS" in vcodes:
        p["sx"] = round(float(p["sx"]) * 0.35, 3)
    if "CFD_COURANT_EXCEEDED" in vcodes or "CFD_CONTINUITY_ERROR_EXCEEDED" in vcodes or "CFD_NON_FINITE_OUTPUT" in vcodes:
        p["dt"] = round(float(p["dt"]) * 0.20, 5)
    if "CFD_RESIDUAL_UNCONVERGED" in vcodes:
        p["tol"] = "1e-6"
        p["maxiter"] = 1000
    return p


def main():
    WIN_WORK.mkdir(parents=True, exist_ok=True)
    qe_tasks = [
        ("qe_01_scf_cut", {"calc": "scf", "celldm": 10.26, "ecut": 18.0, "emax": 1, "nstep": 1, "conv_thr": "1.0d-8", "beta": 0.7, "z2": 0.25}),
        ("qe_02_scf_cut", {"calc": "scf", "celldm": 10.20, "ecut": 18.0, "emax": 2, "nstep": 1, "conv_thr": "1.0d-8", "beta": 0.7, "z2": 0.25}),
        ("qe_03_scf_cut", {"calc": "scf", "celldm": 10.30, "ecut": 20.0, "emax": 2, "nstep": 1, "conv_thr": "1.0d-9", "beta": 0.7, "z2": 0.25}),
        ("qe_04_loose_thr", {"calc": "scf", "celldm": 10.26, "ecut": 18.0, "emax": 60, "nstep": 1, "conv_thr": "1.0d-2", "beta": 0.7, "z2": 0.25}),
        ("qe_05_loose_thr", {"calc": "scf", "celldm": 10.22, "ecut": 20.0, "emax": 60, "nstep": 1, "conv_thr": "5.0d-3", "beta": 0.7, "z2": 0.25}),
        ("qe_06_force_unrel", {"calc": "relax", "celldm": 10.26, "ecut": 18.0, "emax": 60, "nstep": 1, "conv_thr": "1.0d-8", "beta": 0.7, "z2": 0.285}),
        ("qe_07_force_unrel", {"calc": "relax", "celldm": 10.26, "ecut": 18.0, "emax": 60, "nstep": 1, "conv_thr": "1.0d-8", "beta": 0.7, "z2": 0.215}),
        ("qe_08_force_unrel", {"calc": "relax", "celldm": 10.20, "ecut": 18.0, "emax": 60, "nstep": 1, "conv_thr": "1.0d-8", "beta": 0.7, "z2": 0.280}),
        ("qe_09_both_scf_f", {"calc": "relax", "celldm": 10.26, "ecut": 18.0, "emax": 2, "nstep": 1, "conv_thr": "1.0d-8", "beta": 0.7, "z2": 0.275}),
        ("qe_10_both_thr_f", {"calc": "relax", "celldm": 10.30, "ecut": 18.0, "emax": 60, "nstep": 1, "conv_thr": "1.0d-2", "beta": 0.7, "z2": 0.225}),
    ]
    lmp_tasks = [
        ("lmp_01_drift", {"mode": "lj_nve", "rho": 0.92, "t_init": 2.3, "dt": 0.025, "seed": 1001}),
        ("lmp_02_drift", {"mode": "lj_nve", "rho": 0.92, "t_init": 2.3, "dt": 0.027, "seed": 1002}),
        ("lmp_03_drift", {"mode": "lj_nve", "rho": 0.90, "t_init": 2.5, "dt": 0.026, "seed": 1003}),
        ("lmp_04_drift", {"mode": "lj_nve", "rho": 0.94, "t_init": 2.2, "dt": 0.026, "seed": 1004}),
        ("lmp_05_drift", {"mode": "lj_nve", "rho": 0.92, "t_init": 2.4, "dt": 0.028, "seed": 1005}),
        ("lmp_06_drift", {"mode": "lj_nve", "rho": 0.95, "t_init": 2.1, "dt": 0.030, "seed": 1006}),
        ("lmp_07_drift", {"mode": "lj_nve", "rho": 0.92, "t_init": 2.3, "dt": 0.034, "seed": 1007}),
        ("lmp_08_temp", {"mode": "metal", "rho": 0.0, "t_init": 7000.0, "dt": 0.0005, "seed": 2001}),
        ("lmp_09_temp", {"mode": "metal", "rho": 0.0, "t_init": 9500.0, "dt": 0.0005, "seed": 2002}),
        ("lmp_10_temp", {"mode": "metal", "rho": 0.0, "t_init": 12000.0, "dt": 0.0005, "seed": 2003}),
    ]
    of_tasks = [
        ("of_01_nonortho", {"sx": 2.6, "dt": 0.003, "tol": "1e-6", "maxiter": 1000}),
        ("of_02_nonortho", {"sx": 3.2, "dt": 0.003, "tol": "1e-6", "maxiter": 1000}),
        ("of_03_nonortho", {"sx": 4.0, "dt": 0.003, "tol": "1e-6", "maxiter": 1000}),
        ("of_04_cfl", {"sx": 0.2, "dt": 0.015, "tol": "1e-6", "maxiter": 1000}),
        ("of_05_cfl", {"sx": 0.4, "dt": 0.020, "tol": "1e-6", "maxiter": 1000}),
        ("of_06_cfl", {"sx": 0.0, "dt": 0.025, "tol": "1e-6", "maxiter": 1000}),
        ("of_07_res", {"sx": 0.0, "dt": 0.003, "tol": "0.5", "maxiter": 1}),
        ("of_08_res", {"sx": 0.3, "dt": 0.003, "tol": "0.5", "maxiter": 2}),
        ("of_09_combo", {"sx": 3.0, "dt": 0.018, "tol": "1e-6", "maxiter": 1000}),
        ("of_10_combo", {"sx": 2.8, "dt": 0.016, "tol": "0.5", "maxiter": 1}),
    ]

    records = []
    with McpClient(binary=SCIVERIFY_EXE) as client:
        # Run QE tasks
        for tid, init_p in qe_tasks:
            params = dict(init_p)
            hist = []
            for it in range(1, 5):
                log_p, rc, solve_s = run_qe_live(tid, it, params)
                txt = log_p.read_text(encoding="utf-8", errors="ignore")
                t_v = time.perf_counter()
                rec = client.call_tool("verify_dft", {"path": str(log_p)})
                verify_ms = (time.perf_counter() - t_v) * 1000.0
                vcodes = [v["code"] for v in rec["violations"]]
                hist.append({
                    "iter": it, "rc": rc, "banner_ok": "JOB DONE." in txt,
                    "solve_s": round(solve_s, 3), "verify_ms": round(verify_ms, 3),
                    "passed": rec["passed"], "violations": vcodes, "metrics": rec["metrics"],
                    "sha256": rec["artifact_sha256"][:16],
                })
                if rec["passed"]:
                    break
                params = repair_qe(params, vcodes)
            records.append({"domain": "dft_pwscf", "task_id": tid, "initial_rc0": hist[0]["rc"] == 0, "initial_banner_ok": hist[0]["banner_ok"], "initial_passed": hist[0]["passed"], "final_passed": hist[-1]["passed"], "iters": len(hist), "history": hist})

        # Run LAMMPS tasks
        for tid, init_p in lmp_tasks:
            params = dict(init_p)
            hist = []
            for it in range(1, 5):
                log_p, rc, solve_s = run_lammps_live(tid, it, params)
                txt = log_p.read_text(encoding="utf-8", errors="ignore")
                t_v = time.perf_counter()
                rec = client.call_tool("verify_lammps", {"path": str(log_p)})
                verify_ms = (time.perf_counter() - t_v) * 1000.0
                vcodes = [v["code"] for v in rec["violations"]]
                banner_ok = ("Total wall time:" in txt) and ("ERROR:" not in txt) and ("Lost atoms" not in txt)
                hist.append({
                    "iter": it, "rc": rc, "banner_ok": banner_ok,
                    "solve_s": round(solve_s, 3), "verify_ms": round(verify_ms, 3),
                    "passed": rec["passed"], "violations": vcodes, "metrics": rec["metrics"],
                    "sha256": rec["artifact_sha256"][:16],
                })
                if rec["passed"]:
                    break
                params = repair_lammps(params, vcodes)
            records.append({"domain": "md_lammps", "task_id": tid, "initial_rc0": hist[0]["rc"] == 0, "initial_banner_ok": hist[0]["banner_ok"], "initial_passed": hist[0]["passed"], "final_passed": hist[-1]["passed"], "iters": len(hist), "history": hist})

        # Run OpenFOAM tasks
        for tid, init_p in of_tasks:
            params = dict(init_p)
            hist = []
            for it in range(1, 5):
                mesh_p, solv_p, rc, solve_s = run_openfoam_live(tid, it, params)
                mtxt = mesh_p.read_text(encoding="utf-8", errors="ignore")
                stxt = solv_p.read_text(encoding="utf-8", errors="ignore")
                t_v = time.perf_counter()
                rec = client.call_tool("verify_cfd", {"path": str(mesh_p), "solver_path": str(solv_p)})
                verify_ms = (time.perf_counter() - t_v) * 1000.0
                vcodes = [v["code"] for v in rec["violations"]]
                banner_ok = ("Mesh OK." in mtxt) and any(l.strip() == "End" for l in stxt.splitlines())
                hist.append({
                    "iter": it, "rc": rc, "banner_ok": banner_ok,
                    "solve_s": round(solve_s, 3), "verify_ms": round(verify_ms, 3),
                    "passed": rec["passed"], "violations": vcodes, "metrics": rec["metrics"],
                    "sha256": rec["artifact_sha256"][:16],
                })
                if rec["passed"]:
                    break
                params = repair_openfoam(params, vcodes)
            records.append({"domain": "cfd_openfoam", "task_id": tid, "initial_rc0": hist[0]["rc"] == 0, "initial_banner_ok": hist[0]["banner_ok"], "initial_passed": hist[0]["passed"], "final_passed": hist[-1]["passed"], "iters": len(hist), "history": hist})

    # Aggregate statistics
    n = len(records)
    init_fail_n = sum(1 for r in records if not r["initial_passed"])
    exit_code_false_accepts = sum(1 for r in records if (not r["initial_passed"]) and r["initial_rc0"])
    banner_false_accepts = sum(1 for r in records if (not r["initial_passed"]) and r["initial_banner_ok"])
    mcp_final_converged = sum(1 for r in records if r["final_passed"])
    total_solve_s = sum(step["solve_s"] for r in records for step in r["history"])
    total_verify_s = sum(step["verify_ms"] / 1000.0 for r in records for step in r["history"])

    by_dom = {}
    for dom in ["dft_pwscf", "md_lammps", "cfd_openfoam"]:
        sub = [r for r in records if r["domain"] == dom]
        by_dom[dom] = {
            "tasks": len(sub),
            "initial_valid": sum(1 for r in sub if r["initial_passed"]),
            "exit_code_silent_commits": sum(1 for r in sub if (not r["initial_passed"]) and r["initial_rc0"]),
            "banner_silent_commits": sum(1 for r in sub if (not r["initial_passed"]) and r["initial_banner_ok"]),
            "mcp_repaired_valid": sum(1 for r in sub if r["final_passed"]),
            "mean_iters": round(statistics.mean([r["iters"] for r in sub]), 2),
            "mean_solve_s_per_iter": round(statistics.mean([s["solve_s"] for r in sub for s in r["history"]]), 3),
            "mean_verify_ms_per_iter": round(statistics.mean([s["verify_ms"] for r in sub for s in r["history"]]), 3),
        }

    out = {
        "total_tasks": n,
        "initial_invalid_tasks": init_fail_n,
        "exit_code_harness_silent_violation_pct": round(100.0 * exit_code_false_accepts / max(n, 1), 2),
        "banner_harness_silent_violation_pct": round(100.0 * banner_false_accepts / max(n, 1), 2),
        "sciverify_mcp_final_valid_pct": round(100.0 * mcp_final_converged / max(n, 1), 2),
        "sciverify_mcp_committed_violation_pct": round(100.0 * (n - mcp_final_converged) / max(n, 1), 2),
        "mean_iters_to_converge": round(statistics.mean([r["iters"] for r in records]), 2),
        "total_solver_wall_s": round(total_solve_s, 3),
        "total_verify_wall_s": round(total_verify_s, 4),
        "verify_overhead_pct_of_solver": round(100.0 * total_verify_s / max(total_solve_s, 1e-6), 4),
        "by_domain": by_dom,
        "tasks": records,
    }
    (OUT / "jocs_live_30task_closed_loop.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "tasks"}, indent=2))


if __name__ == "__main__":
    main()
