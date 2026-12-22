"""Three-scale independent multi-solver cross-verification + native signed CFD flux + n=25 cold MCP (v0.4.2).

Closes C3, C4, M2, m6:
  1. Quantum Chemistry: unmodified Tier-A ORCA 5.0 H2O/STO-3G (RHF, MP2, CCSD, CCSD(T))
     read losslessly (12 decimals) from v0.4.2 sciverify JSON receipts vs independent PySCF 2.15.1.
  2. Atomistic MD: 256-atom FCC LJ crystal (4x4x4, rho*=0.84, L_box=6.7296 > 2*rc=5.0)
     LAMMPS 2024 vs direct unshifted Python LJ / ASE 3.22.1 shifted LennardJones (+ mismatch FAIL control).
  3. Continuum CFD: GENUINE pressure-driven 2D laminar Hagen-Poiseuille channel in OpenFOAM 14
     (fixedValue p=2.4/0.0, zeroGradient U on inlet/outlet — NO prescribed inlet parabola!)
     vs independent SciPy 2nd-order FD + analytical Hagen-Poiseuille (Q, u_max, tau_w/rho).
     Also verifies native Rust `sciverify cfd-flux-native` on raw signed `.dat` files and proves
     same-sign corruption (+q, +q = 200% mass source) is REJECTED with ratio=2.0.
  4. Quiet-disk cold MCP initialize latency (n=25 consecutive spawns).
"""
import json
import math
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(r"C:\AI-Native\workspaces\P8_CAREER_PORTFOLIO_HUB\sciverify_full_q1_ssot")
REPO = Path(r"C:\AI-Native\workspaces\P8_CAREER_PORTFOLIO_HUB\sciverify-rs")
CORPUS_ORCA = ROOT / "corpus_v031" / "qchem_orca"
EXP = ROOT / "experiments_v042"
EXP.mkdir(parents=True, exist_ok=True)
SCIVERIFY_EXE = REPO / "target" / "release" / "sciverify.exe"

sys.path.insert(0, str(REPO / "python"))
from sciverify import McpClient  # noqa: E402


def win_to_wsl(p: Path) -> str:
    s = str(p.resolve()).replace("\\", "/")
    return f"/mnt/{s[0].lower()}{s[2:]}" if len(s) >= 2 and s[1] == ":" else s


def run_sciverify_xv(val_a: float, val_b: float, max_rel_err: float = 1e-4) -> dict:
    proc = subprocess.run(
        [str(SCIVERIFY_EXE), "cross-verify", repr(val_a), repr(val_b), "--max-rel-err", str(max_rel_err)],
        capture_output=True, text=True, check=False,
    )
    return json.loads(proc.stdout)


def extract_orca_rhf_eh(orca_log: Path) -> float:
    txt = orca_log.read_text(encoding="utf-8", errors="ignore")
    # Prefer ORCA CCSD Reference energy (9 decimals: -74.963574242) over 8-decimal Total Energy header
    m_ref = re.findall(r"Reference energy\s+\.+\s*([+-]?\d+\.\d+)", txt)
    if m_ref:
        return float(m_ref[-1])
    m = re.findall(r"Total Energy\s*:\s*([+-]?\d+\.\d+)\s*Eh", txt)
    if not m:
        raise RuntimeError(f"Could not find RHF Total Energy in {orca_log}")
    return float(m[-1])


def pair1_orca_vs_pyscf() -> dict:
    orca_mp2_path = CORPUS_ORCA / "cclib_basicORCA5.0_water_mp2.out"
    orca_ccsd_path = CORPUS_ORCA / "cclib_basicORCA5.0_water_ccsd.out"
    orca_ccsdt_path = CORPUS_ORCA / "cclib_basicORCA5.0_water_ccsd_t.out"

    orca_gate = {}
    for k, p in [("mp2", orca_mp2_path), ("ccsd", orca_ccsd_path), ("ccsdt", orca_ccsdt_path)]:
        raw_out = subprocess.run([str(SCIVERIFY_EXE), "orca", str(p)], capture_output=True, text=True, check=True).stdout
        rec = json.loads(raw_out)
        orca_gate[k] = {
            "passed": rec["passed"],
            "sha256": rec["artifact_sha256"],
            "final_energy_eh": rec["metrics"]["final_energy_eh"],
            "raw_json_metric_token": re.search(r'"final_energy_eh":([^,}]+)', raw_out).group(1),
        }

    rhf_orca = extract_orca_rhf_eh(orca_ccsd_path)

    pyscf_script = r"""
import json, pyscf
from pyscf import gto, scf, mp, cc
mol = gto.M(
    atom='''
    O 1.784914 1.262422 0.511985
    H 2.648237 1.072929 0.131631
    H 1.183168 1.256816 -0.238835
    ''',
    basis='sto-3g',
    unit='Angstrom',
    charge=0,
    spin=0,
    verbose=0,
)
mf = scf.RHF(mol)
mf.conv_tol = 1e-12
mf.conv_tol_grad = 1e-9
e_rhf = float(mf.kernel())
my_mp = mp.MP2(mf, frozen=1).run()
e_mp2_fc = float(my_mp.e_tot)
my_mp_ae = mp.MP2(mf, frozen=0).run()
e_mp2_ae = float(my_mp_ae.e_tot)
my_cc = cc.CCSD(mf, frozen=1)
my_cc.conv_tol = 1e-10
my_cc.conv_tol_normt = 1e-8
my_cc.kernel()
e_ccsd_fc = float(my_cc.e_tot)
e_t_fc = float(my_cc.ccsd_t())
e_ccsdt_fc = e_ccsd_fc + e_t_fc
print(json.dumps({
    "pyscf_version": pyscf.__version__,
    "rhf_eh": e_rhf,
    "mp2_fc_eh": e_mp2_fc,
    "mp2_ae_eh": e_mp2_ae,
    "ccsd_fc_eh": e_ccsd_fc,
    "triples_fc_eh": e_t_fc,
    "ccsdt_fc_eh": e_ccsdt_fc,
}))
"""
    proc = subprocess.run(
        ["wsl", "-d", "Ubuntu-24.04", "--", "env", "CUDA_VISIBLE_DEVICES=", "OMP_NUM_THREADS=1",
         "/tmp/pyscf_venv/bin/python", "-c", pyscf_script],
        capture_output=True, text=True, check=True, timeout=60,
    )
    ps = json.loads(proc.stdout.strip().splitlines()[-1])

    e_orca = {
        "rhf_eh": rhf_orca,
        "mp2_eh": orca_gate["mp2"]["final_energy_eh"],
        "ccsd_eh": orca_gate["ccsd"]["final_energy_eh"],
        "ccsdt_eh": orca_gate["ccsdt"]["final_energy_eh"],
    }
    mp2_key = "mp2_fc_eh" if abs(ps["mp2_fc_eh"] - e_orca["mp2_eh"]) < abs(ps["mp2_ae_eh"] - e_orca["mp2_eh"]) else "mp2_ae_eh"

    comparisons = {
        "RHF": run_sciverify_xv(e_orca["rhf_eh"], ps["rhf_eh"], 1e-6),
        f"MP2 ({'frozen-core' if mp2_key == 'mp2_fc_eh' else 'all-electron'})": run_sciverify_xv(e_orca["mp2_eh"], ps[mp2_key], 1e-5),
        "CCSD (frozen-core)": run_sciverify_xv(e_orca["ccsd_eh"], ps["ccsd_fc_eh"], 1e-5),
        "CCSD(T) (frozen-core)": run_sciverify_xv(e_orca["ccsdt_eh"], ps["ccsdt_fc_eh"], 1e-5),
    }
    return {
        "scale": "Quantum Chemistry (Molecule)",
        "system": "H2O / STO-3G (unmodified Tier-A ORCA 5.0 12-decimal logs read losslessly via v0.4.2 JSON vs. independent PySCF)",
        "solvers": ["ORCA 5.0 (cclib Tier-A archive)", f"PySCF {ps['pyscf_version']}"],
        "orca_sciverify_gates": orca_gate,
        "orca_energies_eh": e_orca,
        "pyscf_energies_eh": ps,
        "mp2_matched_convention": mp2_key,
        "cross_verify_results": {
            k: {
                "passed": v["passed"],
                "value_a": v["metrics"]["value_a"],
                "value_b": v["metrics"]["value_b"],
                "relative_error": v["metrics"]["relative_error"],
                "matching_significant_digits": v["metrics"]["matching_significant_digits"],
            }
            for k, v in comparisons.items()
        },
    }


def pair2_lammps_vs_ase() -> dict:
    wdir = EXP / "_xv_lammps_ase"
    if wdir.exists():
        shutil.rmtree(wdir)
    wdir.mkdir(parents=True)

    # 256-atom FCC LJ crystal (4x4x4 cubic cells, rho*=0.84 => L_box=6.7296 > 2*rc=5.0, no self-image wrapping)
    rho = 0.84
    rc = 2.5
    n_atoms = 4 * 4 * 4 * 4
    in_lmp = f"""units lj
atom_style atomic
lattice fcc {rho}
region box block 0 4 0 4 0 4
create_box 1 box
create_atoms 1 box
mass 1 1.0
velocity all create 1.0 12345
pair_style lj/cut {rc}
pair_modify shift no tail no
pair_coeff 1 1 1.0 1.0 {rc}
fix 1 all nve
timestep 0.002
thermo 1
thermo_style custom step temp pe ke etotal
thermo_modify format float %.15g
run 10
"""
    (wdir / "in.lmp").write_text(in_lmp, encoding="utf-8")
    wsl_d = win_to_wsl(wdir)
    subprocess.run(
        ["wsl", "-d", "Ubuntu-24.04", "--", "bash", "-lc",
         f"cd '{wsl_d}' && OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' lmp -in in.lmp -log log.lammps > /dev/null 2>&1"],
        check=True, timeout=60,
    )
    lmp_log = wdir / "log.lammps"
    lmp_gate = json.loads(subprocess.run([str(SCIVERIFY_EXE), "lammps", str(lmp_log)], capture_output=True, text=True, check=True).stdout)

    def read_step0_pe_total(lp: Path) -> float:
        lines = lp.read_text(encoding="utf-8").splitlines()
        for i, ln in enumerate(lines):
            if ln.strip().startswith("Step") and "PotEng" in ln:
                return float(lines[i + 1].split()[2]) * n_atoms
        raise RuntimeError(f"Could not parse Step 0 PotEng in {lp}")

    lmp_pe_total = read_step0_pe_total(lmp_log)

    in_lmp_shifted = in_lmp.replace("pair_modify shift no tail no", "pair_modify shift yes tail no")
    (wdir / "in_shifted.lmp").write_text(in_lmp_shifted, encoding="utf-8")
    subprocess.run(
        ["wsl", "-d", "Ubuntu-24.04", "--", "bash", "-lc",
         f"cd '{wsl_d}' && OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' lmp -in in_shifted.lmp -log log_shifted.lammps > /dev/null 2>&1"],
        check=True, timeout=60,
    )
    lmp_pe_shifted_total = read_step0_pe_total(wdir / "log_shifted.lammps")

    ase_script = f"""
import json, inspect, ase
from ase.build import bulk
from ase.calculators.lj import LennardJones
rho = {rho}
l_lat = (4.0 / rho) ** (1.0 / 3.0)
atoms = bulk('Ar', 'fcc', a=l_lat, cubic=True).repeat((4, 4, 4))
sig = inspect.signature(LennardJones.__init__)
atoms.calc = LennardJones(sigma=1.0, epsilon=1.0, rc={rc}, smooth=False)
e_ase = float(atoms.get_potential_energy())
pos = atoms.get_positions()
cell = atoms.get_cell().lengths()
rc2 = {rc} ** 2
e_direct = 0.0
n = len(pos)
for i in range(n):
    for j in range(i + 1, n):
        d = pos[j] - pos[i]
        for k in range(3):
            d[k] -= cell[k] * round(d[k] / cell[k])
        r2 = float(d[0]*d[0] + d[1]*d[1] + d[2]*d[2])
        if r2 < rc2:
            sr2 = 1.0 / r2
            sr6 = sr2 * sr2 * sr2
            e_direct += 4.0 * (sr6 * sr6 - sr6)
print(json.dumps({{
    "ase_version": ase.__version__,
    "n_atoms": n,
    "cubic_a": l_lat,
    "l_box": float(cell[0]),
    "ase_pe_total": e_ase,
    "direct_unshifted_lj_pe": e_direct,
    "ase_has_shift_param": "shift" in sig.parameters,
}}))
"""
    proc = subprocess.run(
        ["wsl", "-d", "Ubuntu-24.04", "--", "env", "CUDA_VISIBLE_DEVICES=", "python3", "-c", ase_script],
        capture_output=True, text=True, check=True, timeout=60,
    )
    ase_out = json.loads(proc.stdout.strip().splitlines()[-1])

    xv_direct = run_sciverify_xv(lmp_pe_total, ase_out["direct_unshifted_lj_pe"], 1e-6)
    xv_ase_shifted = run_sciverify_xv(lmp_pe_shifted_total, ase_out["ase_pe_total"], 1e-6)
    xv_mismatch = run_sciverify_xv(lmp_pe_total, ase_out["ase_pe_total"], 1e-6)
    shutil.rmtree(wdir)
    return {
        "scale": "Atomistic Molecular Dynamics (Static Step-0 Energy)",
        "system": "256-atom FCC Lennard-Jones crystal (4x4x4 cubic cells, rho*=0.84, L_box=6.7296 > 2*rc=5.0)",
        "solvers": ["LAMMPS 2024 (C++)", f"ASE {ase_out['ase_version']} + direct Python LJ reference"],
        "lammps_sciverify_gate": {
            "passed": lmp_gate["passed"],
            "sha256": lmp_gate["artifact_sha256"],
            "lammps_units_lj": lmp_gate["metrics"].get("lammps_units_lj"),
        },
        "lammps_pe_total": lmp_pe_total,
        "lammps_pe_shifted_total": lmp_pe_shifted_total,
        "ase_out": ase_out,
        "cross_verify_lammps_vs_direct_unshifted_py": {
            "passed": xv_direct["passed"],
            "relative_error": xv_direct["metrics"]["relative_error"],
            "matching_significant_digits": xv_direct["metrics"]["matching_significant_digits"],
        },
        "cross_verify_lammps_shifted_vs_ase_lj": {
            "passed": xv_ase_shifted["passed"],
            "relative_error": xv_ase_shifted["metrics"]["relative_error"],
            "matching_significant_digits": xv_ase_shifted["metrics"]["matching_significant_digits"],
        },
        "cross_verify_lammps_vs_ase_lj": {
            "passed": xv_mismatch["passed"],
            "relative_error": xv_mismatch["metrics"]["relative_error"],
            "matching_significant_digits": xv_mismatch["metrics"]["matching_significant_digits"],
            "note": "Intentional convention-mismatch check: LAMMPS shift=no vs ASE 3.22.1 default shifted LJ caught as FAIL.",
        },
    }


def pair3_pressure_driven_openfoam_vs_fd() -> dict:
    # GENUINE pressure-driven 2D laminar Hagen-Poiseuille channel in OpenFOAM 14:
    # fixedValue p=2.4 m^2/s^2 at inlet, p=0.0 at outlet; zeroGradient U at BOTH inlet & outlet!
    # Parabolic velocity profile develops purely from the pressure gradient dp/dx = -6.0 m/s^2.
    # Channel: L=0.4 m, H=0.1 m, W=0.01 m, nu=0.01 m^2/s, 40x40 grid.
    # Analytical: u_max = 0.75 m/s, Q = 5.0e-4 m^3/s, wall shear |tau_w/rho| = nu*6*Ubar/H = 0.30 m^2/s^2.
    out_dir = EXP / "openfoam14_poiseuille_pressure_driven"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    of_sh = f"""#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
set +u; source /opt/openfoam14/etc/bashrc; set -u
WORK="/tmp/sciverify_v042_poiseuille_pd"
OUT="{win_to_wsl(out_dir)}"
rm -rf "$WORK"; mkdir -p "$WORK"/{{0,constant,system}}
cat > "$WORK/system/blockMeshDict" <<'EOF'
FoamFile {{ version 2.0; format ascii; class dictionary; object blockMeshDict; }}
scale 0.1;
vertices (
  (0 0 0) (4 0 0) (4 1 0) (0 1 0)
  (0 0 0.1) (4 0 0.1) (4 1 0.1) (0 1 0.1)
);
blocks ( hex (0 1 2 3 4 5 6 7) (40 40 1) simpleGrading (1 1 1) );
edges ();
boundary (
  inlet {{ type patch; faces ( (0 4 7 3) ); }}
  outlet {{ type patch; faces ( (2 6 5 1) ); }}
  walls {{ type wall; faces ( (3 7 6 2) (1 5 4 0) ); }}
  frontAndBack {{ type empty; faces ( (0 3 2 1) (4 5 6 7) ); }}
);
mergePatchPairs ();
EOF
cat > "$WORK/system/controlDict" <<'EOF'
FoamFile {{ version 2.0; format ascii; class dictionary; object controlDict; }}
solver          incompressibleFluid;
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         2.0;
deltaT          0.002;
writeControl    runTime;
writeInterval   2.0;
writeFormat     ascii;
writePrecision  12;
writeCompression off;
timeFormat      general;
timePrecision   6;
runTimeModifiable true;
functions
{{
    inletFlux {{
        type surfaceFieldValue; libs ("libfieldFunctionObjects.so");
        writeControl timeStep; writeInterval 250; writeFields false;
        operation sum; patch inlet; fields (phi);
    }}
    outletFlux {{
        type surfaceFieldValue; libs ("libfieldFunctionObjects.so");
        writeControl timeStep; writeInterval 250; writeFields false;
        operation sum; patch outlet; fields (phi);
    }}
    volMaxU {{
        type volFieldValue; libs ("libfieldFunctionObjects.so");
        writeControl timeStep; writeInterval 250; writeFields false;
        operation maxMag; cellZone all; fields (U);
    }}
    inletMeanP {{
        type surfaceFieldValue; libs ("libfieldFunctionObjects.so");
        writeControl timeStep; writeInterval 250; writeFields false;
        operation areaAverage; patch inlet; fields (p);
    }}
}}
EOF
cat > "$WORK/system/fvSchemes" <<'EOF'
FoamFile {{ version 2.0; format ascii; class dictionary; object fvSchemes; }}
ddtSchemes {{ default Euler; }}
gradSchemes {{ default Gauss linear; grad(p) Gauss linear; }}
divSchemes {{ default none; div(phi,U) Gauss linear; }}
laplacianSchemes {{ default Gauss linear orthogonal; }}
interpolationSchemes {{ default linear; }}
snGradSchemes {{ default orthogonal; }}
EOF
cat > "$WORK/system/fvSolution" <<'EOF'
FoamFile {{ version 2.0; format ascii; class dictionary; object fvSolution; }}
solvers {{
  p {{ solver PCG; preconditioner DIC; tolerance 1e-10; relTol 0.001; maxIter 1000; }}
  pFinal {{ $p; relTol 0; }}
  U {{ solver smoothSolver; smoother symGaussSeidel; tolerance 1e-10; relTol 0; maxIter 1000; }}
}}
PISO {{ nCorrectors 3; nNonOrthogonalCorrectors 0; }}
EOF
cat > "$WORK/constant/physicalProperties" <<'EOF'
FoamFile {{ version 2.0; format ascii; class dictionary; object physicalProperties; }}
viscosityModel constant;
nu [0 2 -1 0 0 0 0] 0.01;
EOF
cp "$WORK/constant/physicalProperties" "$WORK/constant/transportProperties"
cat > "$WORK/0/p" <<'EOF'
FoamFile {{ version 2.0; format ascii; class volScalarField; object p; }}
dimensions [0 2 -2 0 0 0 0];
internalField uniform 0;
boundaryField {{
  inlet {{ type fixedValue; value uniform 2.4; }}
  outlet {{ type fixedValue; value uniform 0; }}
  walls {{ type zeroGradient; }}
  frontAndBack {{ type empty; }}
}}
EOF
cat > "$WORK/0/U" <<'EOF'
FoamFile {{ version 2.0; format ascii; class volVectorField; object U; }}
dimensions [0 1 -1 0 0 0 0];
internalField uniform (0 0 0);
boundaryField {{
  inlet {{ type zeroGradient; }}
  outlet {{ type zeroGradient; }}
  walls {{ type noSlip; }}
  frontAndBack {{ type empty; }}
}}
EOF
cd "$WORK"
blockMesh > "$OUT/poiseuille_blockMesh.log" 2>&1
icoFoam > "$OUT/poiseuille_icoFoam.log" 2>&1
cp postProcessing/inletFlux/0/surfaceFieldValue.dat "$OUT/inletFlux.dat"
cp postProcessing/outletFlux/0/surfaceFieldValue.dat "$OUT/outletFlux.dat"
cp postProcessing/volMaxU/0/volFieldValue.dat "$OUT/volMaxU.dat"
cp postProcessing/inletMeanP/0/surfaceFieldValue.dat "$OUT/inletMeanP.dat"
cp 2/U "$OUT/U_final_field"
rm -rf "$WORK"
"""
    sh_p = EXP / "_run_poiseuille_pd.sh"
    sh_p.write_text(of_sh, encoding="utf-8", newline="\n")
    subprocess.run(["wsl", "-d", "Ubuntu-24.04", "--", "bash", win_to_wsl(sh_p)], check=True, timeout=120)
    sh_p.unlink()

    def last_val(p: Path) -> float:
        for ln in reversed(p.read_text(encoding="utf-8").splitlines()):
            s = ln.strip()
            if not s or s.startswith("#"):
                continue
            return float(s.split()[-1].strip("()"))
        raise RuntimeError(f"Empty dat: {p}")

    q_in = last_val(out_dir / "inletFlux.dat")
    q_out = last_val(out_dir / "outletFlux.dat")
    u_max_of = last_val(out_dir / "volMaxU.dat")
    dp_of = last_val(out_dir / "inletMeanP.dat")

    # Extract wall shear |tau_w/rho| = nu * 2 * u_cell0 / dy directly from OpenFOAM 2/U internalField
    # (exact 2nd-order cell-center wall gradient for uniform 40x40 grid with noSlip wall BC)
    import numpy as np
    from scipy.sparse import diags
    from scipy.sparse.linalg import spsolve
    H, L, W, nu, dp_exact = 0.1, 0.4, 0.01, 0.01, 2.4
    dp_dx = -dp_exact / L  # -6.0 m/s^2
    N = 40
    dy = H / N
    tau_w_of = None
    profile_l2_rel_err = None
    u_fld = out_dir / "U_final_field"
    if u_fld.exists():
        ft = u_fld.read_text(encoding="utf-8")
        m = re.search(r"internalField\s+nonuniform\s+List<vector>\s*(\d+)\s*\((.*?)\)\s*;", ft, re.S)
        if m and int(m.group(1)) == 40 * 40:
            vecs = re.findall(r"\(([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s+[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\s+[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\)", m.group(2))
            u_grid = np.array([float(v) for v in vecs]).reshape((40, 40))  # (j, i) row-major
            u_row_bot = float(np.mean(u_grid[0, :]))
            u_row_top = float(np.mean(u_grid[-1, :]))
            tau_w_of = float(nu * (u_row_bot + u_row_top) / dy)  # mean of 2*u_0/dy and 2*u_last/dy
            u_y_of = np.mean(u_grid, axis=1)
            y_cc = (np.arange(N) + 0.5) * dy
            u_y_exact = (-dp_dx / (2.0 * nu)) * y_cc * (H - y_cc)
            profile_l2_rel_err = float(np.linalg.norm(u_y_of - u_y_exact) / np.linalg.norm(u_y_exact))

    main = -2.0 * np.ones(N)
    main[0] = -3.0
    main[-1] = -3.0
    off = np.ones(N - 1)
    A = diags([off, main, off], [-1, 0, 1], format="csc") / (dy * dy)
    u_fd = spsolve(A, np.full(N, dp_dx / nu))
    u_max_fd = float(np.max(u_fd))
    q_fd = float(np.sum(u_fd) * dy * W)
    tau_w_fd = float(nu * (2.0 * u_fd[0] / dy))  # ghost-cell wall gradient = (u_0 - (-u_0))/dy = 2*u_0/dy
    # Analytical exact Hagen-Poiseuille
    u_max_exact = (-dp_dx) * H * H / (8.0 * nu)  # 0.75 m/s
    q_exact = (-dp_dx) * H**3 * W / (12.0 * nu)  # 5.0e-4 m^3/s
    tau_w_exact = (-dp_dx) * H / 2.0             # 0.30 m^2/s^2

    # Native Rust standalone signed patch-flux check (DIRECTLY reading OpenFOAM .dat files!)
    flux_proc = subprocess.run(
        [str(SCIVERIFY_EXE), "cfd-flux-native", str(out_dir / "inletFlux.dat"), str(out_dir / "outletFlux.dat"),
         "--solver-log", str(out_dir / "poiseuille_icoFoam.log")],
        capture_output=True, text=True, check=False,
    )
    flux_rec = json.loads(flux_proc.stdout)

    # Negative corruption test: flip ONLY leading minus sign of the flux value (NOT exponent `e-04`!)
    corrupt_inlet = out_dir / "_corrupt_same_sign_inletFlux.dat"
    raw_in = (out_dir / "inletFlux.dat").read_text(encoding="utf-8")
    corrupt_inlet.write_text(
        re.sub(r"(\s)-(\d)", r"\1\2", raw_in),
        encoding="utf-8",
    )
    bad_proc = subprocess.run(
        [str(SCIVERIFY_EXE), "cfd-flux-native", str(corrupt_inlet), str(out_dir / "outletFlux.dat")],
        capture_output=True, text=True, check=False,
    )
    corrupt_rec = json.loads(bad_proc.stdout)
    corrupt_inlet.unlink()

    xv = {
        "Q_OF14_vs_SciPy_FD": run_sciverify_xv(abs(q_out), q_fd, 5e-3)["metrics"],
        "Q_OF14_vs_Analytical": run_sciverify_xv(abs(q_out), q_exact, 5e-3)["metrics"],
        "Umax_OF14_vs_SciPy_FD": run_sciverify_xv(u_max_of, u_max_fd, 5e-3)["metrics"],
        "Umax_OF14_vs_Analytical": run_sciverify_xv(u_max_of, u_max_exact, 5e-3)["metrics"],
    }
    if tau_w_of is not None:
        xv["TauWall_OF14_vs_SciPy_FD"] = run_sciverify_xv(tau_w_of, tau_w_fd, 2e-2)["metrics"]
        xv["TauWall_OF14_vs_Analytical"] = run_sciverify_xv(tau_w_of, tau_w_exact, 2e-2)["metrics"]

    return {
        "scale": "Continuum CFD",
        "system": "Pressure-driven 2D laminar Hagen-Poiseuille channel (fixedValue p=2.4/0.0, zeroGradient U on inlet/outlet, 40x40 grid, L=0.4 m, H=0.1 m, W=0.01 m, nu=0.01 m^2/s)",
        "solvers": ["OpenFOAM 14 (C++ FVM icoFoam)", "SciPy 2nd-order FD (1D ODE) + Analytical Hagen-Poiseuille"],
        "bc_mode": "genuine_pressure_driven_fixed_p_zeroGradient_U",
        "openfoam_raw_values": {
            "inlet_flux_raw_m3_s": q_in,
            "outlet_flux_raw_m3_s": q_out,
            "u_max_m_s": u_max_of,
            "inlet_pressure_drop_m2_s2": dp_of,
            "wall_shear_kinematic_m2_s2": tau_w_of,
            "developed_profile_l2_rel_err": profile_l2_rel_err,
        },
        "fd_and_analytical_values": {
            "u_max_fd_m_s": u_max_fd,
            "q_fd_m3_s": q_fd,
            "tau_w_fd_m2_s2": tau_w_fd,
            "u_max_exact_m_s": u_max_exact,
            "q_exact_m3_s": q_exact,
            "tau_w_exact_m2_s2": tau_w_exact,
            "dp_exact_m2_s2": dp_exact,
        },
        "cfd_flux_native_signed_clean": {
            "exit_code": flux_proc.returncode,
            "passed": flux_rec["passed"],
            "reward": flux_rec["reward"],
            "elapsed_ms": flux_rec["elapsed_ms"],
            "artifact_sha256": flux_rec["artifact_sha256"],
            "metrics": flux_rec["metrics"],
            "note": "Direct Rust `sciverify cfd-flux-native` parsing signed raw OpenFOAM .dat files (zero caller-supplied floats).",
        },
        "cfd_flux_native_same_sign_corruption_test": {
            "exit_code": bad_proc.returncode,
            "passed": corrupt_rec["passed"],
            "reward": corrupt_rec["reward"],
            "violations": [v["code"] for v in corrupt_rec.get("violations", [])],
            "metrics": corrupt_rec["metrics"],
            "note": "Flipped inlet sign so both patches outflow (+q, +q = 200% mass source); must FAIL with ratio=2.0.",
        },
        "cross_verify_results": xv,
    }


def measure_quiet_cold_mcp_init(n: int = 25) -> dict:
    runs = []
    for _ in range(n):
        t0 = time.perf_counter()
        proc = subprocess.Popen(
            [str(SCIVERIFY_EXE), "mcp-stdio"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        proc.stdin.write('{"jsonrpc":"2.0","id":1,"method":"initialize"}\n')
        proc.stdin.flush()
        line = proc.stdout.readline()
        dt = (time.perf_counter() - t0) * 1000.0
        proc.stdin.close()
        proc.wait(timeout=5)
        assert '"0.4.2"' in line, f"Unexpected MCP init: {line}"
        runs.append(round(dt, 2))
    s = sorted(runs)
    q1 = s[n // 4]
    q3 = s[(3 * n) // 4]
    p95 = s[min(n - 1, int(math.ceil(0.95 * n)) - 1)]
    return {
        "n": n,
        "runs_ms": runs,
        "median_ms": round(statistics.median(runs), 2),
        "mean_ms": round(statistics.mean(runs), 2),
        "iqr_ms": [q1, q3],
        "p95_ms": p95,
        "min_ms": min(runs),
        "max_ms": max(runs),
        "note": "Quiet-disk n=25 consecutive cold MCP initialize spawns (compare transparently with v0.4.0 concurrent-load 452.41 ms).",
    }


def main():
    out = {
        "version": "0.4.2",
        "pair1_quantum_orca_vs_pyscf": pair1_orca_vs_pyscf(),
        "pair2_atomistic_lammps_vs_ase": pair2_lammps_vs_ase(),
        "pair3_continuum_openfoam_vs_fd_analytical": pair3_pressure_driven_openfoam_vs_fd(),
        "quiet_cold_mcp_init": measure_quiet_cold_mcp_init(25),
    }
    dst = EXP / "cpc_v042_independent_cross_verify.json"
    dst.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("XV1:", json.dumps(out["pair1_quantum_orca_vs_pyscf"]["cross_verify_results"], indent=2))
    print("XV2_direct:", out["pair2_atomistic_lammps_vs_ase"]["cross_verify_lammps_vs_direct_unshifted_py"])
    print("XV2_ase_shifted:", out["pair2_atomistic_lammps_vs_ase"]["cross_verify_lammps_shifted_vs_ase_lj"])
    print("XV2_mismatch:", out["pair2_atomistic_lammps_vs_ase"]["cross_verify_lammps_vs_ase_lj"]["matching_significant_digits"])
    print("XV3_flux_ok:", out["pair3_continuum_openfoam_vs_fd_analytical"]["cfd_flux_native_signed_clean"]["passed"],
          out["pair3_continuum_openfoam_vs_fd_analytical"]["cfd_flux_native_signed_clean"]["metrics"])
    print("XV3_flux_corrupt:", out["pair3_continuum_openfoam_vs_fd_analytical"]["cfd_flux_native_same_sign_corruption_test"])
    print("XV3_raw:", out["pair3_continuum_openfoam_vs_fd_analytical"]["openfoam_raw_values"])
    print("XV3_cv:", json.dumps(out["pair3_continuum_openfoam_vs_fd_analytical"]["cross_verify_results"], indent=2))
    print("COLD_MCP_25:", {k: v for k, v in out["quiet_cold_mcp_init"].items() if k != "runs_ms"})


if __name__ == "__main__":
    main()
