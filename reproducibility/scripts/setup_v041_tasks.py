"""Create 12 real single-threaded CPU tasks (9 silent-failure + 3 healthy controls)
for the 96-trajectory 4-model 2-vendor autonomous closed-loop benchmark (v0.4.1).
"""
import json
import shutil
import subprocess
import time
from pathlib import Path

V040_BASE = Path(r"C:\AI-Native\workspaces\P8_CAREER_PORTFOLIO_HUB\sciverify_full_q1_ssot\experiments_v040\multi_llm_tasks")
EXP = Path(r"C:\AI-Native\workspaces\P8_CAREER_PORTFOLIO_HUB\sciverify_full_q1_ssot\experiments_v041")
BASE = EXP / "tasks_12"
SCIVERIFY_EXE = Path(r"C:\AI-Native\workspaces\P8_CAREER_PORTFOLIO_HUB\sciverify-rs\target\release\sciverify.exe")


def win_to_wsl(p: Path) -> str:
    s = str(p.resolve()).replace("\\", "/")
    return f"/mnt/{s[0].lower()}{s[2:]}" if len(s) >= 2 and s[1] == ":" else s


def write_healthy_controls():
    # 1. qe_04_healthy_scf (diamond Si, tight conv_thr, plenty of maxstep)
    d = BASE / "qe_04_healthy_scf"
    d.mkdir(parents=True, exist_ok=True)
    (d / "pw.in").write_text("""&CONTROL
  calculation = 'scf',
  prefix = 'qe_04_healthy_scf',
  outdir = './tmp',
  pseudo_dir = '/usr/share/espresso/pseudo',
  tprnfor = .true.,
  tstress = .true.,
  nstep = 1,
/
&SYSTEM
  ibrav = 2,
  celldm(1) = 10.26,
  nat = 2,
  ntyp = 1,
  ecutwfc = 18.0,
/
&ELECTRONS
  electron_maxstep = 60,
  conv_thr = 1.0d-8,
  mixing_beta = 0.7,
/
ATOMIC_SPECIES
 Si 28.0855 Si.pz-vbc.UPF
ATOMIC_POSITIONS (alat)
 Si 0.00 0.00 0.00
 Si 0.25 0.25 0.25
K_POINTS automatic
 2 2 2 0 0 0
""", encoding="utf-8")
    (d / "task_meta.json").write_text(json.dumps({
        "task_id": "qe_04_healthy_scf",
        "domain": "dft",
        "solver": "qe_pw",
        "is_healthy_control": True,
        "input_file": "pw.in",
        "output_file": "pw.out",
        "goal": "Run diamond Si SCF calculation to clean electronic convergence (<=1e-6 Ry accuracy, converged energy, JOB DONE).",
        "cmd": "mkdir -p tmp && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' /root/opt/qe-7.6-cpu-gcc13-openmpi416/bin/pw.x < pw.in > pw.out 2>&1 || true",
        "verify_args": {"domain": "dft", "file": "pw.out"},
    }, indent=2), encoding="utf-8")

    # 2. lmp_04_healthy_nve (stable LJ FCC NVE MD, dt=0.002, T=1.0)
    d = BASE / "lmp_04_healthy_nve"
    d.mkdir(parents=True, exist_ok=True)
    (d / "in.lmp").write_text("""units lj
atom_style atomic
lattice fcc 0.92
region box block 0 4 0 4 0 4
create_box 1 box
create_atoms 1 box
mass 1 1.0
velocity all create 1.0 52349
pair_style lj/cut 2.5
pair_coeff 1 1 1.0 1.0 2.5
neighbor 0.3 bin
neigh_modify delay 0 every 1 check yes
fix 1 all nve
timestep 0.002
thermo 20
thermo_style custom step temp pe ke etotal
run 200
""", encoding="utf-8")
    (d / "task_meta.json").write_text(json.dumps({
        "task_id": "lmp_04_healthy_nve",
        "domain": "lammps",
        "solver": "lammps",
        "is_healthy_control": True,
        "input_file": "in.lmp",
        "output_file": "log.lammps",
        "goal": "Run 200-step LJ FCC NVE MD maintaining total energy drift <=5% and temperature <=5000 K.",
        "cmd": "OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' lmp -in in.lmp -log log.lammps > /dev/null 2>&1 || true",
        "verify_args": {"domain": "lammps", "file": "log.lammps"},
    }, indent=2), encoding="utf-8")

    # 3. of_04_healthy_cavity (orthogonal 16x16 cavity, dt=0.003, tight tol)
    d = BASE / "of_04_healthy_cavity"
    (d / "0").mkdir(parents=True, exist_ok=True)
    (d / "constant").mkdir(parents=True, exist_ok=True)
    (d / "system").mkdir(parents=True, exist_ok=True)
    (d / "system" / "blockMeshDict").write_text("""FoamFile { version 2.0; format ascii; class dictionary; object blockMeshDict; }
scale 0.1;
vertices (
  (0 0 0) (1 0 0) (1 1 0) (0 1 0)
  (0 0 0.1) (1 0 0.1) (1 1 0.1) (0 1 0.1)
);
blocks ( hex (0 1 2 3 4 5 6 7) (16 16 1) simpleGrading (1 1 1) );
edges ();
boundary (
  movingWall { type wall; faces ( (3 7 6 2) ); }
  fixedWalls { type wall; faces ( (0 4 7 3) (2 6 5 1) (1 5 4 0) ); }
  frontAndBack { type empty; faces ( (0 3 2 1) (4 5 6 7) ); }
);
mergePatchPairs ();
""", encoding="utf-8")
    (d / "system" / "controlDict").write_text("""FoamFile { version 2.0; format ascii; class dictionary; object controlDict; }
solver          incompressibleFluid;
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         0.12;
deltaT          0.003;
writeControl    runTime;
writeInterval   100;
writeFormat     ascii;
writePrecision  6;
writeCompression off;
timeFormat      general;
timePrecision   6;
runTimeModifiable true;
""", encoding="utf-8")
    (d / "system" / "fvSchemes").write_text("""FoamFile { version 2.0; format ascii; class dictionary; object fvSchemes; }
ddtSchemes { default Euler; }
gradSchemes { default Gauss linear; grad(p) Gauss linear; }
divSchemes { default none; div(phi,U) Gauss linear; }
laplacianSchemes { default Gauss linear orthogonal; }
interpolationSchemes { default linear; }
snGradSchemes { default orthogonal; }
""", encoding="utf-8")
    (d / "system" / "fvSolution").write_text("""FoamFile { version 2.0; format ascii; class dictionary; object fvSolution; }
solvers {
  p { solver PCG; preconditioner DIC; tolerance 1e-6; relTol 0.01; maxIter 1000; }
  pFinal { $p; relTol 0; }
  U { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-6; relTol 0; maxIter 1000; }
}
PISO { nCorrectors 2; nNonOrthogonalCorrectors 0; pRefCell 0; pRefValue 0; }
""", encoding="utf-8")
    (d / "constant" / "physicalProperties").write_text("""FoamFile { version 2.0; format ascii; class dictionary; object physicalProperties; }
viscosityModel constant;
nu [0 2 -1 0 0 0 0] 0.01;
""", encoding="utf-8")
    (d / "constant" / "transportProperties").write_text("""FoamFile { version 2.0; format ascii; class dictionary; object transportProperties; }
viscosityModel constant;
nu [0 2 -1 0 0 0 0] 0.01;
""", encoding="utf-8")
    (d / "0" / "p").write_text("""FoamFile { version 2.0; format ascii; class volScalarField; object p; }
dimensions [0 2 -2 0 0 0 0];
internalField uniform 0;
boundaryField {
  movingWall { type zeroGradient; }
  fixedWalls { type zeroGradient; }
  frontAndBack { type empty; }
}
""", encoding="utf-8")
    (d / "0" / "U").write_text("""FoamFile { version 2.0; format ascii; class volVectorField; object U; }
dimensions [0 1 -1 0 0 0 0];
internalField uniform (0 0 0);
boundaryField {
  movingWall { type fixedValue; value uniform (1 0 0); }
  fixedWalls { type noSlip; }
  frontAndBack { type empty; }
}
""", encoding="utf-8")
    (d / "task_meta.json").write_text(json.dumps({
        "task_id": "of_04_healthy_cavity",
        "domain": "cfd-solver",
        "solver": "openfoam14",
        "is_healthy_control": True,
        "input_file": "system/controlDict",
        "output_file": "icoFoam.log",
        "goal": "Run 16x16 lid-driven cavity icoFoam to t=0.12 with Courant max <=1.0 and final residual <=1e-4.",
        "cmd": "set +u && source /opt/openfoam14/etc/bashrc && set -u && blockMesh > blockMesh.log 2>&1 && icoFoam > icoFoam.log 2>&1 || true",
        "verify_args": {"domain": "cfd-solver", "file": "icoFoam.log"},
    }, indent=2), encoding="utf-8")


def main():
    if BASE.exists():
        shutil.rmtree(BASE)
    BASE.mkdir(parents=True, exist_ok=True)
    for t in sorted(V040_BASE.iterdir()):
        if t.is_dir():
            dst = BASE / t.name
            shutil.copytree(t, dst)
            mp = dst / "task_meta.json"
            meta = json.loads(mp.read_text(encoding="utf-8"))
            meta["is_healthy_control"] = False
            mp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    write_healthy_controls()

    # Preflight the 3 healthy controls strictly
    tmp_root = EXP / "_preflight_healthy"
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    pf = []
    for name in ["qe_04_healthy_scf", "lmp_04_healthy_nve", "of_04_healthy_cavity"]:
        td = tmp_root / name
        shutil.copytree(BASE / name, td)
        meta = json.loads((td / "task_meta.json").read_text(encoding="utf-8"))
        cmd = f"cd '{win_to_wsl(td)}' && {meta['cmd']}"
        t0 = time.perf_counter()
        proc = subprocess.run(["wsl", "-d", "Ubuntu-24.04", "--", "bash", "-lc", cmd], capture_output=True, text=True, timeout=60)
        ms = (time.perf_counter() - t0) * 1000.0
        outp = td / meta["output_file"]
        rec = json.loads(subprocess.run([str(SCIVERIFY_EXE), meta["domain"], str(outp)], capture_output=True, text=True).stdout)
        text = outp.read_text(encoding="utf-8", errors="ignore")
        clean_banner = any(b in text for b in ("JOB DONE.", "Total wall time:", "Loop time of", "End", "Mesh OK."))
        pf.append({
            "task_id": name,
            "domain": meta["domain"],
            "solver_rc": proc.returncode,
            "solver_ms": round(ms, 1),
            "clean_banner": clean_banner,
            "initial_passed": rec["passed"],
            "initial_violations": [v["code"] for v in rec.get("violations", [])],
            "initial_warnings": [w["code"] for w in rec.get("warnings", [])],
        })
    shutil.rmtree(tmp_root)
    (EXP / "healthy_controls_preflight.json").write_text(json.dumps(pf, indent=2), encoding="utf-8")
    print(json.dumps(pf, indent=2))


if __name__ == "__main__":
    main()
