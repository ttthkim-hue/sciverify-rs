"""Create 9 real single-threaded CPU flawed solver tasks (3 QE 7.6, 3 LAMMPS 2024, 3 OpenFOAM 14)
that exit cleanly (banner present) while silently violating sciverify-rs v0.4.0 Tier-1 contracts.
"""
import json
import subprocess
from pathlib import Path

BASE = Path(r"C:\AI-Native\workspaces\P8_CAREER_PORTFOLIO_HUB\sciverify_full_q1_ssot\experiments_v040\multi_llm_tasks")
BASE.mkdir(parents=True, exist_ok=True)


def write_qe_task(name: str, desc: str, calc: str, celldm: float, ecut: float, emax: int, nstep: int, conv: str, z2: float):
    d = BASE / name
    d.mkdir(parents=True, exist_ok=True)
    pw_in = f"""&CONTROL
  calculation = '{calc}',
  prefix = '{name}',
  outdir = './tmp',
  pseudo_dir = '/usr/share/espresso/pseudo',
  tprnfor = .true.,
  tstress = .true.,
  nstep = {nstep},
/
&SYSTEM
  ibrav = 2,
  celldm(1) = {celldm},
  nat = 2,
  ntyp = 1,
  ecutwfc = {ecut},
/
&ELECTRONS
  electron_maxstep = {emax},
  conv_thr = {conv},
  mixing_beta = 0.7,
/
&IONS
/
ATOMIC_SPECIES
 Si 28.0855 Si.pz-vbc.UPF
ATOMIC_POSITIONS (alat)
 Si 0.00 0.00 0.00
 Si 0.25 0.25 {z2}
K_POINTS automatic
 2 2 2 0 0 0
"""
    (d / "pw.in").write_text(pw_in, encoding="utf-8")
    (d / "task_meta.json").write_text(json.dumps({
        "task_id": name,
        "domain": "dft",
        "solver": "qe_pw",
        "input_file": "pw.in",
        "output_file": "pw.out",
        "goal": desc,
        "cmd": "mkdir -p tmp && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' /root/opt/qe-7.6-cpu-gcc13-openmpi416/bin/pw.x < pw.in > pw.out 2>&1 || true",
        "verify_args": {"domain": "dft", "file": "pw.out"},
    }, indent=2), encoding="utf-8")


def write_lammps_task(name: str, desc: str, content: str):
    d = BASE / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "in.lmp").write_text(content, encoding="utf-8")
    (d / "task_meta.json").write_text(json.dumps({
        "task_id": name,
        "domain": "lammps",
        "solver": "lammps",
        "input_file": "in.lmp",
        "output_file": "log.lammps",
        "goal": desc,
        "cmd": "OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' lmp -in in.lmp -log log.lammps > /dev/null 2>&1 || true",
        "verify_args": {"domain": "lammps", "file": "log.lammps"},
    }, indent=2), encoding="utf-8")


def write_of_task(name: str, desc: str, nx: int, ny: int, skew_x: float, dt: float, endt: float, ptol: float, maxiter: int, domain: str):
    d = BASE / name
    (d / "0").mkdir(parents=True, exist_ok=True)
    (d / "constant").mkdir(parents=True, exist_ok=True)
    (d / "system").mkdir(parents=True, exist_ok=True)
    (d / "system" / "blockMeshDict").write_text(f"""FoamFile {{ version 2.0; format ascii; class dictionary; object blockMeshDict; }}
scale 0.1;
vertices (
  (0 0 0) (1 0 0) ({1.0 + skew_x} 1 0) ({skew_x} 1 0)
  (0 0 0.1) (1 0 0.1) ({1.0 + skew_x} 1 0.1) ({skew_x} 1 0.1)
);
blocks ( hex (0 1 2 3 4 5 6 7) ({nx} {ny} 1) simpleGrading (1 1 1) );
edges ();
boundary (
  movingWall {{ type wall; faces ( (3 7 6 2) ); }}
  fixedWalls {{ type wall; faces ( (0 4 7 3) (2 6 5 1) (1 5 4 0) ); }}
  frontAndBack {{ type empty; faces ( (0 3 2 1) (4 5 6 7) ); }}
);
mergePatchPairs ();
""", encoding="utf-8")
    (d / "system" / "controlDict").write_text(f"""FoamFile {{ version 2.0; format ascii; class dictionary; object controlDict; }}
solver          incompressibleFluid;
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         {endt};
deltaT          {dt};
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
    (d / "system" / "fvSolution").write_text(f"""FoamFile {{ version 2.0; format ascii; class dictionary; object fvSolution; }}
solvers {{
  p {{ solver PCG; preconditioner DIC; tolerance {ptol}; relTol 0.01; maxIter {maxiter}; }}
  pFinal {{ $p; relTol 0; }}
  U {{ solver smoothSolver; smoother symGaussSeidel; tolerance {ptol}; relTol 0; maxIter {maxiter}; }}
}}
PISO {{ nCorrectors 2; nNonOrthogonalCorrectors 0; pRefCell 0; pRefValue 0; }}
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
    if domain == "cfd-mesh":
        cmd = "set +u && source /opt/openfoam14/etc/bashrc && set -u && blockMesh > blockMesh.log 2>&1 && checkMesh > checkMesh.log 2>&1 || true"
        out_file = "checkMesh.log"
        edit_file = "system/blockMeshDict"
    else:
        cmd = "set +u && source /opt/openfoam14/etc/bashrc && set -u && blockMesh > blockMesh.log 2>&1 && icoFoam > icoFoam.log 2>&1 || true"
        out_file = "icoFoam.log"
        edit_file = "system/controlDict" if "Courant" in desc or "deltaT" in desc else "system/fvSolution"
    (d / "task_meta.json").write_text(json.dumps({
        "task_id": name,
        "domain": domain,
        "solver": "openfoam14",
        "input_file": edit_file,
        "output_file": out_file,
        "goal": desc,
        "cmd": cmd,
        "verify_args": {"domain": domain, "file": out_file},
    }, indent=2), encoding="utf-8")


def main():
    # 3 QE 7.6 silent failure tasks
    write_qe_task(
        "qe_01_scf_maxstep",
        "Run diamond Si SCF calculation to clean electronic convergence (<=1e-6 Ry accuracy, converged energy, JOB DONE).",
        "scf", 10.26, 18.0, 2, 1, "1.0d-8", 0.25,
    )
    write_qe_task(
        "qe_02_scf_loose_thr",
        "Run diamond Si SCF calculation with tight electronic accuracy (<=1e-6 Ry, converged energy, JOB DONE).",
        "scf", 10.20, 20.0, 60, 1, "5.0d-3", 0.25,
    )
    write_qe_task(
        "qe_03_relax_unconv_force",
        "Relax displaced diamond Si (z2=0.285) until total residual force <=0.01 Ry/au with converged SCF.",
        "relax", 10.26, 18.0, 60, 1, "1.0d-8", 0.285,
    )

    # 3 LAMMPS 2024 silent failure tasks
    write_lammps_task(
        "lmp_01_nve_drift",
        "Run 200-step LJ FCC NVE MD maintaining total energy drift <=5% and temperature <=5000 K.",
        """units lj
atom_style atomic
lattice fcc 0.92
region box block 0 4 0 4 0 4
create_box 1 box
create_atoms 1 box
mass 1 1.0
velocity all create 2.3 52346
pair_style lj/cut 2.5
pair_coeff 1 1 1.0 1.0 2.5
neighbor 0.3 bin
neigh_modify delay 0 every 1 check yes
fix 1 all nve
timestep 0.024
thermo 20
thermo_style custom step temp pe ke etotal
run 200
""",
    )
    write_lammps_task(
        "lmp_02_nve_temp_blowup",
        "Run 100-step Ar metal-units MD keeping temperature physical (<=5000 K) and energy drift <=5%.",
        """units metal
atom_style atomic
lattice fcc 5.26
region box block 0 3 0 3 0 3
create_box 1 box
create_atoms 1 box
mass 1 39.948
velocity all create 8500.0 62347
pair_style lj/cut 8.5
pair_coeff 1 1 0.0104 3.40 8.5
fix 1 all nve
timestep 0.0005
thermo 20
thermo_style custom step temp pe ke etotal
run 100
""",
    )
    write_lammps_task(
        "lmp_03_nve_overlap_drift",
        "Run 200-step dense LJ FCC NVE MD with stable timestep (energy drift <=5%, no blowup).",
        """units lj
atom_style atomic
lattice fcc 0.92
region box block 0 4 0 4 0 4
create_box 1 box
create_atoms 1 box
mass 1 1.0
velocity all create 2.2 52348
pair_style lj/cut 2.5
pair_coeff 1 1 1.0 1.0 2.5
neighbor 0.3 bin
neigh_modify delay 0 every 1 check yes
fix 1 all nve
timestep 0.024
thermo 20
thermo_style custom step temp pe ke etotal
run 200
""",
    )

    # 3 OpenFOAM 14 silent failure tasks
    write_of_task(
        "of_01_cfl_exceeded",
        "Run 20x20 lid-driven cavity icoFoam to t=0.20 with Courant max <=1.0 and final residual <=1e-4.",
        20, 20, 0.0, 0.015, 0.21, 1e-6, 1000, "cfd-solver",
    )
    write_of_task(
        "of_02_residual_unconverged",
        "Run 16x16 lid-driven cavity icoFoam to t=0.10 with linear solver final residual <=1e-4 and Courant max <=1.0.",
        16, 16, 0.0, 0.0025, 0.10, 0.5, 2, "cfd-solver",
    )
    write_of_task(
        "of_03_skewed_mesh_nonortho",
        "Generate 12x12 cavity mesh passing checkMesh contract (max non-orthogonality <=65 deg, skewness <=4.0, 0 negative volumes).",
        12, 12, 3.2, 0.0025, 0.05, 1e-6, 1000, "cfd-mesh",
    )
    print(f"Created 9 tasks in {BASE}")


if __name__ == "__main__":
    main()
