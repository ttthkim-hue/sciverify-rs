"""Prepare v0.4.2 symmetric 12-task suite (9 silent-failure + 3 healthy controls).

Fixes CRITICAL defect C1: `of_02_residual_unconverged` had `input_file: "system/controlDict"`
even though the injected defect (`tolerance 0.5; maxIter 2;`) sits in `system/fvSolution`.
Also audits ALL 12 tasks to assert that `input_file` exists and actually contains the editable defect/target!
"""
import json
import shutil
from pathlib import Path

ROOT = Path(r"C:\AI-Native\workspaces\P8_CAREER_PORTFOLIO_HUB\sciverify_full_q1_ssot")
SRC = ROOT / "experiments_v041" / "tasks_12"
DST = ROOT / "experiments_v042" / "tasks_12"

DEFECT_TOKEN_ASSERT = {
    "qe_01_scf_maxstep": "electron_maxstep",
    "qe_02_scf_loose_thr": "conv_thr",
    "qe_03_relax_unconv_force": "nstep",
    "qe_04_healthy_scf": "conv_thr",
    "lmp_01_nve_drift": "timestep",
    "lmp_02_nve_temp_blowup": "velocity all create",
    "lmp_03_nve_overlap_drift": "timestep",
    "lmp_04_healthy_nve": "timestep",
    "of_01_cfl_exceeded": "deltaT",
    "of_02_residual_unconverged": "tolerance",
    "of_03_skewed_mesh_nonortho": "vertices",
    "of_04_healthy_cavity": "deltaT",
}


def main():
    if DST.exists():
        shutil.rmtree(DST)
    shutil.copytree(SRC, DST)

    # Fix C1: point of_02_residual_unconverged to system/fvSolution where the defect resides!
    of02_meta = DST / "of_02_residual_unconverged" / "task_meta.json"
    m = json.loads(of02_meta.read_text(encoding="utf-8"))
    old_inp = m["input_file"]
    m["input_file"] = "system/fvSolution"
    of02_meta.write_text(json.dumps(m, indent=2), encoding="utf-8")
    print(f"FIXED C1: of_02_residual_unconverged input_file {old_inp} -> {m['input_file']}")

    # Audit every single task!
    for tdir in sorted(p for p in DST.iterdir() if p.is_dir()):
        meta = json.loads((tdir / "task_meta.json").read_text(encoding="utf-8"))
        ip = tdir / meta["input_file"]
        assert ip.exists(), f"Missing input_file {ip}"
        txt = ip.read_text(encoding="utf-8")
        tok = DEFECT_TOKEN_ASSERT[tdir.name]
        assert tok in txt, f"Token '{tok}' missing from {ip}!"
        print(f"  OK {tdir.name}: input_file={meta['input_file']} contains '{tok}' hc={meta.get('is_healthy_control')}")


if __name__ == "__main__":
    main()
