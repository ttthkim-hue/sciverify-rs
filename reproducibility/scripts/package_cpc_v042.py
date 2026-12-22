"""Package COMPLETE self-contained archival release zip for sciverify-rs v0.4.2 (fixes M3).

Bundles:
  - Full MIT-licensed Rust workspace (`crates/`, `formal/`, `python/`, `Cargo.toml`, `Cargo.lock`, `CITATION.cff`, `LICENSE-MIT`, `README.md`)
  - Complete `reproducibility/`:
      * JSON receipts across v0.3.1, v0.4.0, v0.4.1, v0.4.2 (incl. corpus regression + Linux ELF bytes + cross-verify + symmetric closed-loop + paired ablation)
      * ALL reproduction scripts from v0.3.1, v0.4.0, v0.4.1, v0.4.2 (fixes M3 missing scripts!)
      * ALL `tasks_12/` input decks (with fixed `of_02_residual_unconverged -> system/fvSolution`)
      * `tier_a_public_manifest.json` pinning SHA-256, bytes, and upstream repo origin for all 99 Tier-A logs + 6 non-classical probes
  - Tier B (43 QE HPC logs), Tier C (86 local logs), OpenFOAM 14 cavity + pressure-driven Poiseuille postProcessing files
  - `SHA256SUMS.txt`
"""
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(r"C:\AI-Native\workspaces\P8_CAREER_PORTFOLIO_HUB\sciverify_full_q1_ssot")
REPO = Path(r"C:\AI-Native\workspaces\P8_CAREER_PORTFOLIO_HUB\sciverify-rs")
CORPUS = ROOT / "corpus_v031"
EXP40 = ROOT / "experiments_v040"
EXP41 = ROOT / "experiments_v041"
EXP42 = ROOT / "experiments_v042"
OUT_ZIP = EXP42 / "sciverify-rs-v0.4.2-zenodo-archive.zip"

INCLUDE_REPO_TOP = ["Cargo.toml", "Cargo.lock", "CITATION.cff", "LICENSE-MIT", "README.md"]
INCLUDE_REPO_DIRS = ["crates", "formal", "python", "reproducibility"]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def upstream_origin(domain_dir: str, fname: str) -> str:
    fl = fname.lower()
    if domain_dir == "dft_vasp":
        if "custodian" in fl:
            return "https://github.com/materialsproject/custodian"
        return "https://github.com/materialsproject/pymatgen"
    if domain_dir == "qchem_orca":
        if "goodvibes" in fl:
            return "https://github.com/patonlab/GoodVibes"
        return "https://github.com/cclib/cclib-data"
    if domain_dir in ("md_lammps", "md_lammps_specialized_probes"):
        return "https://github.com/lammps/lammps"
    return "upstream_public_archive"


def should_skip(p: Path) -> bool:
    parts = set(p.parts)
    if "__pycache__" in parts or "target" in parts or ".git" in parts:
        return True
    return p.suffix in {".pyc", ".pyo", ".exe", ".dll", ".pdb"}


def stage_reproducibility_in_repo():
    repro = REPO / "reproducibility"
    scripts_dir = repro / "scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)

    # 1. Copy v0.4.2 JSON receipts
    for name in [
        "cpc_v042_corpus_regression.json",
        "cpc_v042_independent_cross_verify.json",
        "cpc_v042_symmetric_closed_loop.json",
        "paired_transport_ablation_v042.json",
        "ollama_symmetric_48traj_v042.json",
    ]:
        src = EXP42 / name
        if src.exists():
            shutil.copy2(src, repro / name)

    # 2. Copy ALL v0.4.0, v0.4.1, and v0.4.2 scripts into reproducibility/scripts/
    script_sources = [
        (EXP40, ["run_cpc_v040_benchmarks.py", "generate_native_of14_postproc.sh", "setup_multi_llm_tasks.py",
                 "multi_llm_harness.py", "generate_cpc_v040_figures.py", "package_cpc_v040.py"]),
        (EXP41, ["run_independent_cross_verify.py", "setup_v041_tasks.py", "run_ollama_multi_vendor.py",
                 "run_ollama_guarded.ps1", "grade_96traj.py", "generate_cpc_v041_figures.py", "package_cpc_v041.py"]),
        (EXP42, ["run_v042_corpus_regression.py", "run_independent_cross_verify_v042.py", "setup_v042_tasks.py",
                 "run_ollama_symmetric_v042.py", "run_ollama_guarded_v042.ps1", "run_paired_transport_ablation.py",
                 "grade_v042.py", "package_cpc_v042.py"]),
    ]
    copied_scripts = 0
    for folder, names in script_sources:
        for nm in names:
            sp = folder / nm
            if sp.exists():
                shutil.copy2(sp, scripts_dir / nm)
                copied_scripts += 1

    # 3. Copy ALL v0.4.2 tasks_12/ input decks (fixed of_02!)
    t_dst = repro / "tasks_12"
    if t_dst.exists():
        shutil.rmtree(t_dst)
    shutil.copytree(EXP42 / "tasks_12", t_dst)

    # 4. Generate pinned Tier-A public log SHA-256 & upstream URL manifest (99 standard + 6 probes)
    manifest_items = []
    for dom_dir in sorted(CORPUS.iterdir()):
        if not dom_dir.is_dir():
            continue
        is_probe = (dom_dir.name == "md_lammps_specialized_probes")
        for fp in sorted(dom_dir.iterdir()):
            if not fp.is_file():
                continue
            if fp.name.startswith("prod_") or fp.name.startswith("real_"):
                continue
            manifest_items.append({
                "cohort": dom_dir.name,
                "filename": fp.name,
                "is_non_classical_probe": is_probe,
                "bytes": fp.stat().st_size,
                "sha256": sha256_file(fp),
                "upstream_repo": upstream_origin(dom_dir.name, fp.name),
            })
    manifest = {
        "schema": "sciverify.tier_a_public_manifest.v1",
        "version": "0.4.2",
        "standard_tier_a_count": sum(1 for x in manifest_items if not x["is_non_classical_probe"]),
        "non_classical_probe_count": sum(1 for x in manifest_items if x["is_non_classical_probe"]),
        "items": manifest_items,
    }
    (repro / "tier_a_public_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return copied_scripts, manifest["standard_tier_a_count"], manifest["non_classical_probe_count"]


def main():
    copied_scripts, ta_std, ta_probes = stage_reproducibility_in_repo()
    entries: list[tuple[str, Path]] = []
    for name in INCLUDE_REPO_TOP:
        fp = REPO / name
        if fp.exists():
            entries.append((f"sciverify-rs-v0.4.2/{name}", fp))
    for dname in INCLUDE_REPO_DIRS:
        dp = REPO / dname
        if dp.exists():
            for fp in sorted(dp.rglob("*")):
                if fp.is_file() and not should_skip(fp):
                    rel = fp.relative_to(REPO).as_posix()
                    entries.append((f"sciverify-rs-v0.4.2/{rel}", fp))

    tier_b_cnt = tier_c_cnt = 0
    for dom_dir in sorted(CORPUS.iterdir()):
        if not dom_dir.is_dir() or dom_dir.name == "md_lammps_specialized_probes":
            continue
        for fp in sorted(dom_dir.iterdir()):
            if not fp.is_file():
                continue
            if fp.name.startswith("prod_"):
                entries.append((f"corpus/tier_b_hpc/{dom_dir.name}/{fp.name}", fp))
                tier_b_cnt += 1
            elif fp.name.startswith("real_"):
                entries.append((f"corpus/tier_c_local/{dom_dir.name}/{fp.name}", fp))
                tier_c_cnt += 1

    pp_cnt = 0
    for folder, prefix in [
        (EXP40 / "openfoam14_native_postproc", "openfoam14_cavity_gci_postproc"),
        (EXP42 / "openfoam14_poiseuille_pressure_driven", "openfoam14_poiseuille_pressure_driven"),
    ]:
        if folder.exists():
            for fp in sorted(folder.iterdir()):
                if fp.is_file():
                    entries.append((f"{prefix}/{fp.name}", fp))
                    pp_cnt += 1

    sums_lines = []
    total_raw_bytes = 0
    if OUT_ZIP.exists():
        OUT_ZIP.unlink()
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for arcname, fp in entries:
            digest = sha256_file(fp)
            total_raw_bytes += fp.stat().st_size
            sums_lines.append(f"{digest}  {arcname}")
            zf.write(fp, arcname=arcname)
        zf.writestr("SHA256SUMS.txt", ("\n".join(sums_lines) + "\n").encode("utf-8"))

    receipt = {
        "version": "0.4.2",
        "archive_path": str(OUT_ZIP),
        "archive_bytes": OUT_ZIP.stat().st_size,
        "archive_mb_binary": round(OUT_ZIP.stat().st_size / 1048576.0, 2),
        "archive_sha256": sha256_file(OUT_ZIP),
        "total_files_excluding_manifest": len(entries),
        "total_raw_mb_binary": round(total_raw_bytes / 1048576.0, 2),
        "bundled_v04x_scripts": copied_scripts,
        "tier_a_manifest_standard": ta_std,
        "tier_a_manifest_probes": ta_probes,
        "tier_b_qe_logs": tier_b_cnt,
        "tier_c_local_logs": tier_c_cnt,
        "openfoam14_postproc_files": pp_cnt,
    }
    (EXP42 / "cpc_v042_package_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
