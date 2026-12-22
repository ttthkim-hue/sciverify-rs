"""Package self-contained archival release zip for sciverify-rs v0.4.0 (Zenodo/CPC Library ready).
Includes:
- Clean sciverify-rs source (crates/, formal/, python/, reproducibility/, Cargo.*, CITATION.cff, LICENSE-MIT, README.md)
- Tier B 43 QE HPC logs (prod_*.out)
- Tier C 86 local reproducible solver logs (real_*)
- Native OpenFOAM 14 postProcessing/ files
- SHA256SUMS.txt manifest over every archived file
"""
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(r"C:\AI-Native\workspaces\P8_CAREER_PORTFOLIO_HUB\sciverify_full_q1_ssot")
REPO = Path(r"C:\AI-Native\workspaces\P8_CAREER_PORTFOLIO_HUB\sciverify-rs")
CORPUS = ROOT / "corpus_v031"
EXP = ROOT / "experiments_v040"
OUT_ZIP = EXP / "sciverify-rs-v0.4.0-zenodo-archive.zip"

INCLUDE_REPO_TOP = ["Cargo.toml", "Cargo.lock", "CITATION.cff", "LICENSE-MIT", "README.md"]
INCLUDE_REPO_DIRS = ["crates", "formal", "python", "reproducibility"]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def should_skip(p: Path) -> bool:
    parts = set(p.parts)
    if "__pycache__" in parts or "target" in parts or ".git" in parts:
        return True
    if p.suffix in {".pyc", ".pyo", ".exe", ".dll", ".pdb"}:
        return True
    return False


def main():
    entries: list[tuple[str, Path]] = []
    # 1. Clean repo source
    for name in INCLUDE_REPO_TOP:
        fp = REPO / name
        if fp.exists():
            entries.append((f"sciverify-rs-v0.4.0/{name}", fp))
    for dname in INCLUDE_REPO_DIRS:
        dp = REPO / dname
        if dp.exists():
            for fp in sorted(dp.rglob("*")):
                if fp.is_file() and not should_skip(fp):
                    rel = fp.relative_to(REPO).as_posix()
                    entries.append((f"sciverify-rs-v0.4.0/{rel}", fp))

    # 2. Tier B (43 QE prod_*) + Tier C (86 real_*)
    tier_b_cnt = 0
    tier_c_cnt = 0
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

    # 3. Native OpenFOAM 14 postProcessing/ & logs
    of_pp = EXP / "openfoam14_native_postproc"
    pp_cnt = 0
    if of_pp.exists():
        for fp in sorted(of_pp.iterdir()):
            if fp.is_file():
                entries.append((f"openfoam14_native_postproc/{fp.name}", fp))
                pp_cnt += 1

    # Compute SHA256SUMS.txt
    sums_lines = []
    total_raw_bytes = 0
    if OUT_ZIP.exists():
        OUT_ZIP.unlink()
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for arcname, fp in entries:
            digest = sha256_file(fp)
            sz = fp.stat().st_size
            total_raw_bytes += sz
            sums_lines.append(f"{digest}  {arcname}")
            zf.write(fp, arcname=arcname)
        manifest_bytes = ("\n".join(sums_lines) + "\n").encode("utf-8")
        zf.writestr("SHA256SUMS.txt", manifest_bytes)

    receipt = {
        "archive_path": str(OUT_ZIP),
        "archive_bytes": OUT_ZIP.stat().st_size,
        "archive_mb": round(OUT_ZIP.stat().st_size / 1048576.0, 3),
        "archive_sha256": sha256_file(OUT_ZIP),
        "total_files_excluding_manifest": len(entries),
        "total_raw_mb": round(total_raw_bytes / 1048576.0, 3),
        "tier_b_qe_logs": tier_b_cnt,
        "tier_c_local_logs": tier_c_cnt,
        "openfoam14_postproc_files": pp_cnt,
    }
    (EXP / "cpc_v040_package_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
