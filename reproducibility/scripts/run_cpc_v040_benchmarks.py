"""Comprehensive v0.4.0 benchmarks for Computer Physics Communications (CPiP):
- Hardware SHA-NI (x86_64-sha-ni) zero-dep FIPS 180-4 SHA-256 verification
- 228 standard real logs (111.60 MB) + 6 non-classical LAMMPS probes (both default + named regimes!)
- 1, 2, 4, 8 thread zero-dep batch scaling (median of 3 runs)
- Head-to-head steady-state parsers vs py_stream_verify / py_regex / ASE / Custodian / pymatgen / cclib
- 1 MB malformed-line linear safety check
- bench-300 (30,000 checks)
- Native disk-parsed OpenFOAM 14 postProcessing/ 3-grid Roache GCI & patch-flux conservation
- Cross-verification matching significant digits (inspired by dda-bench, CPC 2026)
- 2nd-platform WSL2 Linux x86_64 release benchmark (with /usr/bin/time RSS + wall time)
"""
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(r"C:\AI-Native\workspaces\P8_CAREER_PORTFOLIO_HUB\sciverify_full_q1_ssot")
CORPUS = ROOT / "corpus_v031"
OUT = ROOT / "experiments_v040"
OUT.mkdir(parents=True, exist_ok=True)
SCIVERIFY_EXE = Path(r"C:\AI-Native\workspaces\P8_CAREER_PORTFOLIO_HUB\sciverify-rs\target\release\sciverify.exe")
sys.path.insert(0, r"C:\AI-Native\workspaces\P8_CAREER_PORTFOLIO_HUB\sciverify-rs\python")
sys.path.insert(0, str(ROOT / "experiments_v031"))

from sciverify import McpClient  # noqa: E402
from run_cpc_v031_benchmarks import (  # noqa: E402
    classify_provenance,
    py_regex_verify,
    py_stream_verify,
)


def measure_import_footprint():
    results = {}
    for label, code in [
        ("python_stdlib_re_sha256", "import time; t0=time.perf_counter(); import re, hashlib; print((time.perf_counter()-t0)*1000)"),
        ("ase_io", "import time; t0=time.perf_counter(); import ase.io; print((time.perf_counter()-t0)*1000)"),
        ("cclib", "import time; t0=time.perf_counter(); import cclib; print((time.perf_counter()-t0)*1000)"),
        ("pymatgen_outcar", "import time; t0=time.perf_counter(); from pymatgen.io.vasp.outputs import Outcar; print((time.perf_counter()-t0)*1000)"),
        ("custodian_vasp", "import time; t0=time.perf_counter(); from custodian.vasp.handlers import VaspErrorHandler; print((time.perf_counter()-t0)*1000)"),
    ]:
        times = []
        for _ in range(3):
            p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
            if p.returncode == 0 and p.stdout.strip():
                times.append(float(p.stdout.strip().splitlines()[-1]))
        results[label] = {"mean_import_ms": round(statistics.mean(times), 2) if times else None}

    t_init = []
    for _ in range(5):
        t0 = time.perf_counter()
        with McpClient(binary=SCIVERIFY_EXE):
            t_init.append((time.perf_counter() - t0) * 1000.0)
    sb = json.loads(subprocess.check_output([str(SCIVERIFY_EXE), "self-bench"], text=True))
    results["sciverify_rs"] = {
        "binary_bytes": SCIVERIFY_EXE.stat().st_size,
        "external_crate_deps": 0,
        "sha256_backend": sb["sha256_backend"],
        "cold_mcp_init_ms": round(statistics.mean(t_init), 2),
    }
    return results


def run_corpus_audit_and_scaling():
    domains = [
        ("dft", "dft_pwscf"),
        ("vasp", "dft_vasp"),
        ("orca", "qchem_orca"),
        ("lammps", "md_lammps"),
        ("cfd-mesh", "cfd_openfoam_mesh"),
        ("cfd-solver", "cfd_openfoam_solver"),
    ]
    audit = {"by_domain": {}, "totals": {}, "by_provenance": {}}
    prov_acc = {}
    tot_n = tot_bytes = tot_pass = tot_fail = tot_silent = 0
    all_sizes, all_us = [], []

    for cli_dom, folder in domains:
        dpath = CORPUS / folder
        proc = subprocess.run(
            [str(SCIVERIFY_EXE), "audit-dir", cli_dom, str(dpath), "--threads", "1"],
            capture_output=True, text=True, check=True,
        )
        data = json.loads(proc.stdout)
        vcounts, prov_counts = {}, {}
        for it in data["items"]:
            all_sizes.append(it["bytes"])
            all_us.append(it["us"])
            prov = classify_provenance(folder, it["file"])
            it["provenance"] = prov
            prov_counts[prov] = prov_counts.get(prov, 0) + 1
            pa = prov_acc.setdefault(prov, {"logs": 0, "bytes": 0, "passed": 0, "failed": 0, "silent": 0})
            pa["logs"] += 1
            pa["bytes"] += it["bytes"]
            if it["passed"]:
                pa["passed"] += 1
            else:
                pa["failed"] += 1
                if it["clean_banner"]:
                    pa["silent"] += 1
            for vc in it["violations"]:
                vcounts[vc] = vcounts.get(vc, 0) + 1

        audit["by_domain"][folder] = {
            "count": data["count"],
            "total_bytes": data["total_bytes"],
            "total_mb": round(data["total_bytes"] / 1048576.0, 3),
            "passed": data["passed"],
            "failed": data["failed"],
            "silent_clean_banner_fails": data["silent_clean_banner_fails"],
            "mean_us": data["mean_us"],
            "p95_us": data["p95_us"],
            "max_us": data["max_us"],
            "verify_wall_ms_1t": data["verify_wall_ms"],
            "verify_throughput_mb_s_1t": data["verify_throughput_mb_s"],
            "provenance_counts": prov_counts,
            "violation_counts": vcounts,
            "items": data["items"],
        }
        tot_n += data["count"]
        tot_bytes += data["total_bytes"]
        tot_pass += data["passed"]
        tot_fail += data["failed"]
        tot_silent += data["silent_clean_banner_fails"]

    from scipy.stats import spearmanr
    rho, pval = spearmanr(all_sizes, all_us)
    audit["totals"] = {
        "total_logs": tot_n,
        "total_bytes": tot_bytes,
        "total_mb": round(tot_bytes / 1048576.0, 3),
        "passed": tot_pass,
        "failed": tot_fail,
        "silent_clean_banner_fails": tot_silent,
        "silent_clean_banner_pct": round(100.0 * tot_silent / max(tot_n, 1), 2),
        "overall_mean_ms": round(statistics.mean(all_us) / 1000.0, 4),
        "overall_median_ms": round(statistics.median(all_us) / 1000.0, 4),
        "overall_p95_ms": round(sorted(all_us)[int(0.95 * len(all_us))] / 1000.0, 4),
        "spearman_rho_bytes_vs_latency": round(float(rho), 4),
        "spearman_p": float(pval),
    }
    for k, v in prov_acc.items():
        v["mb"] = round(v["bytes"] / 1048576.0, 3)
        v["silent_pct"] = round(100.0 * v["silent"] / max(v["logs"], 1), 2)
    audit["by_provenance"] = prov_acc

    # Multi-thread scaling (1, 2, 4, 8 threads) median of 3 reps
    for cli_dom, folder in domains:
        subprocess.run([str(SCIVERIFY_EXE), "audit-dir", cli_dom, str(CORPUS / folder), "--threads", "4"], capture_output=True, check=True)
    mt_scaling, base_verify_ms = [], None
    for t in [1, 2, 4, 8]:
        rep_v, rep_e = [], []
        for _ in range(3):
            v_sum = e_sum = 0.0
            for cli_dom, folder in domains:
                p = subprocess.run([str(SCIVERIFY_EXE), "audit-dir", cli_dom, str(CORPUS / folder), "--threads", str(t)], capture_output=True, text=True, check=True)
                d = json.loads(p.stdout)
                v_sum += float(d["verify_wall_ms"])
                e_sum += float(d["total_wall_ms"])
            rep_v.append(v_sum)
            rep_e.append(e_sum)
        med_v, med_e = statistics.median(rep_v), statistics.median(rep_e)
        if base_verify_ms is None:
            base_verify_ms = med_v
        tot_mb = tot_bytes / 1048576.0
        mt_scaling.append({
            "threads": t,
            "verify_wall_ms": round(med_v, 3),
            "end_to_end_wall_ms": round(med_e, 3),
            "verify_throughput_mb_s": round(tot_mb / (med_v / 1000.0), 2),
            "end_to_end_throughput_mb_s": round(tot_mb / (med_e / 1000.0), 2),
            "verify_speedup_vs_1t": round(base_verify_ms / med_v, 2),
        })
    return audit, mt_scaling


def run_head_to_head(audit):
    import ase.io
    import cclib
    from custodian.vasp.handlers import PositiveEnergyErrorHandler, VaspErrorHandler
    from pymatgen.io.vasp.outputs import Outcar

    h2h = {}

    def bench_core(cli_dom: str, mcp_tool: str, folder: str):
        files = sorted([p for p in (CORPUS / folder).iterdir() if p.is_file()])
        mcp_ms, py_stream_ms, py_re_ms = [], [], []
        with McpClient(binary=SCIVERIFY_EXE) as client:
            for fp in files:
                t0 = time.perf_counter()
                if mcp_tool == "verify_cfd" and cli_dom == "cfd-solver":
                    client.call_tool(mcp_tool, {"solver_path": str(fp)})
                else:
                    client.call_tool(mcp_tool, {"path": str(fp)})
                mcp_ms.append((time.perf_counter() - t0) * 1000.0)

        for fp in files:
            txt = fp.read_text(encoding="utf-8", errors="ignore")
            t0 = time.perf_counter()
            py_stream_verify(cli_dom, txt)
            py_stream_ms.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            py_regex_verify(cli_dom, txt)
            py_re_ms.append((time.perf_counter() - t0) * 1000.0)

        inproc_mean_ms = audit["by_domain"][folder]["mean_us"] / 1000.0
        mb = audit["by_domain"][folder]["total_mb"]
        inproc_mb_s = round(mb / ((inproc_mean_ms * len(files)) / 1000.0), 2) if files else 0.0
        pystream_mb_s = round(mb / (sum(py_stream_ms) / 1000.0), 2) if sum(py_stream_ms) > 0 else 0.0
        return {
            "n_files": len(files),
            "total_mb": mb,
            "sciverify_inproc_mean_ms": round(inproc_mean_ms, 4),
            "sciverify_mcp_mean_ms": round(statistics.mean(mcp_ms), 4),
            "python_linear_stream_mean_ms": round(statistics.mean(py_stream_ms), 4),
            "python_compiled_re_mean_ms": round(statistics.mean(py_re_ms), 4),
            "sciverify_inproc_mb_s": inproc_mb_s,
            "python_linear_stream_mb_s": pystream_mb_s,
            "speedup_vs_py_stream": round(statistics.mean(py_stream_ms) / max(inproc_mean_ms, 1e-6), 2),
            "speedup_vs_py_re": round(statistics.mean(py_re_ms) / max(inproc_mean_ms, 1e-6), 2),
        }

    # VASP
    vasp_files = sorted([p for p in (CORPUS / "dft_vasp").iterdir() if p.is_file()])
    h2h["dft_vasp"] = bench_core("vasp", "verify_vasp", "dft_vasp")
    pmg_ms, pmg_ok, pmg_err = [], 0, 0
    for fp in vasp_files:
        t0 = time.perf_counter()
        try:
            _ = Outcar(str(fp)).final_energy
            pmg_ok += 1
        except Exception:
            pmg_err += 1
        pmg_ms.append((time.perf_counter() - t0) * 1000.0)
    cust_ms, cust_flagged, cust_err = [], 0, 0
    old_cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        (tdp / "INCAR").write_text("ENCUT = 520\nISMEAR = 0\nNELM = 60\n", encoding="utf-8")
        try:
            os.chdir(td)
            for fp in vasp_files:
                raw = fp.read_bytes()
                (tdp / "OUTCAR").write_bytes(raw)
                (tdp / "vasp.out").write_bytes(raw)
                t0 = time.perf_counter()
                try:
                    if bool(VaspErrorHandler(output_filename="vasp.out").check()) or bool(PositiveEnergyErrorHandler(output_filename="OUTCAR").check()):
                        cust_flagged += 1
                except Exception:
                    cust_err += 1
                finally:
                    cust_ms.append((time.perf_counter() - t0) * 1000.0)
        finally:
            os.chdir(old_cwd)
    ase_vasp_ms, ase_vasp_ok, ase_vasp_err = [], 0, 0
    for fp in vasp_files:
        t0 = time.perf_counter()
        try:
            _ = ase.io.read(str(fp), format="vasp-out")
            ase_vasp_ok += 1
        except Exception:
            ase_vasp_err += 1
        ase_vasp_ms.append((time.perf_counter() - t0) * 1000.0)
    h2h["dft_vasp"].update({
        "pymatgen_outcar_mean_ms": round(statistics.mean(pmg_ms), 3),
        "pymatgen_parsed": pmg_ok,
        "pymatgen_exceptions": pmg_err,
        "custodian_handlers_mean_ms": round(statistics.mean(cust_ms), 3),
        "custodian_flagged_errors": cust_flagged,
        "custodian_exceptions": cust_err,
        "ase_vasp_mean_ms": round(statistics.mean(ase_vasp_ms), 3),
        "ase_parsed": ase_vasp_ok,
        "ase_exceptions": ase_vasp_err,
    })

    # ORCA
    orca_files = sorted([p for p in (CORPUS / "qchem_orca").iterdir() if p.is_file()])
    h2h["qchem_orca"] = bench_core("orca", "verify_orca", "qchem_orca")
    cclib_ms, cclib_ok, cclib_err = [], 0, 0
    for fp in orca_files:
        t0 = time.perf_counter()
        try:
            if cclib.io.ccread(str(fp)) is not None:
                cclib_ok += 1
            else:
                cclib_err += 1
        except Exception:
            cclib_err += 1
        cclib_ms.append((time.perf_counter() - t0) * 1000.0)
    h2h["qchem_orca"].update({
        "cclib_mean_ms": round(statistics.mean(cclib_ms), 3),
        "cclib_parsed": cclib_ok,
        "cclib_exceptions_or_none": cclib_err,
    })

    # QE pw.x
    qe_files = sorted([p for p in (CORPUS / "dft_pwscf").iterdir() if p.is_file()])
    h2h["dft_pwscf"] = bench_core("dft", "verify_dft", "dft_pwscf")
    ase_qe_ms, ase_qe_ok, ase_qe_err = [], 0, 0
    for fp in qe_files:
        t0 = time.perf_counter()
        try:
            _ = ase.io.read(str(fp), format="espresso-out")
            ase_qe_ok += 1
        except Exception:
            ase_qe_err += 1
        ase_qe_ms.append((time.perf_counter() - t0) * 1000.0)
    h2h["dft_pwscf"].update({
        "ase_espresso_mean_ms": round(statistics.mean(ase_qe_ms), 3),
        "ase_parsed": ase_qe_ok,
        "ase_exceptions": ase_qe_err,
    })

    h2h["md_lammps"] = bench_core("lammps", "verify_lammps", "md_lammps")
    h2h["cfd_openfoam_mesh"] = bench_core("cfd-mesh", "verify_cfd", "cfd_openfoam_mesh")
    h2h["cfd_openfoam_solver"] = bench_core("cfd-solver", "verify_cfd", "cfd_openfoam_solver")
    return h2h


def run_non_classical_probes():
    spec_dir = CORPUS / "md_lammps_specialized_probes"
    default_audit = json.loads(subprocess.check_output([str(SCIVERIFY_EXE), "audit-dir", "lammps", str(spec_dir), "--threads", "1"], text=True))
    regime_results = []
    for fp in sorted(spec_dir.iterdir()):
        if not fp.is_file():
            continue
        name = fp.name
        reg = "plasma-eff" if "eff" in name else ("alchemical-fep" if "fep" in name else "coarse-relax")
        r_cls = json.loads(subprocess.run([str(SCIVERIFY_EXE), "lammps", str(fp)], capture_output=True, text=True).stdout)
        r_reg = json.loads(subprocess.run([str(SCIVERIFY_EXE), "lammps", str(fp), "--regime", reg], capture_output=True, text=True).stdout)
        regime_results.append({
            "file": name,
            "bytes": fp.stat().st_size,
            "assigned_regime": reg,
            "default_passed": r_cls["passed"],
            "default_warnings": [w["code"] for w in r_cls["warnings"]],
            "default_violations": [v["code"] for v in r_cls["violations"]],
            "regime_passed": r_reg["passed"],
            "regime_elapsed_ms": r_reg["elapsed_ms"],
            "regime_sha256": r_reg["artifact_sha256"],
            "regime_metrics": r_reg["metrics"],
        })
    return {"default_classical_audit": default_audit, "regime_profile_results": regime_results}


def run_native_openfoam_gci_and_cross_verify():
    pp = OUT / "openfoam14_native_postproc"
    if not (pp / "cavity_10_volMeanU.dat").exists():
        return {"error": "postProcessing files missing"}
    with McpClient(binary=SCIVERIFY_EXE) as client:
        gci_rec = client.call_tool("verify_cfd_gci_native", {
            "coarse_path": str(pp / "cavity_10_volMeanU.dat"),
            "medium_path": str(pp / "cavity_20_volMeanU.dat"),
            "fine_path": str(pp / "cavity_40_volMeanU.dat"),
            "r": 2.0,
            "col": 1,
            "solver_path": str(pp / "cavity_40_icoFoam.log"),
        })
        flux_rec = client.call_tool("verify_cfd_gci_native", {
            "coarse_path": str(pp / "cavity_10_volMeanU.dat"),
            "medium_path": str(pp / "cavity_20_volMeanU.dat"),
            "fine_path": str(pp / "cavity_40_volMeanU.dat"),
            "r": 2.0,
            "col": 1,
            "solver_path": str(pp / "channel_icoFoam.log"),
            "inlet_path": str(pp / "channel_inletFlux.dat"),
            "outlet_path": str(pp / "channel_outletFlux.dat"),
        })
        xv_rec = client.call_tool("cross_verify_codes", {
            "path_a": str(pp / "cavity_20_volMeanU.dat"),
            "path_b": str(pp / "cavity_40_volMeanU.dat"),
            "col": 1,
            "max_rel_err": 0.02,
            "label_a": "OpenFOAM14_20x20",
            "label_b": "OpenFOAM14_40x40",
        })
    return {
        "cavity_3grid_native_gci": gci_rec,
        "channel_flux_conservation_native": flux_rec,
        "cross_verify_20_vs_40": xv_rec,
    }


def run_malformed_linear_check():
    payload = (
        "Program PWSCF v.7.6\n"
        + f"estimated scf accuracy {'a' * (1024 * 1024)} !\n"
        + "convergence has been achieved in 10 iterations\n"
        + "! total energy = -100.0 Ry\n"
        + "Total force = 0.0001 Ry/au\nJOB DONE.\n"
    )
    with McpClient(binary=SCIVERIFY_EXE) as client:
        t0 = time.perf_counter()
        rec = client.call_tool("verify_dft", {"text": payload})
        mcp_ms = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    py_stream_verify("dft", payload)
    py_stream_ms = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    py_regex_verify("dft", payload)
    py_re_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "payload_mb": 1.0,
        "sciverify_inproc_ms": round(rec["elapsed_ms"], 3),
        "sciverify_mcp_roundtrip_ms": round(mcp_ms, 3),
        "python_linear_stream_ms": round(py_stream_ms, 3),
        "python_linear_re_ms": round(py_re_ms, 3),
    }


def run_wsl2_linux_bench():
    cmd = [
        "wsl", "-d", "Ubuntu-24.04", "--", "bash", "-lc",
        "/tmp/sciverify_linux_target/release/sciverify bench-300"
    ]
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True, check=True)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    data = json.loads(p.stdout.strip())
    data["wsl2_platform"] = "Ubuntu-24.04 x86_64 Linux (native ELF)"
    data["subprocess_wall_ms"] = round(wall_ms, 2)
    return data


def main():
    print("1/6 Import footprint & SHA-NI backend...")
    imp = measure_import_footprint()
    print("2/6 Real 228-log corpus audit + 1..8T scaling...")
    audit, mt_scaling = run_corpus_audit_and_scaling()
    print("3/6 Head-to-head parser benchmarks (Rust SHA-NI vs Python/ASE/Custodian/pymatgen/cclib)...")
    h2h = run_head_to_head(audit)
    print("4/6 Malformed 1 MB linear guard + bench-300...")
    malformed = run_malformed_linear_check()
    b300 = json.loads(subprocess.check_output([str(SCIVERIFY_EXE), "bench-300"], text=True))
    print("5/6 Non-classical LAMMPS regime probes + native OpenFOAM 14 postProcessing GCI/flux/cross-verify...")
    probes = run_non_classical_probes()
    native_cfd = run_native_openfoam_gci_and_cross_verify()
    print("6/6 Second-platform WSL2 Linux x86_64 release benchmark...")
    linux_b300 = run_wsl2_linux_bench()

    summary = {
        "version": "0.4.0",
        "sha256_backend": imp["sciverify_rs"]["sha256_backend"],
        "import_footprint": imp,
        "real_corpus_totals": audit["totals"],
        "real_corpus_by_provenance": audit["by_provenance"],
        "real_corpus_by_domain": {k: {kk: vv for kk, vv in v.items() if kk != "items"} for k, v in audit["by_domain"].items()},
        "specialized_lammps_probes_v040": probes,
        "multithread_batch_scaling": mt_scaling,
        "head_to_head_parsers": h2h,
        "malformed_1mb_linear_check": malformed,
        "bench_300_windows": b300,
        "bench_300_linux_wsl2": linux_b300,
        "native_openfoam14_postproc": native_cfd,
    }
    (OUT / "cpc_v040_benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT / "cpc_v040_corpus_audit_items.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps({
        "sha256_backend": summary["sha256_backend"],
        "totals": summary["real_corpus_totals"],
        "h2h_speedups_vs_py_stream": {k: v["speedup_vs_py_stream"] for k, v in h2h.items()},
        "h2h_inproc_vs_py_stream_ms": {k: [v["sciverify_inproc_mean_ms"], v["python_linear_stream_mean_ms"]] for k, v in h2h.items()},
        "mt_8t": mt_scaling[-1],
        "malformed_1mb": malformed,
        "probes_passed": sum(1 for x in probes["regime_profile_results"] if x["regime_passed"]),
        "linux_b300_total_ms": linux_b300["total_ms"],
        "native_gci_passed": native_cfd.get("cavity_3grid_native_gci", {}).get("passed"),
        "native_flux_passed": native_cfd.get("channel_flux_conservation_native", {}).get("passed"),
    }, indent=2))


if __name__ == "__main__":
    main()
