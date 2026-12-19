"""Comprehensive v0.3.1 benchmarks for Computer Physics Communications (CPiP):
1. Expanded multi-domain real corpus audit (~234 logs, >110 MB) with explicit
   provenance tiers (Independent External Public vs Local HPC Archive vs Local Solver Runs).
2. Multi-threaded HPC batch scaling (1, 2, 4, 8 threads via zero-dep std::thread::scope).
3. Head-to-head cold-start vs warm steady-state parser benchmarks:
   - sciverify-rs v0.3.1 (in-process & persistent MCP)
   - Optimized linear pure-Python streaming verifier (+ SHA-256, zero regex)
   - Compiled linear Python regex verifier (+ SHA-256)
   - Full-object domain libraries (Custodian, pymatgen, cclib, ASE)
4. 1 MB malformed-line linear safety check, real 3-grid OpenFOAM Roache GCI, and bench-300.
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

ROOT = Path(r"<WORK_DIR>")
CORPUS = ROOT / "corpus_v031"
OUT = ROOT / "experiments_v031"
OUT.mkdir(parents=True, exist_ok=True)
JOCS_EXP = Path(r"<WORK_DIR>/experiments")
SCIVERIFY_EXE = Path(r"<REPO_DIR>/target\release\sciverify.exe")
sys.path.insert(0, r"<REPO_DIR>/python")

from sciverify import McpClient  # noqa: E402


# -----------------------------------------------------------------------------
# Provenance classifier (strictly transparent: Public External vs Local Archive vs Local Solver)
# -----------------------------------------------------------------------------
def classify_provenance(domain: str, filename: str) -> str:
    if filename.startswith("real_"):
        return "local_reproducible_solver"
    if filename.startswith("prod_"):
        return "local_hpc_archive"
    return "public_external"


# -----------------------------------------------------------------------------
# Baseline A: Compiled Python regex verifier (+ SHA-256 for apples-to-apples parity)
# -----------------------------------------------------------------------------
RE_NONFINITE = re.compile(
    r"(?:^|[\s=:,;\(\)\[\]\{\}])(?:[+-]?(?:NaN|nan|NAN|Inf|inf|INF|Infinity))(?:$|[\s=:,;\(\)\[\]\{\}])"
)
RE_QE_E = re.compile(r"^\s*!.*total energy\s*=\s*([+-]?\d+(?:\.\d+)?(?:[eEdD][+-]?\d+)?)", re.M)
RE_QE_ACC = re.compile(r"estimated scf accuracy\s*<\s*([+-]?\d+(?:\.\d+)?(?:[eEdD][+-]?\d+)?)", re.I)
RE_QE_F = re.compile(r"^\s*Total force\s*=\s*([+-]?\d+(?:\.\d+)?(?:[eEdD][+-]?\d+)?)", re.M)
RE_VASP_E = re.compile(r"free\s+energy\s+TOTEN\s*=\s*([+-]?\d+(?:\.\d+)?(?:[eEdD][+-]?\d+)?)")
RE_ORCA_E = re.compile(r"FINAL SINGLE POINT ENERGY\s+([+-]?\d+(?:\.\d+)?(?:[eEdD][+-]?\d+)?)")
RE_ORCA_F = re.compile(r"^\s*\d+:\s*([+-]?\d+(?:\.\d+)?)\s+cm\*\*-1", re.M)
RE_OF_NO = re.compile(r"Mesh non-orthogonality Max:\s*([+-]?\d+(?:\.\d+)?)", re.I)
RE_OF_SK = re.compile(r"Max skewness\s*=\s*([+-]?\d+(?:\.\d+)?)", re.I)
RE_OF_RES = re.compile(
    r"Solving for \S+,\s*Initial residual = [^,]+,\s*Final residual = ([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
)
RE_OF_CFL = re.compile(r"Courant Number mean:\s*[0-9.eE+-]+\s*max:\s*([0-9.eE+-]+)")


def py_regex_verify(domain: str, text: str) -> tuple[bool, str]:
    digest = hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()
    if RE_NONFINITE.search(text):
        return False, digest
    if domain == "dft":
        has_conv = "convergence has been achieved" in text and "convergence NOT achieved" not in text.split("convergence has been achieved")[-1]
        es = RE_QE_E.findall(text)
        accs = RE_QE_ACC.findall(text)
        fs = RE_QE_F.findall(text)
        ok_acc = not accs or float(accs[-1].replace("D", "E").replace("d", "e")) <= 1e-6
        is_relax = ("BFGS Geometry Optimization" in text) or ("number of bfgs steps" in text)
        ok_f = (not is_relax) or (not fs) or float(fs[-1].replace("D", "E").replace("d", "e")) <= 0.01
        return has_conv and bool(es) and ok_acc and ok_f and ("JOB DONE." in text), digest
    if domain == "vasp":
        es = RE_VASP_E.findall(text)
        ok_scf = "aborting loop because EDIFF is reached" in text and "EDIFF is not reached" not in text and "ZBRENT: fatal error" not in text
        ok_term = ("Voluntary context switches:" in text) or ("General timing and accounting" in text)
        return ok_scf and bool(es) and ok_term, digest
    if domain == "orca":
        es = RE_ORCA_E.findall(text)
        fs = [float(x) for x in RE_ORCA_F.findall(text)]
        ok_scf = "SCF CONVERGED AFTER" in text and "ABORTING THE RUN" not in text
        ok_f = not fs or min(fs) >= -10.0
        return ok_scf and bool(es) and ok_f and ("ORCA TERMINATED NORMALLY" in text), digest
    if domain == "lammps":
        if "Lost atoms" in text or "ERROR:" in text:
            return False, digest
        return ("Total wall time:" in text) or ("Loop time of" in text), digest
    if domain == "cfd-mesh":
        nos = [float(x) for x in RE_OF_NO.findall(text)]
        sks = [float(x) for x in RE_OF_SK.findall(text)]
        return (not nos or max(nos) <= 65.0) and (not sks or max(sks) <= 4.0) and ("negative volume" not in text.lower()), digest
    if domain == "cfd-solver":
        res = [float(x) for x in RE_OF_RES.findall(text)]
        cfls = [float(x) for x in RE_OF_CFL.findall(text)]
        return ("FOAM FATAL" not in text) and (not res or res[-1] <= 1e-4) and (not cfls or max(cfls) <= 1.0), digest
    return False, digest


# -----------------------------------------------------------------------------
# Baseline B: Optimized linear pure-Python streaming verifier (ZERO regexes, + SHA-256)
# Apples-to-apples algorithmic baseline isolating Rust vs hand-tuned streaming Python.
# -----------------------------------------------------------------------------
_NONFINITE_TOKS = {"nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}


def _line_has_nonfinite_py(line: str) -> bool:
    if ("NaN" not in line) and ("nan" not in line) and ("Inf" not in line) and ("inf" not in line) and ("******" not in line):
        return False
    low = line.lower()
    if "floating point exception" in low or "smass" in low or "nose-frequency" in low:
        return False
    s = line.strip()
    if len(s) >= 10 and all(c in "*-=+#~" for c in s):
        return False
    for tok in s.replace("=", " ").replace(",", " ").replace(";", " ").split():
        tl = tok.strip("()[]{}:").lower()
        if tl in _NONFINITE_TOKS or ("******" in tok and len(tok) >= 6):
            return True
    return False


def py_stream_verify(domain: str, text: str) -> tuple[bool, str]:
    digest = hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()
    lines = text.splitlines()
    for ln in lines:
        if _line_has_nonfinite_py(ln):
            return False, digest

    if domain == "dft":
        final_conv = False
        has_e = False
        last_acc = None
        last_f = None
        is_relax = False
        job_done = False
        for ln in lines:
            if "convergence has been achieved" in ln:
                final_conv = True
            elif "convergence NOT achieved" in ln:
                final_conv = False
            elif "BFGS Geometry Optimization" in ln or "number of bfgs steps" in ln:
                is_relax = True
            elif "JOB DONE." in ln:
                job_done = True
            elif "total energy" in ln and "!" in ln and "=" in ln:
                has_e = True
            elif "estimated scf accuracy" in ln and "<" in ln:
                part = ln.split("<", 1)[1].strip().split()
                if part:
                    try:
                        last_acc = float(part[0].replace("D", "E").replace("d", "e"))
                    except ValueError:
                        pass
            elif "Total force" in ln and "=" in ln:
                part = ln.split("=", 1)[1].strip().split()
                if part:
                    try:
                        last_f = float(part[0].replace("D", "E").replace("d", "e"))
                    except ValueError:
                        pass
        ok_acc = (last_acc is None) or (last_acc <= 1e-6)
        ok_f = (not is_relax) or (last_f is None) or (last_f <= 0.01)
        return (final_conv and has_e and ok_acc and ok_f and job_done), digest

    if domain == "vasp":
        scf_ok = False
        has_e = False
        term_ok = False
        fatal = False
        in_force = False
        max_f = 0.0
        for ln in lines:
            if "Iteration" in ln and "(" in ln:
                if "(   1)" in ln or "(  1)" in ln or "( 1)" in ln or "(1)" in ln:
                    scf_ok = False
            if "aborting loop because EDIFF is reached" in ln:
                scf_ok = True
            elif "EDIFF is not reached" in ln or "ZBRENT: fatal error" in ln:
                fatal = True
            elif "free  energy   TOTEN" in ln and "=" in ln:
                has_e = True
            elif "Voluntary context switches:" in ln or "General timing and accounting" in ln:
                term_ok = True
            elif "POSITION" in ln and "TOTAL-FORCE" in ln:
                in_force = True
                max_f = 0.0
                continue
            elif in_force:
                s = ln.strip()
                if s.startswith("----"):
                    continue
                cols = s.split()
                if len(cols) >= 6:
                    try:
                        fx, fy, fz = float(cols[3]), float(cols[4]), float(cols[5])
                        fn = (fx * fx + fy * fy + fz * fz) ** 0.5
                        if fn > max_f:
                            max_f = fn
                    except ValueError:
                        in_force = False
                elif cols:
                    in_force = False
        return (scf_ok and has_e and term_ok and not fatal and max_f <= 0.02), digest

    if domain == "orca":
        scf_ok = False
        has_e = False
        term_ok = False
        abort = False
        in_freq = False
        min_freq = 0.0
        for ln in lines:
            if "SCF CONVERGED AFTER" in ln:
                scf_ok = True
            elif "ABORTING THE RUN" in ln or "Error" in ln and "ORCA finished by error" in ln:
                abort = True
            elif "FINAL SINGLE POINT ENERGY" in ln:
                has_e = True
            elif "ORCA TERMINATED NORMALLY" in ln:
                term_ok = True
            elif "VIBRATIONAL FREQUENCIES" in ln:
                in_freq = True
                min_freq = 0.0
            elif in_freq:
                if "cm**-1" in ln and ":" in ln:
                    parts = ln.split(":", 1)[1].strip().split()
                    if parts:
                        try:
                            fv = float(parts[0])
                            if fv < min_freq:
                                min_freq = fv
                        except ValueError:
                            pass
                elif ln.strip().startswith("NORMAL MODES"):
                    in_freq = False
        return (scf_ok and has_e and term_ok and not abort and min_freq >= -10.0), digest

    if domain == "lammps":
        saw_done = False
        thermo = False
        e_idx = None
        t_idx = None
        cur_e = []
        max_t = 0.0
        for ln in lines:
            if "Lost atoms" in ln or "ERROR:" in ln or "Out of range atoms" in ln:
                return False, digest
            if "Total wall time:" in ln or "Loop time of" in ln:
                saw_done = True
            s = ln.strip()
            low = s.lower()
            if low.startswith("fix ") and any(k in low for k in (" nvt", " npt", " langevin", " temp/", " hmc")):
                thermo = True
            cols = s.split()
            if not cols:
                continue
            if cols[0] == "Step":
                e_idx = cols.index("TotEng") if "TotEng" in cols else None
                t_idx = cols.index("Temp") if "Temp" in cols else None
                cur_e = []
            elif cols[0] == "Loop":
                e_idx = t_idx = None
            elif e_idx is not None or t_idx is not None:
                try:
                    int(cols[0])
                    if e_idx is not None and e_idx < len(cols):
                        cur_e.append(float(cols[e_idx]))
                    if t_idx is not None and t_idx < len(cols):
                        tv = float(cols[t_idx])
                        if tv > max_t:
                            max_t = tv
                except ValueError:
                    pass
        ok_drift = True
        if len(cur_e) >= 2:
            if thermo and len(cur_e) >= 8:
                n = len(cur_e)
                q2, q3 = n // 2, (3 * n) // 4
                e0 = sum(cur_e[q2:q3]) / (q3 - q2)
                e1 = sum(cur_e[q3:n]) / (n - q3)
                ok_drift = abs(e1 - e0) / max(abs(e0), 1.0) <= 0.25
            else:
                e0, e1 = cur_e[0], cur_e[-1]
                ok_drift = abs(e1 - e0) / max(abs(e0), 1.0) <= 0.05
        return (saw_done and ok_drift and max_t <= 5000.0), digest

    if domain == "cfd-mesh":
        max_no = 0.0
        max_sk = 0.0
        for ln in lines:
            low = ln.lower()
            if "negative volume" in low:
                return False, digest
            if "mesh non-orthogonality max:" in low:
                try:
                    max_no = max(max_no, float(low.split("max:", 1)[1].strip().split()[0]))
                except ValueError:
                    pass
            elif "max skewness =" in low:
                try:
                    max_sk = max(max_sk, float(low.split("=", 1)[1].strip().split()[0]))
                except ValueError:
                    pass
        return (max_no <= 65.0 and max_sk <= 4.0), digest

    if domain == "cfd-solver":
        saw_end = False
        max_cfl = 0.0
        fields = {}
        for ln in lines:
            if "FOAM FATAL" in ln:
                return False, digest
            s = ln.strip()
            if s == "End":
                saw_end = True
            elif "Courant Number mean:" in ln and "max:" in ln:
                try:
                    max_cfl = max(max_cfl, float(ln.split("max:", 1)[1].strip().split()[0]))
                except ValueError:
                    pass
            elif "Solving for " in ln and "Final residual =" in ln:
                try:
                    fld = ln.split("Solving for ", 1)[1].split(",", 1)[0].strip()
                    rv = float(ln.split("Final residual =", 1)[1].split(",", 1)[0].strip())
                    fields[fld] = rv
                except ValueError:
                    pass
        max_res = max(fields.values()) if fields else 0.0
        return (saw_end and max_cfl <= 1.0 and max_res <= 1e-4), digest

    return False, digest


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
    results["sciverify_rs"] = {
        "binary_bytes": SCIVERIFY_EXE.stat().st_size,
        "external_crate_deps": 0,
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
    all_sizes = []
    all_us = []

    for cli_dom, folder in domains:
        dpath = CORPUS / folder
        proc = subprocess.run(
            [str(SCIVERIFY_EXE), "audit-dir", cli_dom, str(dpath), "--threads", "1"],
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(proc.stdout)
        vcounts = {}
        prov_counts = {}
        for it in data["items"]:
            all_sizes.append(it["bytes"])
            all_us.append(it["us"])
            prov = classify_provenance(folder, it["file"])
            it["provenance"] = prov
            prov_counts[prov] = prov_counts.get(prov, 0) + 1
            pa = prov_acc.setdefault(
                prov, {"logs": 0, "bytes": 0, "passed": 0, "failed": 0, "silent": 0}
            )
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

    # Multi-thread scaling benchmark (1, 2, 4, 8 threads) across the full corpus (3 reps median)
    mt_scaling = []
    # Warm up page cache once
    for cli_dom, folder in domains:
        subprocess.run([str(SCIVERIFY_EXE), "audit-dir", cli_dom, str(CORPUS / folder), "--threads", "4"], capture_output=True, check=True)

    base_verify_ms = None
    for t in [1, 2, 4, 8]:
        rep_verify_ms = []
        rep_total_ms = []
        for _ in range(3):
            v_sum = 0.0
            e_sum = 0.0
            for cli_dom, folder in domains:
                p = subprocess.run(
                    [str(SCIVERIFY_EXE), "audit-dir", cli_dom, str(CORPUS / folder), "--threads", str(t)],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                d = json.loads(p.stdout)
                v_sum += float(d["verify_wall_ms"])
                e_sum += float(d["total_wall_ms"])
            rep_verify_ms.append(v_sum)
            rep_total_ms.append(e_sum)
        med_v = statistics.median(rep_verify_ms)
        med_e = statistics.median(rep_total_ms)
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
            oc = Outcar(str(fp))
            _ = oc.final_energy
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
                    c1 = bool(VaspErrorHandler(output_filename="vasp.out").check())
                    c2 = bool(PositiveEnergyErrorHandler(output_filename="OUTCAR").check())
                    if c1 or c2:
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
            d = cclib.io.ccread(str(fp))
            if d is not None:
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

    # LAMMPS & OpenFOAM Mesh & Solver
    h2h["md_lammps"] = bench_core("lammps", "verify_lammps", "md_lammps")
    h2h["cfd_openfoam_mesh"] = bench_core("cfd-mesh", "verify_cfd", "cfd_openfoam_mesh")
    h2h["cfd_openfoam_solver"] = bench_core("cfd-solver", "verify_cfd", "cfd_openfoam_solver")
    return h2h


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


def run_bench300_and_gci():
    p = subprocess.run([str(SCIVERIFY_EXE), "bench-300"], capture_output=True, text=True, check=True)
    b300 = json.loads(p.stdout)

    gci_file = JOCS_EXP / "openfoam_real_3grid_gci.json"
    g = json.loads(gci_file.read_text(encoding="utf-8"))
    with McpClient(binary=SCIVERIFY_EXE) as client:
        rec = client.call_tool(
            "verify_cfd",
            {
                "solver_path": str(CORPUS / "cfd_openfoam_solver" / "real_of14_icofoam_gci_40x40_ok.log"),
                "gci_f3": g["grid_10"]["mean_speed_mps"],
                "gci_f2": g["grid_20"]["mean_speed_mps"],
                "gci_f1": g["grid_40"]["mean_speed_mps"],
                "gci_r": 2.0,
            },
        )
    return b300, {"grid_qoi_mean_speed_mps": {"coarse_10x10": g["grid_10"]["mean_speed_mps"], "medium_20x20": g["grid_20"]["mean_speed_mps"], "fine_40x40": g["grid_40"]["mean_speed_mps"]}, "sciverify_receipt": rec}


def main():
    print("1/5 Measuring import footprint & binary metadata...")
    imp = measure_import_footprint()
    print("2/5 Auditing expanded real 5-domain corpus + 1..8 thread HPC scaling...")
    audit, mt_scaling = run_corpus_audit_and_scaling()
    print("3/5 Running head-to-head steady-state benchmarks (incl. zero-regex Python streaming)...")
    h2h = run_head_to_head(audit)
    print("4/5 Running 1 MB malformed-line linear safety check...")
    malformed = run_malformed_linear_check()
    print("5/5 Running bench-300, specialized non-classical LAMMPS probes, and real 3-grid OpenFOAM Roache GCI...")
    b300, gci = run_bench300_and_gci()
    spec_dir = CORPUS / "md_lammps_specialized_probes"
    spec_audit = None
    if spec_dir.exists():
        sp = subprocess.run([str(SCIVERIFY_EXE), "audit-dir", "lammps", str(spec_dir), "--threads", "1"], capture_output=True, text=True, check=True)
        spec_audit = json.loads(sp.stdout)

    summary = {
        "version": "0.3.1",
        "import_footprint": imp,
        "real_corpus_totals": audit["totals"],
        "real_corpus_by_provenance": audit["by_provenance"],
        "real_corpus_by_domain": {
            k: {kk: vv for kk, vv in v.items() if kk != "items"}
            for k, v in audit["by_domain"].items()
        },
        "specialized_lammps_probes": spec_audit,
        "multithread_batch_scaling": mt_scaling,
        "head_to_head_parsers": h2h,
        "malformed_1mb_linear_check": malformed,
        "bench_300": b300,
        "real_3grid_openfoam_gci": gci,
    }
    (OUT / "cpc_v031_benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT / "cpc_v031_corpus_audit_items.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps({
        "totals": summary["real_corpus_totals"],
        "by_provenance": summary["real_corpus_by_provenance"],
        "mt_scaling": summary["multithread_batch_scaling"],
        "malformed_1mb": summary["malformed_1mb_linear_check"],
    }, indent=2))


if __name__ == "__main__":
    main()
