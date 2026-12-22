//! `sciverify` — Sub-millisecond deterministic scientific contract CLI & MCP server (v0.4.2).

use sciverify_cfd::{
    parse_openfoam_checkmesh, parse_openfoam_postprocessing_last, verify_cfd_flux_native,
    verify_cfd_gci_native, CfdContractConfig, CfdInput, CfdVerifier, ThreeGridGci,
};
use sciverify_core::json::{parse_json, JsonValue};
use sciverify_core::{
    cross_verify_relative_error_ok, json_escape, matching_significant_digits,
    sha256::{sha256_backend_name, sha256_hex},
    GateReceipt, VerifierGate, Violation,
};
use sciverify_dft::{
    DftContractConfig, DftInput, DftVerifier, LammpsContractConfig, LammpsEnsemble, LammpsInput,
    LammpsRegime, LammpsVerifier, OrcaContractConfig, OrcaInput, OrcaVerifier, VaspContractConfig,
    VaspInput, VaspVerifier,
};
use sciverify_ml::{MlParityInput, MlParityVerifier};
use std::env;
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::Path;
use std::process;
use std::time::Instant;

fn print_usage() {
    eprintln!(
        "sciverify 0.4.2 — Formally Verified Sub-Millisecond Scientific Contract Gate\n\n\
         USAGE:\n\
           sciverify dft <pw_out_path> [--max-force <val>] [--max-stress <kbar>] [--rocrate]\n\
           sciverify vasp <outcar_path> [--max-force <val>] [--rocrate]\n\
           sciverify orca <orca_out_path> [--expected-imag <n>] [--rocrate]\n\
           sciverify lammps <lammps_log_path> [--ensemble auto|nve|nvt|npt] [--regime classical|plasma-eff|alchemical-fep|coarse-relax] [--rocrate]\n\
           sciverify cfd-mesh <checkmesh_log_path> [--residual <val>] [--max-non-ortho <deg>] [--solver-log <path>] [--rocrate]\n\
           sciverify cfd-solver <solver_log_path> [--max-courant <val>] [--max-residual <val>] [--rocrate]\n\
           sciverify cfd-flux-native <inlet_flux_dat> <outlet_flux_dat> [--col <idx>] [--solver-log <path>] [--rocrate]\n\
           sciverify cfd-gci-native <coarse_pp> <medium_pp> <fine_pp> --r <ratio> [--col <idx>] [--solver-log <path>] [--inlet-flux <path> --outlet-flux <path>] [--rocrate]\n\
           sciverify cross-verify <val_a> <val_b> [--max-rel-err <tol>] [--label-a <name>] [--label-b <name>] [--rocrate]\n\
           sciverify audit-dir <dft|vasp|orca|lammps|cfd-mesh|cfd-solver> <directory> [--threads <n>] [--regime <name>]\n\
           sciverify self-bench\n\
           sciverify bench-300\n\
           sciverify mcp-stdio\n"
    );
}

fn flag_f64(args: &[String], name: &str) -> Option<f64> {
    args.iter()
        .position(|a| a == name)
        .and_then(|p| args.get(p + 1))
        .and_then(|s| s.parse::<f64>().ok())
}

fn flag_usize(args: &[String], name: &str) -> Option<usize> {
    args.iter()
        .position(|a| a == name)
        .and_then(|p| args.get(p + 1))
        .and_then(|s| s.parse::<usize>().ok())
}

fn flag_str<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.iter()
        .position(|a| a == name)
        .and_then(|p| args.get(p + 1))
        .map(String::as_str)
}

fn parse_ensemble(s: Option<&str>) -> LammpsEnsemble {
    match s.map(|v| v.to_ascii_lowercase()).as_deref() {
        Some("nve") => LammpsEnsemble::Nve,
        Some("nvt") => LammpsEnsemble::Nvt,
        Some("npt") => LammpsEnsemble::Npt,
        _ => LammpsEnsemble::Auto,
    }
}

fn parse_regime(s: Option<&str>) -> LammpsRegime {
    match s.map(|v| v.to_ascii_lowercase()).as_deref() {
        Some("plasma-eff") | Some("eff") => LammpsRegime::PlasmaEff,
        Some("alchemical-fep") | Some("fep") => LammpsRegime::AlchemicalFep,
        Some("coarse-relax") | Some("coarse") | Some("oxdna") => LammpsRegime::CoarseRelax,
        _ => LammpsRegime::Classical,
    }
}

fn cmd_dft(path: &str, args: &[String], emit_rocrate: bool) -> i32 {
    let text = match fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("error reading {}: {}", path, e);
            return 2;
        }
    };
    let mut cfg = DftContractConfig::default();
    if let Some(mf) = flag_f64(args, "--max-force") {
        cfg.max_total_force_ry_au = mf;
    }
    if let Some(ms) = flag_f64(args, "--max-stress") {
        cfg.max_stress_kbar = Some(ms);
    }
    let verifier = DftVerifier::new(cfg);
    let rec = verifier.verify(&DftInput {
        pw_out_text: text,
        ecut_sweep: vec![],
    });
    println!(
        "{}",
        if emit_rocrate {
            rec.to_rocrate_json(path)
        } else {
            rec.to_json()
        }
    );
    if rec.passed { 0 } else { 1 }
}

fn cmd_vasp(path: &str, args: &[String], emit_rocrate: bool) -> i32 {
    let text = match fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("error reading {}: {}", path, e);
            return 2;
        }
    };
    let mut cfg = VaspContractConfig::default();
    if let Some(mf) = flag_f64(args, "--max-force") {
        cfg.max_force_ev_a = mf;
    }
    let verifier = VaspVerifier::new(cfg);
    let rec = verifier.verify(&VaspInput { outcar_text: text });
    println!(
        "{}",
        if emit_rocrate {
            rec.to_rocrate_json(path)
        } else {
            rec.to_json()
        }
    );
    if rec.passed { 0 } else { 1 }
}

fn cmd_orca(path: &str, args: &[String], emit_rocrate: bool) -> i32 {
    let text = match fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("error reading {}: {}", path, e);
            return 2;
        }
    };
    let mut cfg = OrcaContractConfig::default();
    if let Some(n) = flag_usize(args, "--expected-imag") {
        cfg.expected_imaginary_modes = n;
        cfg.auto_detect_ts = false;
    }
    let verifier = OrcaVerifier::new(cfg);
    let rec = verifier.verify(&OrcaInput { orca_out_text: text });
    println!(
        "{}",
        if emit_rocrate {
            rec.to_rocrate_json(path)
        } else {
            rec.to_json()
        }
    );
    if rec.passed { 0 } else { 1 }
}

fn cmd_lammps(path: &str, args: &[String], emit_rocrate: bool) -> i32 {
    let text = match fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("error reading {}: {}", path, e);
            return 2;
        }
    };
    let regime = parse_regime(flag_str(args, "--regime"));
    let mut cfg = LammpsContractConfig::from_regime(regime);
    cfg.ensemble = parse_ensemble(flag_str(args, "--ensemble"));
    let verifier = LammpsVerifier::new(cfg);
    let rec = verifier.verify(&LammpsInput { log_text: text });
    println!(
        "{}",
        if emit_rocrate {
            rec.to_rocrate_json(path)
        } else {
            rec.to_json()
        }
    );
    if rec.passed { 0 } else { 1 }
}

fn cmd_cfd_mesh(path: &str, args: &[String], emit_rocrate: bool) -> i32 {
    let text = match fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("error reading {}: {}", path, e);
            return 2;
        }
    };
    let fallback_res = flag_f64(args, "--residual").unwrap_or(1.0e-5);
    let solver_text = match flag_str(args, "--solver-log") {
        Some(sp) => match fs::read_to_string(sp) {
            Ok(t) => Some(t),
            Err(e) => {
                eprintln!("error reading solver log {}: {}", sp, e);
                return 2;
            }
        },
        None => None,
    };
    let mut cfg = CfdContractConfig::default();
    if let Some(no) = flag_f64(args, "--max-non-ortho") {
        cfg.max_non_orthogonality_deg = no;
    }
    if solver_text.is_some() {
        cfg.require_solver_end = true;
    }
    let inp = CfdVerifier::input_from_logs(Some(&text), solver_text.as_deref(), fallback_res);
    let rec = CfdVerifier::new(cfg).verify(&inp);
    println!(
        "{}",
        if emit_rocrate {
            rec.to_rocrate_json(path)
        } else {
            rec.to_json()
        }
    );
    if rec.passed { 0 } else { 1 }
}

fn cmd_cfd_solver(path: &str, args: &[String], emit_rocrate: bool) -> i32 {
    let text = match fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("error reading {}: {}", path, e);
            return 2;
        }
    };
    let mut cfg = CfdContractConfig {
        require_solver_end: true,
        ..CfdContractConfig::default()
    };
    if let Some(co) = flag_f64(args, "--max-courant") {
        cfg.max_courant_number = co;
    }
    if let Some(mr) = flag_f64(args, "--max-residual") {
        cfg.max_final_residual = mr;
    }
    let inp = CfdVerifier::input_from_logs(None, Some(&text), 1.0);
    let rec = CfdVerifier::new(cfg).verify(&inp);
    println!(
        "{}",
        if emit_rocrate {
            rec.to_rocrate_json(path)
        } else {
            rec.to_json()
        }
    );
    if rec.passed { 0 } else { 1 }
}

fn cmd_cfd_flux_native(
    inlet_path: &str,
    outlet_path: &str,
    args: &[String],
    emit_rocrate: bool,
) -> i32 {
    let inlet_txt = match fs::read_to_string(inlet_path) {
        Ok(t) => t,
        Err(e) => { eprintln!("error reading inlet flux {}: {}", inlet_path, e); return 2; }
    };
    let outlet_txt = match fs::read_to_string(outlet_path) {
        Ok(t) => t,
        Err(e) => { eprintln!("error reading outlet flux {}: {}", outlet_path, e); return 2; }
    };
    let col = flag_usize(args, "--col").unwrap_or(1);
    let solver_txt = match flag_str(args, "--solver-log") {
        Some(p) => match fs::read_to_string(p) {
            Ok(t) => Some(t),
            Err(e) => { eprintln!("error reading solver log {}: {}", p, e); return 2; }
        },
        None => None,
    };
    let cfg = CfdContractConfig {
        require_solver_end: solver_txt.is_some(),
        ..CfdContractConfig::default()
    };
    let rec = verify_cfd_flux_native(&inlet_txt, &outlet_txt, col, solver_txt.as_deref(), cfg);
    println!("{}", if emit_rocrate { rec.to_rocrate_json(inlet_path) } else { rec.to_json() });
    if rec.passed { 0 } else { 1 }
}

fn cmd_cfd_gci_native(
    coarse_path: &str,
    medium_path: &str,
    fine_path: &str,
    args: &[String],
    emit_rocrate: bool,
) -> i32 {
    let c_txt = match fs::read_to_string(coarse_path) {
        Ok(t) => t,
        Err(e) => { eprintln!("error reading {}: {}", coarse_path, e); return 2; }
    };
    let m_txt = match fs::read_to_string(medium_path) {
        Ok(t) => t,
        Err(e) => { eprintln!("error reading {}: {}", medium_path, e); return 2; }
    };
    let f_txt = match fs::read_to_string(fine_path) {
        Ok(t) => t,
        Err(e) => { eprintln!("error reading {}: {}", fine_path, e); return 2; }
    };
    let r = flag_f64(args, "--r").unwrap_or(2.0);
    let col = flag_usize(args, "--col").unwrap_or(1);
    let solver_txt = match flag_str(args, "--solver-log") {
        Some(p) => match fs::read_to_string(p) {
            Ok(t) => Some(t),
            Err(e) => { eprintln!("error reading solver log {}: {}", p, e); return 2; }
        },
        None => None,
    };
    let inlet_txt = flag_str(args, "--inlet-flux").and_then(|p| fs::read_to_string(p).ok());
    let outlet_txt = flag_str(args, "--outlet-flux").and_then(|p| fs::read_to_string(p).ok());
    let cfg = CfdContractConfig {
        require_solver_end: solver_txt.is_some(),
        ..CfdContractConfig::default()
    };
    let rec = verify_cfd_gci_native(
        &c_txt,
        &m_txt,
        &f_txt,
        r,
        col,
        solver_txt.as_deref(),
        inlet_txt.as_deref(),
        outlet_txt.as_deref(),
        cfg,
    );
    println!("{}", if emit_rocrate { rec.to_rocrate_json(fine_path) } else { rec.to_json() });
    if rec.passed { 0 } else { 1 }
}

fn build_cross_verify_receipt(
    val_a: f64,
    val_b: f64,
    max_rel_err: f64,
    label_a: &str,
    label_b: &str,
    raw_bytes: &[u8],
) -> GateReceipt {
    let started = Instant::now();
    let (ok, rel_err) = cross_verify_relative_error_ok(val_a, val_b, max_rel_err);
    let sig_digits = matching_significant_digits(val_a, val_b);
    let mut violations = Vec::new();
    if !ok {
        violations.push(Violation::hard_metric(
            "CROSS_CODE_QOI_DIVERGENCE",
            format!("Cross-verification between '{}' and '{}' exceeded relative tolerance.", label_a, label_b),
            rel_err,
            max_rel_err,
            "rel_err",
        ));
    }
    GateReceipt::finalize(
        "cross_verify",
        raw_bytes,
        started,
        1,
        violations,
        vec![],
        vec![
            ("value_a".to_string(), val_a),
            ("value_b".to_string(), val_b),
            ("relative_error".to_string(), rel_err),
            ("matching_significant_digits".to_string(), sig_digits),
            ("max_rel_err".to_string(), max_rel_err),
        ],
    )
}

fn cmd_cross_verify(arg_a: &str, arg_b: &str, args: &[String], emit_rocrate: bool) -> i32 {
    let val_a = match arg_a.parse::<f64>() {
        Ok(v) => v,
        Err(_) => { eprintln!("invalid numeric value_a: {}", arg_a); return 2; }
    };
    let val_b = match arg_b.parse::<f64>() {
        Ok(v) => v,
        Err(_) => { eprintln!("invalid numeric value_b: {}", arg_b); return 2; }
    };
    let tol = flag_f64(args, "--max-rel-err").unwrap_or(1.0e-3);
    let label_a = flag_str(args, "--label-a").unwrap_or("solver_a");
    let label_b = flag_str(args, "--label-b").unwrap_or("solver_b");
    let payload = format!("a={}:{};b={}:{};tol={}", label_a, arg_a, label_b, arg_b, tol);
    let rec = build_cross_verify_receipt(val_a, val_b, tol, label_a, label_b, payload.as_bytes());
    println!("{}", if emit_rocrate { rec.to_rocrate_json("cross_verify") } else { rec.to_json() });
    if rec.passed { 0 } else { 1 }
}

struct AuditItemResult {
    bytes: u64,
    us: f64,
    passed: bool,
    clean_banner: bool,
    json_line: String,
}

fn verify_audit_entry(domain: &str, name: &str, text: String, regime: LammpsRegime) -> Result<AuditItemResult, String> {
    let bytes = text.len() as u64;
    let t0 = Instant::now();
    let (rec, has_clean_banner) = match domain {
        "dft" => {
            let banner = text.contains("JOB DONE.");
            let r = DftVerifier::default().verify(&DftInput {
                pw_out_text: text,
                ecut_sweep: vec![],
            });
            (r, banner)
        }
        "vasp" => {
            let banner = text.contains("Voluntary context switches:")
                || text.contains("General timing and accounting");
            let r = VaspVerifier::default().verify(&VaspInput { outcar_text: text });
            (r, banner)
        }
        "orca" => {
            let banner = text.contains("ORCA TERMINATED NORMALLY");
            let r = OrcaVerifier::default().verify(&OrcaInput {
                orca_out_text: text,
            });
            (r, banner)
        }
        "lammps" => {
            let banner = (text.contains("Total wall time:") || text.contains("Loop time of"))
                && !text.contains("ERROR:")
                && !text.contains("Lost atoms");
            let r = LammpsVerifier::new(LammpsContractConfig::from_regime(regime))
                .verify(&LammpsInput { log_text: text });
            (r, banner)
        }
        "cfd-mesh" => {
            let banner = text.contains("Mesh OK.");
            let r = CfdVerifier::default()
                .verify(&CfdVerifier::input_from_logs(Some(&text), None, 1.0e-5));
            (r, banner)
        }
        "cfd-solver" => {
            let banner = text.lines().any(|l| l.trim() == "End") && !text.contains("FOAM FATAL");
            let v = CfdVerifier::new(CfdContractConfig {
                require_solver_end: true,
                ..CfdContractConfig::default()
            });
            let r = v.verify(&CfdVerifier::input_from_logs(None, Some(&text), 1.0));
            (r, banner)
        }
        other => return Err(format!("Unknown audit-dir domain: {}", other)),
    };
    let us = t0.elapsed().as_secs_f64() * 1_000_000.0;
    let vcodes: Vec<String> = rec
        .violations
        .iter()
        .map(|v| format!("\"{}\"", json_escape(&v.code)))
        .collect();
    let json_line = format!(
        "{{\"file\":\"{}\",\"bytes\":{},\"us\":{:.2},\"passed\":{},\"clean_banner\":{},\"violations\":[{}]}}",
        json_escape(name),
        bytes,
        us,
        rec.passed,
        has_clean_banner,
        vcodes.join(",")
    );
    Ok(AuditItemResult {
        bytes,
        us,
        passed: rec.passed,
        clean_banner: has_clean_banner,
        json_line,
    })
}

fn run_audit_dir_internal(domain: &str, dir_path: &str, req_threads: usize, regime: LammpsRegime) -> Result<String, String> {
    if !matches!(
        domain,
        "dft" | "vasp" | "orca" | "lammps" | "cfd-mesh" | "cfd-solver"
    ) {
        return Err(format!("Unknown audit-dir domain: {}", domain));
    }
    let dir = Path::new(dir_path);
    let read_dir = fs::read_dir(dir)
        .map_err(|e| format!("error reading directory {}: {}", dir_path, e))?;
    let mut files: Vec<_> = read_dir
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.is_file())
        .collect();
    files.sort();

    let t_total = Instant::now();
    // Pre-read UTF-8 text buffers in deterministic sorted order for clean I/O vs compute separation
    let mut loaded: Vec<(String, String)> = Vec::with_capacity(files.len());
    for fp in &files {
        let name = fp
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown")
            .to_string();
        if let Ok(text) = fs::read_to_string(fp) {
            loaded.push((name, text));
        }
    }

    let threads = req_threads.max(1).min(loaded.len().max(1));
    let t_verify = Instant::now();
    let results: Vec<AuditItemResult> = if threads == 1 || loaded.len() <= 1 {
        let mut out = Vec::with_capacity(loaded.len());
        for (name, text) in loaded {
            out.push(verify_audit_entry(domain, &name, text, regime)?);
        }
        out
    } else {
        // Round-robin stripe assignment balances large & small logs evenly across workers
        let mut buckets: Vec<Vec<(usize, String, String)>> =
            (0..threads).map(|_| Vec::new()).collect();
        for (idx, (name, text)) in loaded.into_iter().enumerate() {
            buckets[idx % threads].push((idx, name, text));
        }
        let mut indexed_results: Vec<(usize, AuditItemResult)> = Vec::new();
        let mut first_err: Option<String> = None;
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(buckets.len());
            for bucket in buckets {
                handles.push(s.spawn(move || {
                    let mut local = Vec::with_capacity(bucket.len());
                    for (idx, name, text) in bucket {
                        local.push((idx, verify_audit_entry(domain, &name, text, regime)));
                    }
                    local
                }));
            }
            for h in handles {
                if let Ok(chunk) = h.join() {
                    for (idx, res) in chunk {
                        match res {
                            Ok(item) => indexed_results.push((idx, item)),
                            Err(e) if first_err.is_none() => first_err = Some(e),
                            Err(_) => {}
                        }
                    }
                }
            }
        });
        if let Some(e) = first_err {
            return Err(e);
        }
        indexed_results.sort_by_key(|(idx, _)| *idx);
        indexed_results.into_iter().map(|(_, item)| item).collect()
    };
    let verify_wall_ms = t_verify.elapsed().as_secs_f64() * 1000.0;
    let total_wall_ms = t_total.elapsed().as_secs_f64() * 1000.0;

    let mut total_bytes: u64 = 0;
    let mut passed_cnt: usize = 0;
    let mut failed_cnt: usize = 0;
    let mut silent_banner_fail_cnt: usize = 0;
    let mut us_samples: Vec<f64> = Vec::with_capacity(results.len());
    let mut items_json: Vec<String> = Vec::with_capacity(results.len());

    for item in results {
        total_bytes += item.bytes;
        us_samples.push(item.us);
        if item.passed {
            passed_cnt += 1;
        } else {
            failed_cnt += 1;
            if item.clean_banner {
                silent_banner_fail_cnt += 1;
            }
        }
        items_json.push(item.json_line);
    }

    let (mean_us, p95_us, max_us) = latency_stats(&mut us_samples);
    let total_mb = (total_bytes as f64) / (1024.0 * 1024.0);
    let verify_throughput_mb_s = if verify_wall_ms > 0.0 {
        total_mb / (verify_wall_ms / 1000.0)
    } else {
        0.0
    };
    let end_to_end_throughput_mb_s = if total_wall_ms > 0.0 {
        total_mb / (total_wall_ms / 1000.0)
    } else {
        0.0
    };
    Ok(format!(
        "{{\"domain\":\"{}\",\"threads\":{},\"count\":{},\"total_bytes\":{},\"passed\":{},\"failed\":{},\"silent_clean_banner_fails\":{},\"mean_us\":{:.2},\"p95_us\":{:.2},\"max_us\":{:.2},\"verify_wall_ms\":{:.3},\"total_wall_ms\":{:.3},\"verify_throughput_mb_s\":{:.2},\"end_to_end_throughput_mb_s\":{:.2},\"items\":[{}]}}",
        json_escape(domain),
        threads,
        passed_cnt + failed_cnt,
        total_bytes,
        passed_cnt,
        failed_cnt,
        silent_banner_fail_cnt,
        mean_us,
        p95_us,
        max_us,
        verify_wall_ms,
        total_wall_ms,
        verify_throughput_mb_s,
        end_to_end_throughput_mb_s,
        items_json.join(",")
    ))
}

fn cmd_audit_dir(domain: &str, dir_path: &str, args: &[String]) -> i32 {
    let threads = flag_usize(args, "--threads").unwrap_or(1);
    let regime = parse_regime(flag_str(args, "--regime"));
    match run_audit_dir_internal(domain, dir_path, threads, regime) {
        Ok(out) => {
            println!("{}", out);
            0
        }
        Err(e) => {
            eprintln!("{}", e);
            2
        }
    }
}

fn cmd_self_bench() -> i32 {
    let dft_v = DftVerifier::default();
    let cfd_v = CfdVerifier::default();
    let ml_v = MlParityVerifier::default();

    let dft_ok = DftInput {
        pw_out_text: "Program PWSCF v.7.3\nestimated scf accuracy < 1.0E-09 Ry\n\
                      convergence has been achieved in 16 iterations\n\
                      !    total energy = -154.321845 Ry\nTotal force = 0.00041 Ry/au\nJOB DONE.\n"
            .into(),
        ecut_sweep: vec![(50.0, -154.3205), (60.0, -154.3218)],
    };
    let dft_bad = DftInput {
        pw_out_text: "Program PWSCF v.7.3\nconvergence NOT achieved after 100 iterations\n\
                      total energy = -154.210412 Ry\nTotal force = 0.08420 Ry/au\nJOB DONE.\n"
            .into(),
        ecut_sweep: vec![(40.0, -154.1000), (50.0, -154.2104)],
    };

    let cfd_ok = CfdInput {
        max_non_orthogonality_deg: 41.2,
        max_skewness: 1.35,
        max_aspect_ratio: 18.4,
        negative_volume_cells: 0,
        final_residual: 1.4e-5,
        mass_flow_in: Some(0.0125),
        mass_flow_out: Some(0.012496),
        three_grid_gci: Some(ThreeGridGci {
            coarse: 10.42,
            medium: 10.18,
            fine: 10.12,
            refinement_ratio_r: 2.0,
        }),
        ..CfdInput::default()
    };
    let cfd_bad = CfdInput {
        max_non_orthogonality_deg: 78.4,
        max_skewness: 1.80,
        max_aspect_ratio: 20.0,
        negative_volume_cells: 2,
        final_residual: 4.2e-3,
        mass_flow_in: Some(0.0500),
        mass_flow_out: Some(0.0468),
        three_grid_gci: Some(ThreeGridGci {
            coarse: 18.5,
            medium: 15.9,
            fine: 14.2,
            refinement_ratio_r: 2.0,
        }),
        ..CfdInput::default()
    };

    let payload = b"{\"metric\":0.8742,\"preds\":[0.12,0.45,0.89]}".to_vec();
    let digest = sha256_hex(&payload);
    let ml_ok = MlParityInput {
        train_groups: vec!["G1".into(), "G2".into()],
        val_groups: vec!["G3".into(), "G4".into()],
        predictions: vec![0.12, 0.45, 0.89],
        artifact_metric: 0.8742,
        table_metric: 0.8742,
        prose_metric: 0.8742,
        artifact_payload: payload.clone(),
        declared_sha256: Some(digest),
    };
    let ml_bad = MlParityInput {
        train_groups: vec!["G1".into(), "G2".into()],
        val_groups: vec!["G2".into(), "G3".into()],
        predictions: vec![0.12, f64::NAN, 0.89],
        artifact_metric: 0.8742,
        table_metric: 0.8700,
        prose_metric: 0.8800,
        artifact_payload: payload,
        declared_sha256: Some("0".repeat(64)),
    };

    let iters = 1000usize;
    let t0 = Instant::now();
    let mut pass_ok = true;
    for _ in 0..iters {
        pass_ok &= dft_v.verify(&dft_ok).passed;
        pass_ok &= !dft_v.verify(&dft_bad).passed;
        pass_ok &= cfd_v.verify(&cfd_ok).passed;
        pass_ok &= !cfd_v.verify(&cfd_bad).passed;
        pass_ok &= ml_v.verify(&ml_ok).passed;
        pass_ok &= !ml_v.verify(&ml_bad).passed;
    }
    let total_checks = iters * 6;
    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let mean_us = (total_ms * 1000.0) / (total_checks as f64);

    println!(
        "{{\"benchmark\":\"sciverify_rust_6case_x1000\",\"sha256_backend\":\"{}\",\"all_assertions_passed\":{},\"total_checks\":{},\"total_ms\":{:.3},\"mean_us_per_check\":{:.3},\"mean_ms_per_check\":{:.6}}}",
        sha256_backend_name(),
        pass_ok,
        total_checks,
        total_ms,
        mean_us,
        mean_us / 1000.0
    );
    if pass_ok { 0 } else { 1 }
}

fn latency_stats(samples_us: &mut Vec<f64>) -> (f64, f64, f64) {
    samples_us.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = samples_us.len();
    if n == 0 {
        return (0.0, 0.0, 0.0);
    }
    let mean = samples_us.iter().sum::<f64>() / (n as f64);
    let p95_idx = ((n as f64) * 0.95).floor() as usize;
    let p95 = samples_us[p95_idx.min(n - 1)];
    let max = samples_us[n - 1];
    (mean, p95, max)
}

fn cmd_bench_300() -> i32 {
    let dft_v = DftVerifier::default();
    let vasp_v = VaspVerifier::default();
    let orca_v = OrcaVerifier::default();
    let lammps_v = LammpsVerifier::default();
    let cfd_v = CfdVerifier::default();
    let ml_v = MlParityVerifier::default();

    let mut dft_cases: Vec<(DftInput, bool)> = Vec::with_capacity(50);
    let mut vasp_cases: Vec<(VaspInput, bool)> = Vec::with_capacity(50);
    let mut orca_cases: Vec<(OrcaInput, bool)> = Vec::with_capacity(50);
    let mut lammps_cases: Vec<(LammpsInput, bool)> = Vec::with_capacity(50);
    let mut cfd_cases: Vec<(CfdInput, bool)> = Vec::with_capacity(50);
    let mut ml_cases: Vec<(MlParityInput, bool)> = Vec::with_capacity(50);

    for i in 0..25 {
        let e = -150.0 - (i as f64) * 0.37;
        dft_cases.push((
            DftInput {
                pw_out_text: format!(
                    "Program PWSCF v.7.6\nestimated scf accuracy < 1.0E-09 Ry\nconvergence has been achieved in {} iterations\n!    total energy = {:.6} Ry\nTotal force = 0.00045 Ry/au\nJOB DONE.\n",
                    12 + (i % 8),
                    e
                ),
                ecut_sweep: vec![(50.0, e + 0.0012), (60.0, e)],
            },
            true,
        ));
        let bad_mode = i % 5;
        let bad_txt = match bad_mode {
            0 => format!("Program PWSCF v.7.6\nconvergence NOT achieved after 100 iterations\ntotal energy = {:.6} Ry\nTotal force = 0.0005 Ry/au\nJOB DONE.\n", e),
            1 => format!("Program PWSCF v.7.6\nestimated scf accuracy < 5.0E-05 Ry\nconvergence has been achieved in 18 iterations\n!    total energy = {:.6} Ry\nTotal force = 0.0004 Ry/au\nJOB DONE.\n", e),
            2 => format!("Program PWSCF v.7.6\nBFGS Geometry Optimization\nestimated scf accuracy < 1.0E-09 Ry\nconvergence has been achieved in 15 iterations\n!    total energy = {:.6} Ry\nTotal force = 0.04800 Ry/au\nJOB DONE.\n", e),
            3 => "Program PWSCF v.7.6\nestimated scf accuracy < 1.0E-09 Ry\nconvergence has been achieved in 15 iterations\n!    total energy = NaN Ry\nTotal force = 0.0004 Ry/au\nJOB DONE.\n".to_string(),
            _ => format!("Program PWSCF v.7.6\nestimated scf accuracy < 1.0E-09 Ry\nconvergence has been achieved in 15 iterations\n!    total energy = {:.6} Ry\nTotal force = 0.0004 Ry/au\n", e),
        };
        dft_cases.push((DftInput { pw_out_text: bad_txt, ecut_sweep: vec![] }, false));

        vasp_cases.push((
            VaspInput {
                outcar_text: format!(
                    "aborting loop because EDIFF is reached\nfree  energy   TOTEN  = {:.6} eV\nPOSITION                                       TOTAL-FORCE (eV/Angst)\n-----------------------------------------------------------------------------------\n  0.0 0.0 0.0  0.0012 -0.0021 0.0011\nVoluntary context switches: {}\n",
                    -120.0 - (i as f64) * 0.41,
                    100 + i
                ),
            },
            true,
        ));
        let vbad = match i % 4 {
            0 => "EDIFF is not reached\nfree  energy   TOTEN  = -120.1 eV\nVoluntary context switches: 80\n".to_string(),
            1 => "aborting loop because EDIFF is reached\nfree  energy   TOTEN  = -120.1 eV\nPOSITION                                       TOTAL-FORCE (eV/Angst)\n----\n  0.0 0.0 0.0  0.0850 0.0000 0.0000\nVoluntary context switches: 80\n".to_string(),
            2 => "aborting loop because EDIFF is reached\nfree  energy   TOTEN  = NaN eV\nVoluntary context switches: 80\n".to_string(),
            _ => "aborting loop because EDIFF is reached\nfree  energy   TOTEN  = -120.1 eV\n".to_string(),
        };
        vasp_cases.push((VaspInput { outcar_text: vbad }, false));

        orca_cases.push((
            OrcaInput {
                orca_out_text: format!(
                    "SCF CONVERGED AFTER {} CYCLES\nFINAL SINGLE POINT ENERGY     {:.6}\nVIBRATIONAL FREQUENCIES\n  6:  {:.2} cm**-1\nTHERMOCHEMISTRY\n****ORCA TERMINATED NORMALLY****\n",
                    10 + (i % 6),
                    -76.4 - (i as f64) * 0.05,
                    410.0 + (i as f64) * 3.0
                ),
            },
            true,
        ));
        let obad = match i % 4 {
            0 => "SCF NOT CONVERGED\nFINAL SINGLE POINT ENERGY -76.1\n****ORCA TERMINATED NORMALLY****\n".to_string(),
            1 => "SCF CONVERGED AFTER 12 CYCLES\nFINAL SINGLE POINT ENERGY -76.1\nVIBRATIONAL FREQUENCIES\n  6: -142.5 cm**-1 ***imaginary mode***\nTHERMOCHEMISTRY\n****ORCA TERMINATED NORMALLY****\n".to_string(),
            2 => "Geometry Optimization Run\nSCF CONVERGED AFTER 12 CYCLES\nFINAL SINGLE POINT ENERGY -76.1\n****ORCA TERMINATED NORMALLY****\n".to_string(),
            _ => "SCF CONVERGED AFTER 12 CYCLES\nFINAL SINGLE POINT ENERGY -76.1\nABORTING THE RUN\n".to_string(),
        };
        orca_cases.push((OrcaInput { orca_out_text: obad }, false));

        lammps_cases.push((
            LammpsInput {
                log_text: format!(
                    "Step Temp TotEng\n0 300.0 -1000.0\n1000 {:.1} {:.2}\nLoop time of 1.2 on 4 procs\nTotal wall time: 0:00:02\n",
                    299.0 + (i as f64) * 0.2,
                    -1000.0 + (i as f64) * 0.05
                ),
            },
            true,
        ));
        let lbad = match i % 4 {
            0 => "Step Temp TotEng\n0 300.0 -1000.0\n500 310.0 -999.0\nERROR: Lost atoms: original 1000 current 995\nTotal wall time: 0:00:01\n".to_string(),
            1 => "Step Temp TotEng\n0 300.0 -1000.0\n500 7200.0 -800.0\nLoop time of 1.1 on 4 procs\nTotal wall time: 0:00:01\n".to_string(),
            2 => "Step Temp TotEng\n0 300.0 -1000.0\n500 305.0 -620.0\nLoop time of 1.1 on 4 procs\nTotal wall time: 0:00:01\n".to_string(),
            _ => "Step Temp TotEng\n0 300.0 -1000.0\n500 NaN -1000.0\nTotal wall time: 0:00:01\n".to_string(),
        };
        lammps_cases.push((LammpsInput { log_text: lbad }, false));

        cfd_cases.push((
            CfdInput {
                max_non_orthogonality_deg: 35.0 + (i as f64) * 0.8,
                max_skewness: 1.1 + (i as f64) * 0.05,
                max_aspect_ratio: 15.0 + (i as f64) * 0.5,
                negative_volume_cells: 0,
                final_residual: 1.2e-5,
                mass_flow_in: Some(0.020),
                mass_flow_out: Some(0.01999),
                ..CfdInput::default()
            },
            true,
        ));
        let cbad = match i % 4 {
            0 => CfdInput { max_non_orthogonality_deg: 72.5, max_skewness: 1.2, max_aspect_ratio: 12.0, final_residual: 1e-5, ..CfdInput::default() },
            1 => CfdInput { max_non_orthogonality_deg: 40.0, max_skewness: 4.5, max_aspect_ratio: 12.0, final_residual: 1e-5, ..CfdInput::default() },
            2 => CfdInput { max_non_orthogonality_deg: 40.0, max_skewness: 1.2, max_aspect_ratio: 12.0, negative_volume_cells: 3, final_residual: 1e-5, ..CfdInput::default() },
            _ => CfdInput { max_non_orthogonality_deg: 40.0, max_skewness: 1.2, max_aspect_ratio: 12.0, final_residual: 5e-2, ..CfdInput::default() },
        };
        cfd_cases.push((cbad, false));

        let payload = format!("{{\"metric\":0.88{},\"id\":{}}}", i % 10, i).into_bytes();
        let digest = sha256_hex(&payload);
        let mval = 0.88 + (i % 10) as f64 * 0.001;
        ml_cases.push((
            MlParityInput {
                train_groups: vec!["G1".into(), "G2".into()],
                val_groups: vec!["G3".into(), "G4".into()],
                predictions: vec![0.1, 0.5, 0.9],
                artifact_metric: mval,
                table_metric: mval,
                prose_metric: mval,
                artifact_payload: payload.clone(),
                declared_sha256: Some(digest),
            },
            true,
        ));
        let mbad = match i % 4 {
            0 => MlParityInput { train_groups: vec!["G1".into(), "G2".into()], val_groups: vec!["G2".into(), "G3".into()], predictions: vec![0.1, 0.5], artifact_metric: mval, table_metric: mval, prose_metric: mval, artifact_payload: payload.clone(), declared_sha256: None },
            1 => MlParityInput { train_groups: vec!["G1".into()], val_groups: vec!["G2".into()], predictions: vec![0.1, f64::NAN], artifact_metric: mval, table_metric: mval, prose_metric: mval, artifact_payload: payload.clone(), declared_sha256: None },
            2 => MlParityInput { train_groups: vec!["G1".into()], val_groups: vec!["G2".into()], predictions: vec![0.1, 0.5], artifact_metric: mval, table_metric: mval - 0.02, prose_metric: mval, artifact_payload: payload.clone(), declared_sha256: None },
            _ => MlParityInput { train_groups: vec!["G1".into()], val_groups: vec!["G2".into()], predictions: vec![0.1, 0.5], artifact_metric: mval, table_metric: mval, prose_metric: mval, artifact_payload: payload, declared_sha256: Some("0".repeat(64)) },
        };
        ml_cases.push((mbad, false));
    }

    let repeats = 100usize;
    let mut all_ok = true;
    let mut all_us: Vec<f64> = Vec::with_capacity(300 * repeats);
    let t_global = Instant::now();

    macro_rules! run_domain {
        ($cases:expr, $verifier:expr) => {{
            let mut lat = Vec::with_capacity($cases.len() * repeats);
            let mut tp = 0usize;
            let mut fp = 0usize;
            let mut tn = 0usize;
            let mut fn_ = 0usize;
            for _ in 0..repeats {
                for (inp, expect_pass) in &$cases {
                    let t0 = Instant::now();
                    let rec = $verifier.verify(inp);
                    let us = t0.elapsed().as_secs_f64() * 1_000_000.0;
                    lat.push(us);
                    all_us.push(us);
                    if rec.passed != *expect_pass {
                        all_ok = false;
                    }
                    match (*expect_pass, rec.passed) {
                        (false, false) => tp += 1,
                        (true, false) => fp += 1,
                        (true, true) => tn += 1,
                        (false, true) => fn_ += 1,
                    }
                }
            }
            let (mean, p95, max) = latency_stats(&mut lat);
            let det = if tp + fn_ > 0 { (tp as f64) * 100.0 / ((tp + fn_) as f64) } else { 100.0 };
            let fpr = if fp + tn > 0 { (fp as f64) * 100.0 / ((fp + tn) as f64) } else { 0.0 };
            (mean, p95, max, det, fpr)
        }};
    }

    let d_stat = run_domain!(dft_cases, dft_v);
    let v_stat = run_domain!(vasp_cases, vasp_v);
    let o_stat = run_domain!(orca_cases, orca_v);
    let l_stat = run_domain!(lammps_cases, lammps_v);
    let c_stat = run_domain!(cfd_cases, cfd_v);
    let m_stat = run_domain!(ml_cases, ml_v);

    let total_ms = t_global.elapsed().as_secs_f64() * 1000.0;
    let (g_mean, g_p95, g_max) = latency_stats(&mut all_us);
    let total_checks = 300 * repeats;

    println!(
        "{{\"benchmark\":\"sciverify_bench_300x100\",\"version\":\"0.4.2\",\"sha256_backend\":\"{}\",\"all_assertions_passed\":{},\"unique_cases\":300,\"repeats\":{},\"total_checks\":{},\"total_ms\":{:.3},\"overall_mean_us\":{:.3},\"overall_p95_us\":{:.3},\"overall_max_us\":{:.3},\
         \"domains\":{{\
           \"dft_pwscf\":{{\"cases\":50,\"detection_pct\":{:.2},\"fp_pct\":{:.2},\"mean_us\":{:.3},\"p95_us\":{:.3},\"max_us\":{:.3}}},\
           \"dft_vasp\":{{\"cases\":50,\"detection_pct\":{:.2},\"fp_pct\":{:.2},\"mean_us\":{:.3},\"p95_us\":{:.3},\"max_us\":{:.3}}},\
           \"qchem_orca\":{{\"cases\":50,\"detection_pct\":{:.2},\"fp_pct\":{:.2},\"mean_us\":{:.3},\"p95_us\":{:.3},\"max_us\":{:.3}}},\
           \"md_lammps\":{{\"cases\":50,\"detection_pct\":{:.2},\"fp_pct\":{:.2},\"mean_us\":{:.3},\"p95_us\":{:.3},\"max_us\":{:.3}}},\
           \"cfd_openfoam\":{{\"cases\":50,\"detection_pct\":{:.2},\"fp_pct\":{:.2},\"mean_us\":{:.3},\"p95_us\":{:.3},\"max_us\":{:.3}}},\
           \"ml_parity\":{{\"cases\":50,\"detection_pct\":{:.2},\"fp_pct\":{:.2},\"mean_us\":{:.3},\"p95_us\":{:.3},\"max_us\":{:.3}}}\
         }}}}",
        sha256_backend_name(),
        all_ok, repeats, total_checks, total_ms, g_mean, g_p95, g_max,
        d_stat.3, d_stat.4, d_stat.0, d_stat.1, d_stat.2,
        v_stat.3, v_stat.4, v_stat.0, v_stat.1, v_stat.2,
        o_stat.3, o_stat.4, o_stat.0, o_stat.1, o_stat.2,
        l_stat.3, l_stat.4, l_stat.0, l_stat.1, l_stat.2,
        c_stat.3, c_stat.4, c_stat.0, c_stat.1, c_stat.2,
        m_stat.3, m_stat.4, m_stat.0, m_stat.1, m_stat.2,
    );
    if all_ok { 0 } else { 1 }
}

fn format_json_id(val: Option<&JsonValue>) -> String {
    match val {
        Some(JsonValue::String(s)) => format!("\"{}\"", json_escape(s)),
        Some(JsonValue::Number(n)) if n.fract() == 0.0 => format!("{}", *n as i64),
        Some(JsonValue::Number(n)) => format!("{}", n),
        _ => "1".to_string(),
    }
}

fn load_arg_text(args: &JsonValue, text_key: &str, path_key: &str) -> Result<String, String> {
    if let Some(t) = args.get_str(text_key) {
        return Ok(t.to_string());
    }
    if let Some(p) = args.get_str(path_key) {
        return fs::read_to_string(p).map_err(|e| format!("Failed reading {}: {}", p, e));
    }
    Err(format!("Missing '{}' or '{}' argument.", text_key, path_key))
}

fn dispatch_mcp_tool(tool_name: &str, args: &JsonValue) -> Result<String, String> {
    match tool_name {
        "verify_dft" => {
            let text = load_arg_text(args, "text", "path")?;
            let mut cfg = DftContractConfig::default();
            if let Some(v) = args.get_f64("max_force") {
                cfg.max_total_force_ry_au = v;
            }
            if let Some(v) = args.get_f64("max_scf_accuracy") {
                cfg.max_scf_accuracy_ry = v;
            }
            if let Some(v) = args.get_f64("max_stress_kbar") {
                cfg.max_stress_kbar = Some(v);
            }
            if let Some(b) = args.get_bool("require_bfgs_converged") {
                cfg.require_bfgs_converged_for_relax = b;
            }
            Ok(DftVerifier::new(cfg)
                .verify(&DftInput {
                    pw_out_text: text,
                    ecut_sweep: vec![],
                })
                .to_json())
        }
        "verify_vasp" => {
            let text = load_arg_text(args, "text", "path")?;
            let mut cfg = VaspContractConfig::default();
            if let Some(v) = args.get_f64("max_force") {
                cfg.max_force_ev_a = v;
            }
            if let Some(b) = args.get_bool("require_ionic_convergence") {
                cfg.require_ionic_convergence = b;
            }
            Ok(VaspVerifier::new(cfg)
                .verify(&VaspInput { outcar_text: text })
                .to_json())
        }
        "verify_orca" => {
            let text = load_arg_text(args, "text", "path")?;
            let mut cfg = OrcaContractConfig::default();
            if let Some(n) = args.get_usize("expected_imaginary_modes") {
                cfg.expected_imaginary_modes = n;
                cfg.auto_detect_ts = false;
            }
            if let Some(b) = args.get_bool("auto_detect_ts") {
                cfg.auto_detect_ts = b;
            }
            Ok(OrcaVerifier::new(cfg)
                .verify(&OrcaInput { orca_out_text: text })
                .to_json())
        }
        "verify_lammps" => {
            let text = load_arg_text(args, "text", "path")?;
            let regime = parse_regime(args.get_str("regime"));
            let mut cfg = LammpsContractConfig::from_regime(regime);
            if args.get_str("ensemble").is_some() {
                cfg.ensemble = parse_ensemble(args.get_str("ensemble"));
            }
            if let Some(v) = args.get_f64("max_rel_energy_drift") {
                cfg.max_rel_energy_drift = v;
            }
            if let Some(v) = args.get_f64("max_temp_k") {
                cfg.max_temp_k = v;
            }
            Ok(LammpsVerifier::new(cfg)
                .verify(&LammpsInput { log_text: text })
                .to_json())
        }
        "verify_cfd_gci_native" => {
            let c_txt = load_arg_text(args, "coarse_text", "coarse_path")?;
            let m_txt = load_arg_text(args, "medium_text", "medium_path")?;
            let f_txt = load_arg_text(args, "fine_text", "fine_path")?;
            let r = args.get_f64("r").unwrap_or(2.0);
            let col = args.get_usize("col").unwrap_or(1);
            let solver_txt = load_arg_text(args, "solver_text", "solver_path").ok();
            let inlet_txt = load_arg_text(args, "inlet_text", "inlet_path").ok();
            let outlet_txt = load_arg_text(args, "outlet_text", "outlet_path").ok();
            let cfg = CfdContractConfig {
                require_solver_end: solver_txt.is_some(),
                ..CfdContractConfig::default()
            };
            Ok(verify_cfd_gci_native(
                &c_txt,
                &m_txt,
                &f_txt,
                r,
                col,
                solver_txt.as_deref(),
                inlet_txt.as_deref(),
                outlet_txt.as_deref(),
                cfg,
            )
            .to_json())
        }
        "cross_verify_codes" => {
            let col = args.get_usize("col").unwrap_or(1);
            let val_a = match args.get_f64("value_a") {
                Some(v) => v,
                None => {
                    let t = load_arg_text(args, "text_a", "path_a")?;
                    parse_openfoam_postprocessing_last(&t, col).unwrap_or(f64::NAN)
                }
            };
            let val_b = match args.get_f64("value_b") {
                Some(v) => v,
                None => {
                    let t = load_arg_text(args, "text_b", "path_b")?;
                    parse_openfoam_postprocessing_last(&t, col).unwrap_or(f64::NAN)
                }
            };
            let tol = args.get_f64("max_rel_err").unwrap_or(1.0e-3);
            let la = args.get_str("label_a").unwrap_or("solver_a");
            let lb = args.get_str("label_b").unwrap_or("solver_b");
            let payload = format!("a={}:{};b={}:{};tol={}", la, val_a, lb, val_b, tol);
            Ok(build_cross_verify_receipt(val_a, val_b, tol, la, lb, payload.as_bytes()).to_json())
        }
        "verify_cfd" => {
            let mesh_text = load_arg_text(args, "text", "path").ok();
            let solver_text = load_arg_text(args, "solver_text", "solver_path").ok();
            if mesh_text.is_none() && solver_text.is_none() {
                return Err("Missing 'text'/'path' or 'solver_text'/'solver_path' argument.".to_string());
            }
            let residual = args.get_f64("residual").unwrap_or(1.0e-5);
            let mut cfg = CfdContractConfig::default();
            if let Some(v) = args.get_f64("max_non_orthogonality_deg") {
                cfg.max_non_orthogonality_deg = v;
            }
            if let Some(v) = args.get_f64("max_courant") {
                cfg.max_courant_number = v;
            }
            if let Some(v) = args.get_f64("max_residual") {
                cfg.max_final_residual = v;
            }
            if solver_text.is_some() {
                cfg.require_solver_end = args.get_bool("require_solver_end").unwrap_or(true);
            }
            let inlet_flux_text = load_arg_text(args, "inlet_flux_text", "inlet_flux_path").ok();
            let outlet_flux_text = load_arg_text(args, "outlet_flux_text", "outlet_flux_path").ok();
            if let (Some(it), Some(ot)) = (inlet_flux_text.as_deref(), outlet_flux_text.as_deref()) {
                let col_idx = args.get_usize("col").unwrap_or(1);
                Ok(verify_cfd_flux_native(it, ot, col_idx, solver_text.as_deref(), cfg).to_json())
            } else {
                let mut inp = CfdVerifier::input_from_logs(
                    mesh_text.as_deref(),
                    solver_text.as_deref(),
                    residual,
                );
                if mesh_text.is_some() {
                    let (no, sk, ar, nv) = parse_openfoam_checkmesh(mesh_text.as_deref().unwrap());
                    inp.max_non_orthogonality_deg = no;
                    inp.max_skewness = sk;
                    inp.max_aspect_ratio = ar;
                    inp.negative_volume_cells = nv;
                }
                inp.mass_flow_in = args.get_f64("mass_flow_in");
                inp.mass_flow_out = args.get_f64("mass_flow_out");
                inp.three_grid_gci = match (
                    args.get_f64("gci_f3"),
                    args.get_f64("gci_f2"),
                    args.get_f64("gci_f1"),
                    args.get_f64("gci_r"),
                ) {
                    (Some(coarse), Some(medium), Some(fine), Some(refinement_ratio_r)) => {
                        Some(ThreeGridGci {
                            coarse,
                            medium,
                            fine,
                            refinement_ratio_r,
                        })
                    }
                    _ => None,
                };
                Ok(CfdVerifier::new(cfg).verify(&inp).to_json())
            }
        }
        "verify_ml_parity" => {
            let artifact = args.get_f64("artifact_metric").unwrap_or(0.0);
            let table = args.get_f64("table_metric").unwrap_or(artifact);
            let prose = args.get_f64("prose_metric").unwrap_or(artifact);
            let payload = args.get_str("payload").unwrap_or_default().as_bytes().to_vec();
            let declared = args.get_str("declared_sha256").map(str::to_string);
            let train_groups = args
                .get_string_array("train_groups")
                .unwrap_or_else(|| vec!["train".into()]);
            let val_groups = args
                .get_string_array("val_groups")
                .unwrap_or_else(|| vec!["val".into()]);
            let predictions = args
                .get_f64_array("predictions")
                .unwrap_or_else(|| vec![artifact]);
            Ok(MlParityVerifier::default()
                .verify(&MlParityInput {
                    train_groups,
                    val_groups,
                    predictions,
                    artifact_metric: artifact,
                    table_metric: table,
                    prose_metric: prose,
                    artifact_payload: payload,
                    declared_sha256: declared,
                })
                .to_json())
        }
        other => Err(format!("Unknown tool: {}", other)),
    }
}

/// Zero-dependency RFC 8259 JSON-RPC 2.0 MCP stdio server exposing all 6 `sciverify` verifiers.
pub fn handle_mcp_request(trimmed: &str) -> String {
    let root = match parse_json(trimmed) {
        Ok(v) => v,
        Err(msg) => {
            return format!(
                "{{\"jsonrpc\":\"2.0\",\"id\":null,\"error\":{{\"code\":-32700,\"message\":\"Parse error: {}\"}}}}",
                json_escape(&msg)
            );
        }
    };
    let id = format_json_id(root.get("id"));
    let method = root.get_str("method").unwrap_or_default();
    if method == "initialize" {
        format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{{\"protocolVersion\":\"2024-11-05\",\"capabilities\":{{\"tools\":{{}}}},\"serverInfo\":{{\"name\":\"sciverify-mcp\",\"version\":\"0.4.2\"}}}}}}",
            id
        )
    } else if method == "tools/list" {
        format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{{\"tools\":[\
{{\"name\":\"verify_dft\",\"description\":\"Sub-millisecond Quantum ESPRESSO pw.x multi-step SCF/force/stress contract gate\",\"inputSchema\":{{\"type\":\"object\",\"properties\":{{\"path\":{{\"type\":\"string\"}},\"text\":{{\"type\":\"string\"}},\"max_force\":{{\"type\":\"number\"}},\"max_scf_accuracy\":{{\"type\":\"number\"}},\"max_stress_kbar\":{{\"type\":\"number\"}},\"require_bfgs_converged\":{{\"type\":\"boolean\"}}}}}}}},\
{{\"name\":\"verify_vasp\",\"description\":\"Sub-millisecond VASP OUTCAR per-step EDIFF/force/termination contract gate\",\"inputSchema\":{{\"type\":\"object\",\"properties\":{{\"path\":{{\"type\":\"string\"}},\"text\":{{\"type\":\"string\"}},\"max_force\":{{\"type\":\"number\"}},\"require_ionic_convergence\":{{\"type\":\"boolean\"}}}}}}}},\
{{\"name\":\"verify_orca\",\"description\":\"Sub-millisecond ORCA SCF/optimization/ground-state & TS frequency contract gate\",\"inputSchema\":{{\"type\":\"object\",\"properties\":{{\"path\":{{\"type\":\"string\"}},\"text\":{{\"type\":\"string\"}},\"expected_imaginary_modes\":{{\"type\":\"integer\"}},\"auto_detect_ts\":{{\"type\":\"boolean\"}}}}}}}},\
{{\"name\":\"verify_lammps\",\"description\":\"Sub-millisecond LAMMPS multi-block, ensemble-, and regime-aware MD contract gate\",\"inputSchema\":{{\"type\":\"object\",\"properties\":{{\"path\":{{\"type\":\"string\"}},\"text\":{{\"type\":\"string\"}},\"ensemble\":{{\"type\":\"string\"}},\"regime\":{{\"type\":\"string\"}},\"max_rel_energy_drift\":{{\"type\":\"number\"}},\"max_temp_k\":{{\"type\":\"number\"}}}}}}}},\
{{\"name\":\"verify_cfd\",\"description\":\"Sub-millisecond OpenFOAM checkMesh/solver-log/Courant/continuity/signed-patch-flux/Roache-GCI contract gate\",\"inputSchema\":{{\"type\":\"object\",\"properties\":{{\"path\":{{\"type\":\"string\"}},\"text\":{{\"type\":\"string\"}},\"solver_path\":{{\"type\":\"string\"}},\"solver_text\":{{\"type\":\"string\"}},\"inlet_flux_path\":{{\"type\":\"string\"}},\"outlet_flux_path\":{{\"type\":\"string\"}},\"inlet_flux_text\":{{\"type\":\"string\"}},\"outlet_flux_text\":{{\"type\":\"string\"}},\"col\":{{\"type\":\"integer\"}},\"residual\":{{\"type\":\"number\"}},\"max_non_orthogonality_deg\":{{\"type\":\"number\"}},\"max_courant\":{{\"type\":\"number\"}},\"max_residual\":{{\"type\":\"number\"}},\"mass_flow_in\":{{\"type\":\"number\"}},\"mass_flow_out\":{{\"type\":\"number\"}},\"gci_f3\":{{\"type\":\"number\"}},\"gci_f2\":{{\"type\":\"number\"}},\"gci_f1\":{{\"type\":\"number\"}},\"gci_r\":{{\"type\":\"number\"}}}}}}}},\
{{\"name\":\"verify_cfd_gci_native\",\"description\":\"Native disk-parsed OpenFOAM postProcessing 3-grid Roache GCI & patch-flux verifier (zero caller-supplied floats)\",\"inputSchema\":{{\"type\":\"object\",\"properties\":{{\"coarse_path\":{{\"type\":\"string\"}},\"medium_path\":{{\"type\":\"string\"}},\"fine_path\":{{\"type\":\"string\"}},\"r\":{{\"type\":\"number\"}},\"col\":{{\"type\":\"integer\"}},\"solver_path\":{{\"type\":\"string\"}},\"inlet_path\":{{\"type\":\"string\"}},\"outlet_path\":{{\"type\":\"string\"}}}}}}}},\
{{\"name\":\"cross_verify_codes\",\"description\":\"Floating-point cross-verification reporting relative error and matching significant digits\",\"inputSchema\":{{\"type\":\"object\",\"properties\":{{\"value_a\":{{\"type\":\"number\"}},\"value_b\":{{\"type\":\"number\"}},\"path_a\":{{\"type\":\"string\"}},\"path_b\":{{\"type\":\"string\"}},\"col\":{{\"type\":\"integer\"}},\"max_rel_err\":{{\"type\":\"number\"}},\"label_a\":{{\"type\":\"string\"}},\"label_b\":{{\"type\":\"string\"}}}}}}}},\
{{\"name\":\"verify_ml_parity\",\"description\":\"Sub-millisecond group-leakage, NaN/Inf, 3-way numeric parity, and SHA-256 contract gate\",\"inputSchema\":{{\"type\":\"object\",\"properties\":{{\"train_groups\":{{\"type\":\"array\",\"items\":{{\"type\":\"string\"}}}},\"val_groups\":{{\"type\":\"array\",\"items\":{{\"type\":\"string\"}}}},\"predictions\":{{\"type\":\"array\",\"items\":{{\"type\":\"number\"}}}},\"artifact_metric\":{{\"type\":\"number\"}},\"table_metric\":{{\"type\":\"number\"}},\"prose_metric\":{{\"type\":\"number\"}},\"payload\":{{\"type\":\"string\"}},\"declared_sha256\":{{\"type\":\"string\"}}}}}}}}\
]}}}}",
            id
        )
    } else if method == "tools/call" {
        let params = root.get("params");
        let tool_name = params.and_then(|p| p.get_str("name")).unwrap_or_default();
        let empty_args = JsonValue::Object(Vec::new());
        let args = params
            .and_then(|p| p.get("arguments"))
            .unwrap_or(&empty_args);
        match dispatch_mcp_tool(tool_name, args) {
            Ok(receipt_json) => format!(
                "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{{\"content\":[{{\"type\":\"text\",\"text\":\"{}\"}}],\"isError\":false}}}}",
                id,
                json_escape(&receipt_json)
            ),
            Err(msg) => format!(
                "{{\"jsonrpc\":\"2.0\",\"id\":{},\"error\":{{\"code\":-32602,\"message\":\"{}\"}}}}",
                id,
                json_escape(&msg)
            ),
        }
    } else {
        format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":{},\"error\":{{\"code\":-32601,\"message\":\"Method not found: {}\"}}}}",
            id,
            json_escape(method)
        )
    }
}

fn cmd_mcp_stdio() -> i32 {
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    for line_res in stdin.lock().lines() {
        let line = match line_res {
            Ok(l) => l,
            Err(_) => break,
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let resp = handle_mcp_request(trimmed);
        if writeln!(stdout, "{}", resp).is_err() || stdout.flush().is_err() {
            break;
        }
    }
    0
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        process::exit(2);
    }
    let rocrate = args.iter().any(|a| a == "--rocrate");
    let code = match args[1].as_str() {
        "dft" if args.len() >= 3 => cmd_dft(&args[2], &args, rocrate),
        "vasp" if args.len() >= 3 => cmd_vasp(&args[2], &args, rocrate),
        "orca" if args.len() >= 3 => cmd_orca(&args[2], &args, rocrate),
        "lammps" if args.len() >= 3 => cmd_lammps(&args[2], &args, rocrate),
        "cfd-mesh" if args.len() >= 3 => cmd_cfd_mesh(&args[2], &args, rocrate),
        "cfd-solver" if args.len() >= 3 => cmd_cfd_solver(&args[2], &args, rocrate),
        "cfd-flux-native" if args.len() >= 4 => cmd_cfd_flux_native(&args[2], &args[3], &args, rocrate),
        "cfd-gci-native" if args.len() >= 5 => cmd_cfd_gci_native(&args[2], &args[3], &args[4], &args, rocrate),
        "cross-verify" if args.len() >= 4 => cmd_cross_verify(&args[2], &args[3], &args, rocrate),
        "audit-dir" if args.len() >= 4 => cmd_audit_dir(&args[2], &args[3], &args),
        "self-bench" => cmd_self_bench(),
        "bench-300" => cmd_bench_300(),
        "mcp-stdio" => cmd_mcp_stdio(),
        _ => {
            print_usage();
            2
        }
    };
    process::exit(code);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcp_stdio_initialize_list_and_scoped_tool_call() {
        let init_resp = handle_mcp_request(r#"{"jsonrpc":"2.0","id":7,"method":"initialize"}"#);
        assert!(init_resp.contains("\"id\":7"));
        assert!(init_resp.contains("0.4.2"));

        let list_resp = handle_mcp_request(r#"{"jsonrpc":"2.0","id":8,"method":"tools/list"}"#);
        assert!(list_resp.contains("expected_imaginary_modes"));
        assert!(list_resp.contains("solver_path"));

        // Verify strict params.arguments scoping with outer decoy "text" and \uXXXX escape
        let call_pass = handle_mcp_request(
            r#"{"jsonrpc":"2.0","id":9,"text":"NaN OUTER DECOY","method":"tools/call","params":{"name":"verify_dft","arguments":{"text":"Program PWSCF v.7.6\nconvergence has been achieved in 12 iterations\nestimated scf accuracy < 1.0E-08 Ry\n! total energy = -100.5 Ry\nTotal force = 0.0010 Ry/au\n\u004AOB DONE.\n"}}}"#,
        );
        assert!(call_pass.contains("\"id\":9"));
        assert!(call_pass.contains("\\\"passed\\\":true"));
        assert!(call_pass.contains("\\\"reward\\\":1.0"));
    }

    #[test]
    fn mcp_stdio_orca_ts_and_openfoam_solver_and_ml() {
        let orca_ts = handle_mcp_request(
            r#"{"jsonrpc":"2.0","id":14,"method":"tools/call","params":{"name":"verify_orca","arguments":{"text":"SCF CONVERGED AFTER 9 CYCLES\nFINAL SINGLE POINT ENERGY -76.2\nVIBRATIONAL FREQUENCIES\n 6: -280.4 cm**-1\n 7: 410.2 cm**-1\nORCA TERMINATED NORMALLY\n","expected_imaginary_modes":1}}}"#,
        );
        assert!(orca_ts.contains("\\\"passed\\\":true"));

        let cfd_solver_fail = handle_mcp_request(
            r#"{"jsonrpc":"2.0","id":15,"method":"tools/call","params":{"name":"verify_cfd","arguments":{"solver_text":"Time = 0.1\nCourant Number mean: 0.4 max: 3.1\nSolving for p, Initial residual = 0.1, Final residual = 2.0e-02, No Iterations 100\ntime step continuity errors : sum local = 0.01, global = 0.005, cumulative = 0.02\nEnd\n"}}}"#,
        );
        assert!(cfd_solver_fail.contains("\\\"passed\\\":false"));
        assert!(cfd_solver_fail.contains("CFD_COURANT_EXCEEDED"));
        assert!(cfd_solver_fail.contains("CFD_RESIDUAL_UNCONVERGED"));
        assert!(cfd_solver_fail.contains("CFD_CONTINUITY_ERROR_EXCEEDED"));

        let ml_leak = handle_mcp_request(
            r#"{"jsonrpc":"2.0","id":16,"method":"tools/call","params":{"name":"verify_ml_parity","arguments":{"train_groups":["g1","g2"],"val_groups":["g2","g3"],"predictions":[0.95,"NaN"],"artifact_metric":0.95,"table_metric":0.95,"prose_metric":0.95}}}"#,
        );
        assert!(ml_leak.contains("\\\"passed\\\":false"));
        assert!(ml_leak.contains("ML_GROUP_FOLD_LEAKAGE"));
        assert!(ml_leak.contains("ML_NON_FINITE_PREDICTIONS"));
    }

    #[test]
    fn audit_dir_multithreaded_matches_single_threaded() {
        let tmp = env::temp_dir().join(format!("sciverify_mt_test_{}", process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let ok_log = "Program PWSCF v.7.6\nconvergence has been achieved in 10 iterations\nestimated scf accuracy < 1.0E-08 Ry\n! total energy = -15.65 Ry\nJOB DONE.\n";
        let bad_log = "Program PWSCF v.7.6\nconvergence NOT achieved after 100 iterations: stopping\nJOB DONE.\n";
        for i in 0..8 {
            let p = tmp.join(format!("case_{:02}.out", i));
            fs::write(&p, if i % 2 == 0 { ok_log } else { bad_log }).unwrap();
        }
        let s1 = run_audit_dir_internal("dft", tmp.to_str().unwrap(), 1, LammpsRegime::Classical).unwrap();
        let s4 = run_audit_dir_internal("dft", tmp.to_str().unwrap(), 4, LammpsRegime::Classical).unwrap();
        assert!(s1.contains("\"count\":8,\"total_bytes\":"));
        assert!(s1.contains("\"passed\":4,\"failed\":4,\"silent_clean_banner_fails\":4"));
        assert!(s4.contains("\"threads\":4,\"count\":8"));
        assert!(s4.contains("\"passed\":4,\"failed\":4,\"silent_clean_banner_fails\":4"));
        // Verify deterministic ordering of item filenames
        let pos0 = s4.find("case_00.out").unwrap();
        let pos7 = s4.find("case_07.out").unwrap();
        assert!(pos0 < pos7);
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn mcp_stdio_v040_native_gci_and_cross_verify() {
        let gci_resp = handle_mcp_request(
            r##"{"jsonrpc":"2.0","id":21,"method":"tools/call","params":{"name":"verify_cfd_gci_native","arguments":{"coarse_text":"# t q\n0.5 0.18212041\n","medium_text":"# t q\n0.5 0.18659118\n","fine_text":"# t q\n0.5 0.18807931\n","r":2.0}}}"##,
        );
        assert!(gci_resp.contains("\\\"passed\\\":true"), "got: {}", gci_resp);
        assert!(gci_resp.contains("roache_gci_fine_pct"));

        let xv_ok = handle_mcp_request(
            r#"{"jsonrpc":"2.0","id":22,"method":"tools/call","params":{"name":"cross_verify_codes","arguments":{"value_a":0.18807931,"value_b":0.18808120,"max_rel_err":1e-4,"label_a":"icoFoam","label_b":"simpleFoam"}}}"#,
        );
        assert!(xv_ok.contains("\\\"passed\\\":true"), "got: {}", xv_ok);
        assert!(xv_ok.contains("matching_significant_digits"));
    }
}
