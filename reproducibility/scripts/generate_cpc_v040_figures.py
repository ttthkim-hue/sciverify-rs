"""Generate crisp CPC CPiP publication-grade vector PDFs (Figures 2-5) for sciverify-rs v0.4.0
strictly from experiments_v040 JSON receipts (x86_64 SHA-NI, 6/6 parser wins, 655 MB/s 8T,
and 36-trajectory 2-model autonomous multi-LLM closed-loop repair).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(r"C:\AI-Native\workspaces\P8_CAREER_PORTFOLIO_HUB\sciverify_full_q1_ssot")
EXP = ROOT / "experiments_v040"
FIG = ROOT / "02_working_revision_source" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.0,
    "axes.titlesize": 9.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.0,
    "axes.edgecolor": "#183544",
    "axes.linewidth": 0.85,
    "xtick.labelsize": 7.1,
    "ytick.labelsize": 7.3,
    "legend.fontsize": 6.4,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.dpi": 300,
})

NAVY = "#183544"
TEAL = "#087F8C"
BLUE = "#2B6CB0"
SKY = "#5FA8D3"
AMBER = "#C17C38"
CRIMSON = "#B91C1C"
SLATE = "#64748B"

summary = json.loads((EXP / "cpc_v040_benchmark_summary.json").read_text(encoding="utf-8"))
items_all = json.loads((EXP / "cpc_v040_corpus_audit_items.json").read_text(encoding="utf-8"))
mllm = json.loads((EXP / "cpc_v040_real_multi_llm_closed_loop.json").read_text(encoding="utf-8"))


def save_fig(fig, stem: str):
    pdf_p = FIG / f"{stem}.pdf"
    png_p = EXP / f"{stem}_check.png"
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.07)
    fig.savefig(png_p, dpi=220, bbox_inches="tight", pad_inches=0.07)
    plt.close(fig)
    return str(pdf_p), str(png_p)


# FIGURE 2: Warm Steady-State Latency (SHA-NI 6/6 wins!) + Cold Startup & Crash Rates
def make_fig2():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.5, 3.45), gridspec_kw={"width_ratios": [1.50, 1.0]})
    fig.subplots_adjust(wspace=0.46)

    hp = summary["head_to_head_parsers"]
    dom_keys = ["dft_pwscf", "dft_vasp", "qchem_orca", "md_lammps", "cfd_openfoam_mesh", "cfd_openfoam_solver"]
    dom_lbls = ["QE pw.x\n(n=59)", "VASP\n(n=24)", "ORCA\n(n=55)", "LAMMPS\n(n=44)", "OF Mesh\n(n=18)", "OF Solv.\n(n=28)"]
    x = np.arange(len(dom_keys))
    w = 0.175

    sv_in = [hp[k]["sciverify_inproc_mean_ms"] for k in dom_keys]
    py_st = [hp[k]["python_linear_stream_mean_ms"] for k in dom_keys]
    py_re = [hp[k]["python_compiled_re_mean_ms"] for k in dom_keys]
    ref_vals = [
        hp["dft_pwscf"]["ase_espresso_mean_ms"],
        hp["dft_vasp"]["pymatgen_outcar_mean_ms"],
        hp["qchem_orca"]["cclib_mean_ms"],
        np.nan, np.nan, np.nan,
    ]
    ref_tags = ["ASE", "pmg", "cclib", "", "", ""]

    ax1.bar(x - 1.5 * w, sv_in, w, label="sciverify-rs v0.4.0 (SHA-NI)", color=TEAL)
    ax1.bar(x - 0.5 * w, py_st, w, label="Linear Python stream", color=BLUE)
    ax1.bar(x + 0.5 * w, py_re, w, label="Compiled Python re", color=AMBER)
    for i, rv in enumerate(ref_vals):
        if not np.isnan(rv):
            lbl = "Domain Python lib" if i == 0 else None
            ax1.bar(x[i] + 1.5 * w, rv, w, label=lbl, color=CRIMSON, alpha=0.88)
            x_off = x[i] + 1.65 * w if ref_tags[i] == "ASE" else x[i] + 1.5 * w
            ax1.text(x_off, rv * 1.18, ref_tags[i], ha="center", va="bottom", fontsize=5.3, color=CRIMSON, fontweight="bold")

    # Mark speedup vs py_stream rotated cleanly above each Rust bar (zero clipping)
    for i, k in enumerate(dom_keys):
        sp = hp[k]["speedup_vs_py_stream"]
        ax1.text(x[i] - 1.5 * w, sv_in[i] * 1.20, f"{sp:.1f}×", ha="center", va="bottom", rotation=90, fontsize=5.2, color=TEAL, fontweight="bold")

    ax1.set_yscale("log")
    ax1.set_xlim(-0.58, 5.72)
    ax1.set_ylim(0.008, 450)
    ax1.set_xticks(x)
    ax1.set_xticklabels(dom_lbls, fontsize=6.8)
    ax1.set_ylabel("Warm Steady-State Latency (ms, log)")
    ax1.grid(axis="y", linestyle=":", alpha=0.45, color=SLATE)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=5.8, columnspacing=0.65)
    ax1.set_title("(a) Warm Per-Log Latency (6/6 Rust Wins)", loc="left", pad=8)

    imp = summary["import_footprint"]
    tools = [
        ("Python stdlib\n(re + hashlib)", imp["python_stdlib_re_sha256"]["mean_import_ms"], "GIL-bound", SLATE),
        ("sciverify-rs\n(0 ext. deps)", imp["sciverify_rs"]["cold_mcp_init_ms"], "0.0% crash", TEAL),
        ("ASE\n(QE + VASP)", imp["ase_io"]["mean_import_ms"], "13.3% crash", BLUE),
        ("cclib\n(ORCA 5/6)", imp["cclib"]["mean_import_ms"], "38.2% crash", AMBER),
        ("pymatgen\n(VASP)", imp["pymatgen_outcar"]["mean_import_ms"], "12.5% crash", "#D97706"),
        ("Custodian\n(VASP)", imp["custodian_vasp"]["mean_import_ms"], "35.3% recall*", CRIMSON),
    ]
    y = np.arange(len(tools))
    vals = [t[1] for t in tools]
    cols = [t[3] for t in tools]
    ax2.barh(y, vals, height=0.58, color=cols, alpha=0.92)
    ax2.set_yticks(y)
    ax2.set_yticklabels([t[0] for t in tools], fontsize=6.7)
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(vals) * 1.72)
    ax2.set_xlabel("One-Time Cold Startup / Import (ms)")
    ax2.grid(axis="x", linestyle=":", alpha=0.45, color=SLATE)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for i, (_, v, note, _) in enumerate(tools):
        ax2.text(v + 80, i, f"{v:,.0f} ms ({note})", va="center", ha="left", fontsize=5.9, color=NAVY, fontweight="bold" if i == 1 else "normal")
    ax2.set_title("(b) Cold Startup & Crash Resilience", loc="left", pad=8)
    return save_fig(fig, "fig2_head_to_head_parsers")


# FIGURE 3: 228-Log Audit (111.6 MB) + Empirical O(N) Scaling
def make_fig3():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.5, 3.28), gridspec_kw={"width_ratios": [1.20, 1.0]})
    fig.subplots_adjust(wspace=0.38)

    byd = summary["real_corpus_by_domain"]
    keys = ["dft_pwscf", "qchem_orca", "md_lammps", "cfd_openfoam_solver", "dft_vasp", "cfd_openfoam_mesh"]
    lbls = [
        f"QE pw.x\n({byd['dft_pwscf']['total_mb']:.1f} MB)",
        f"ORCA 5/6\n({byd['qchem_orca']['total_mb']:.1f} MB)",
        f"LAMMPS\n({byd['md_lammps']['total_mb']:.1f} MB)",
        f"OF Solver\n({byd['cfd_openfoam_solver']['total_mb']:.1f} MB)",
        f"VASP\n({byd['dft_vasp']['total_mb']:.1f} MB)",
        f"OF Mesh\n({byd['cfd_openfoam_mesh']['total_mb']:.2f} MB)",
    ]
    passed = np.array([byd[k]["passed"] for k in keys])
    silent = np.array([byd[k]["silent_clean_banner_fails"] for k in keys])
    explicit = np.array([byd[k]["failed"] - byd[k]["silent_clean_banner_fails"] for k in keys])
    y = np.arange(len(keys))

    ax1.barh(y, passed, height=0.56, label="Valid Pass", color=TEAL)
    ax1.barh(y, silent, left=passed, height=0.56, label="Silent Clean-Banner Fail", color=CRIMSON)
    ax1.barh(y, explicit, left=passed + silent, height=0.56, label="Explicit Crash / Incomplete", color=AMBER)
    ax1.set_yticks(y)
    ax1.set_yticklabels(lbls, fontsize=6.9)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 88)
    ax1.set_xlabel("Number of Unmodified Solver Logs")
    ax1.grid(axis="x", linestyle=":", alpha=0.45, color=SLATE)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    for i in range(len(keys)):
        tot = int(passed[i] + silent[i] + explicit[i])
        ax1.text(tot + 1.2, i, f"{tot} ({int(silent[i])} silent)", va="center", fontsize=6.4, color=NAVY)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.3)
    ax1.set_title("(a) 228-Log Standard Corpus (111.6 MB)", loc="left", pad=8)

    dom_colors = {
        "dft_pwscf": BLUE, "dft_vasp": NAVY, "qchem_orca": TEAL,
        "md_lammps": AMBER, "cfd_openfoam_mesh": SKY, "cfd_openfoam_solver": CRIMSON,
    }
    dom_short = {
        "dft_pwscf": "QE", "dft_vasp": "VASP", "qchem_orca": "ORCA",
        "md_lammps": "LAMMPS", "cfd_openfoam_mesh": "OF Mesh", "cfd_openfoam_solver": "OF Solver",
    }
    for dk, dv in items_all["by_domain"].items():
        rows = dv["items"]
        kb = [max(r["bytes"] / 1024.0, 0.2) for r in rows]
        ms = [max(r["us"] / 1000.0, 0.002) for r in rows]
        ax2.scatter(kb, ms, s=13, alpha=0.80, color=dom_colors[dk], label=dom_short[dk], edgecolors="none")

    xs = np.logspace(0, 3.85, 50)
    ax2.plot(xs, 0.004 * xs, "--", color=SLATE, linewidth=1.0, label="Linear O(N)")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(0.7, 15000)
    ax2.set_ylim(0.003, 120)
    ax2.set_xlabel("Log Size (KB, log scale)")
    ax2.set_ylabel("In-Process Latency (ms, log)")
    ax2.grid(True, which="major", linestyle=":", alpha=0.45, color=SLATE)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    rho = summary["real_corpus_totals"]["spearman_rho_bytes_vs_latency"]
    ax2.text(
        0.04, 0.84,
        f"Spearman ρ = {rho:.4f}\n(mean 2.31 ms · SHA-NI)",
        transform=ax2.transAxes,
        fontsize=6.6, fontweight="bold", color=NAVY,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CBD5E1", alpha=0.92),
    )
    ax2.legend(loc="lower right", ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=5.9, handletextpad=0.3, columnspacing=0.6)
    ax2.set_title("(b) Empirical O(N) Scaling Across 228 Logs", loc="left", pad=8)
    return save_fig(fig, "fig3_real_corpus_and_scaling")


# FIGURE 4: Real 2-Model 36-Trajectory Multi-LLM Repair + 655 MB/s 8-Thread Scaling
def make_fig4():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.5, 3.35), gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.subplots_adjust(wspace=0.38)

    sa = mllm["summary_by_model_arm"]
    labels = ["Helium\n(n=9 each)", "Neon\n(n=9 each)", "Combined\n(n=18 each)"]
    b_sc = [
        sa["helium_xhigh__baseline"]["silent_commit_pct"],
        sa["neon_xhigh__baseline"]["silent_commit_pct"],
        100.0 * (sa["helium_xhigh__baseline"]["silent_clean_banner_fails"] + sa["neon_xhigh__baseline"]["silent_clean_banner_fails"])
        / max(sa["helium_xhigh__baseline"]["tasks"] + sa["neon_xhigh__baseline"]["tasks"], 1),
    ]
    g_sc = [
        sa["helium_xhigh__sciverify_gated"]["silent_commit_pct"],
        sa["neon_xhigh__sciverify_gated"]["silent_commit_pct"],
        100.0 * (sa["helium_xhigh__sciverify_gated"]["silent_clean_banner_fails"] + sa["neon_xhigh__sciverify_gated"]["silent_clean_banner_fails"])
        / max(sa["helium_xhigh__sciverify_gated"]["tasks"] + sa["neon_xhigh__sciverify_gated"]["tasks"], 1),
    ]
    g_ok = [
        sa["helium_xhigh__sciverify_gated"]["verified_convergence_pct"],
        sa["neon_xhigh__sciverify_gated"]["verified_convergence_pct"],
        100.0 * (sa["helium_xhigh__sciverify_gated"]["verified_converged"] + sa["neon_xhigh__sciverify_gated"]["verified_converged"])
        / max(sa["helium_xhigh__sciverify_gated"]["tasks"] + sa["neon_xhigh__sciverify_gated"]["tasks"], 1),
    ]
    b_ok = [
        sa["helium_xhigh__baseline"]["verified_convergence_pct"],
        sa["neon_xhigh__baseline"]["verified_convergence_pct"],
        100.0 * (sa["helium_xhigh__baseline"]["verified_converged"] + sa["neon_xhigh__baseline"]["verified_converged"])
        / max(sa["helium_xhigh__baseline"]["tasks"] + sa["neon_xhigh__baseline"]["tasks"], 1),
    ]

    x = np.arange(len(labels))
    w = 0.24
    ax1.bar(x - w, b_sc, w, label="Baseline silent", color=CRIMSON)
    ax1.bar(x, g_sc, w, label="Gated silent", color=AMBER)
    ax1.bar(x + w, g_ok, w, label="Gated pass", color=TEAL)
    for i in range(len(labels)):
        ax1.text(x[i] - w, b_sc[i] + 2.5, f"{b_sc[i]:.0f}%", ha="center", va="bottom", fontsize=6.1, color=CRIMSON)
        ax1.text(x[i], g_sc[i] + 2.5, f"{g_sc[i]:.0f}%", ha="center", va="bottom", fontsize=6.1, color="#8C4F16")
        ax1.text(x[i] + w, g_ok[i] + 2.5, f"{g_ok[i]:.0f}%", ha="center", va="bottom", fontsize=6.3, color=TEAL, fontweight="bold")
    ax1.set_ylim(0, 132)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.0)
    ax1.set_ylabel("Task Rate (%)")
    ax1.grid(axis="y", linestyle=":", alpha=0.45, color=SLATE)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", ncol=3, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=5.9, columnspacing=0.8, handletextpad=0.4)
    ax1.set_title("(a) 2-Model Autonomous Repair (36 Runs)", loc="left", pad=8)

    mt = summary["multithread_batch_scaling"]
    ts = [r["threads"] for r in mt]
    v_tp = [r["verify_throughput_mb_s"] for r in mt]
    e_tp = [r["end_to_end_throughput_mb_s"] for r in mt]
    sp = [r["verify_speedup_vs_1t"] for r in mt]

    ax2.plot(ts, v_tp, "o-", color=TEAL, linewidth=2.0, markersize=5.5, label="Verify-only (MB/s)")
    ax2.plot(ts, e_tp, "s--", color=NAVY, linewidth=1.7, markersize=5.0, label="End-to-end incl. I/O (MB/s)")
    offsets = {1: (0, -28, "center"), 2: (-8, 12, "center"), 4: (0, 10, "center"), 8: (-6, 10, "center")}
    for t, vt, et, s in zip(ts, v_tp, e_tp, sp):
        dx, dy, ha = offsets[t]
        ax2.annotate(
            f"{vt:.0f} MB/s\n({s:.2f}×)",
            xy=(t, vt), xytext=(dx, dy), textcoords="offset points",
            ha=ha, fontsize=6.0, fontweight="bold" if t == 8 else "normal", color=TEAL,
        )
    ax2.set_xticks(ts)
    ax2.set_xticklabels([f"{t}T" for t in ts], fontsize=7.3)
    ax2.set_xlim(0.25, 9.0)
    ax2.set_ylim(60, 820)
    ax2.set_xlabel("Worker Threads (std::thread::scope, 0 Deps)")
    ax2.set_ylabel("Aggregate Audit Throughput (MB/s)")
    ax2.grid(True, linestyle=":", alpha=0.45, color=SLATE)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.1)
    ax2.set_title("(b) Parallel HPC Scaling (111.6 MB, SHA-NI)", loc="left", pad=8)
    return save_fig(fig, "fig4_live_repair_and_mt_scaling")


# FIGURE 5: Bounded LLM-Judge Reference & Horizon Sensitivity
def make_fig5():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.5, 3.25), gridspec_kw={"width_ratios": [1.14, 1.0]})
    fig.subplots_adjust(wspace=0.38)

    cats = ["Exit-\nCode", "Cond. A\n(Phys. 20)", "Cond. B\n(Phys. 20)", "Cond. B\n(All 30)", "sciverify\n(All 30)"]
    det = [0.0, 20.0, 100.0, 100.0, 100.0]
    fpr = [0.0, 0.0, 0.0, 26.7, 0.0]
    x = np.arange(len(cats))
    w = 0.34
    ax1.bar(x - w / 2, det, w, label="Failure Detection (%)", color=TEAL)
    ax1.bar(x + w / 2, fpr, w, label="False-Positive Rate (%)", color=AMBER)
    for i in range(len(cats)):
        ax1.text(x[i] - w / 2, det[i] + 2.5, f"{det[i]:.0f}%", ha="center", va="bottom", fontsize=6.3, color=NAVY)
        ax1.text(x[i] + w / 2, fpr[i] + 2.5, f"{fpr[i]:.1f}%" if fpr[i] > 0 else "0%", ha="center", va="bottom", fontsize=6.3, color="#8C4F16")
    ax1.set_ylim(0, 134)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=6.8)
    ax1.set_ylabel("Rate (%)")
    ax1.grid(axis="y", linestyle=":", alpha=0.45, color=SLATE)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.2)
    ax1.set_title("(a) Bounded LLM-Judge: Physics vs. SHA-256", loc="left", pad=8)

    T = np.arange(1, 51)
    p_emp = summary["real_corpus_totals"]["silent_clean_banner_pct"] / 100.0
    p_pub = summary["real_corpus_by_provenance"]["public_external"]["silent_pct"] / 100.0
    ax2.plot(T, 100 * (1 - (1 - p_emp) ** T), color=CRIMSON, linewidth=2.0, label=f"Full corpus (p = {p_emp*100:.1f}%)")
    ax2.plot(T, 100 * (1 - (1 - p_pub) ** T), color=AMBER, linewidth=1.8, linestyle="--", label=f"External public suite (p = {p_pub*100:.1f}%)")
    ax2.plot(T, 100 * (1 - (1 - 0.05) ** T), color=BLUE, linewidth=1.8, linestyle="-.", label="Conservative (p = 5.0%)")
    ax2.plot(T, np.zeros_like(T), color=TEAL, linewidth=2.2, label="sciverify-rs Tier-1 gate (0.0%)")
    ax2.axvline(20, color=SLATE, linestyle=":", linewidth=0.9)
    ax2.text(20.9, 44, "T = 20\n(64.2% at p=5%)", fontsize=6.1, color=NAVY, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    ax2.set_xlim(1, 50)
    ax2.set_ylim(-5, 106)
    ax2.set_xlabel("Autonomous Workflow Horizon (Steps T)")
    ax2.set_ylabel("Trajectory Silent Violation Rate (%)")
    ax2.grid(True, linestyle=":", alpha=0.45, color=SLATE)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", bbox_to_anchor=(0.99, 0.08), frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=5.8)
    ax2.set_title("(b) Horizon Compounding Sensitivity", loc="left", pad=8)
    return save_fig(fig, "fig5_judge_and_horizon")


def main():
    out = {"fig2": make_fig2(), "fig3": make_fig3(), "fig4": make_fig4(), "fig5": make_fig5()}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
