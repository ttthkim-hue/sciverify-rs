"""Generate v0.4.1 Figs 2-5 updating Fig 2 (quiet cold MCP 33.7 ms) and Fig 4 (4-model 2-vendor 96-traj + HC FP)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(r"C:\AI-Native\workspaces\P8_CAREER_PORTFOLIO_HUB\sciverify_full_q1_ssot")
EXP40 = ROOT / "experiments_v040"
EXP41 = ROOT / "experiments_v041"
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

summary = json.loads((EXP40 / "cpc_v040_benchmark_summary.json").read_text(encoding="utf-8"))
items_all = json.loads((EXP40 / "cpc_v040_corpus_audit_items.json").read_text(encoding="utf-8"))
xv = json.loads((EXP41 / "cpc_v041_independent_cross_verify.json").read_text(encoding="utf-8"))
m96 = json.loads((EXP41 / "cpc_v041_multi_vendor_96traj.json").read_text(encoding="utf-8"))


def save_fig(fig, stem: str):
    pdf_p = FIG / f"{stem}.pdf"
    png_p = EXP41 / f"{stem}_check.png"
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.07)
    fig.savefig(png_p, dpi=220, bbox_inches="tight", pad_inches=0.07)
    plt.close(fig)
    return str(pdf_p), str(png_p)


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
    ref_vals = [hp["dft_pwscf"]["ase_espresso_mean_ms"], hp["dft_vasp"]["pymatgen_outcar_mean_ms"], hp["qchem_orca"]["cclib_mean_ms"], np.nan, np.nan, np.nan]
    ref_tags = ["ASE", "pmg", "cclib", "", "", ""]

    ax1.bar(x - 1.5 * w, sv_in, w, label="sciverify-rs v0.4.1 (SHA-NI)", color=TEAL)
    ax1.bar(x - 0.5 * w, py_st, w, label="Linear Python stream", color=BLUE)
    ax1.bar(x + 0.5 * w, py_re, w, label="Compiled Python re", color=AMBER)
    for i, rv in enumerate(ref_vals):
        if not np.isnan(rv):
            lbl = "Domain Python lib" if i == 0 else None
            ax1.bar(x[i] + 1.5 * w, rv, w, label=lbl, color=CRIMSON, alpha=0.88)
            x_off = x[i] + 1.65 * w if ref_tags[i] == "ASE" else x[i] + 1.5 * w
            ax1.text(x_off, rv * 1.18, ref_tags[i], ha="center", va="bottom", fontsize=5.3, color=CRIMSON, fontweight="bold")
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
    quiet_mcp = xv["quiet_cold_mcp_init"]["median_ms"]
    tools = [
        ("Python stdlib\n(re + hashlib)", imp["python_stdlib_re_sha256"]["mean_import_ms"], "GIL-bound", SLATE),
        ("sciverify-rs\n(quiet disk med.)", quiet_mcp, "0.0% crash", TEAL),
        ("ASE\n(QE + VASP)", imp["ase_io"]["mean_import_ms"], "13.3% exc.", BLUE),
        ("cclib\n(ORCA 5/6)", imp["cclib"]["mean_import_ms"], "38.2% exc./None", AMBER),
        ("pymatgen\n(VASP)", imp["pymatgen_outcar"]["mean_import_ms"], "12.5% exc.", "#D97706"),
        ("Custodian\n(VASP)", imp["custodian_vasp"]["mean_import_ms"], "35.3% recall*", CRIMSON),
    ]
    y = np.arange(len(tools))
    vals = [t[1] for t in tools]
    ax2.barh(y, vals, height=0.58, color=[t[3] for t in tools], alpha=0.92)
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
        ax2.text(v + 80, i, f"{v:,.0f} ms ({note})", va="center", ha="left", fontsize=5.8, color=NAVY, fontweight="bold" if i == 1 else "normal")
    ax2.set_title("(b) Cold Startup & Parse Resilience", loc="left", pad=8)
    return save_fig(fig, "fig2_head_to_head_parsers")


def make_fig4():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.40), gridspec_kw={"width_ratios": [1.32, 1.0]})
    fig.subplots_adjust(wspace=0.35)

    sa = m96["summary_by_model_arm"]
    order = ["qwen35_9b", "gemma4_26b", "helium_xhigh", "neon_xhigh"]
    labels = ["Qwen 3.5-9B\n(Alibaba OW)", "Gemma 4-26B\n(Google OW)", "Gemini 4\nHelium", "Gemini 4\nNeon"]
    b_sc = [sa[f"{m}__baseline"]["flawed_committed_silent_pct"] for m in order]
    g_ok = [sa[f"{m}__sciverify_gated"]["flawed_pass_pct"] for m in order]
    g_sc = [sa[f"{m}__sciverify_gated"]["flawed_committed_silent_pct"] for m in order]

    x = np.arange(len(order))
    w = 0.25
    ax1.bar(x - w, b_sc, w, label="Baseline silent fail", color=CRIMSON)
    ax1.bar(x, g_ok, w, label="Gated pass", color=TEAL)
    ax1.bar(x + w, g_sc, w, label="Gated committed", color=AMBER)

    for i in range(len(order)):
        ax1.text(x[i] - w, b_sc[i] + 2.2, f"{b_sc[i]:.0f}%", ha="center", va="bottom", fontsize=5.6, color=CRIMSON)
        ax1.text(x[i], g_ok[i] + 2.2, f"{g_ok[i]:.0f}%", ha="center", va="bottom", fontsize=5.7, color=TEAL, fontweight="bold")
        ax1.text(x[i] + w, g_sc[i] + 2.2, f"{g_sc[i]:.0f}%", ha="center", va="bottom", fontsize=5.5, color="#8C4F16")

    ax1.set_ylim(0, 134)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=6.4)
    ax1.set_ylabel("Flawed-Task Rate (%, n=9/model)")
    ax1.grid(axis="y", linestyle=":", alpha=0.45, color=SLATE)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", ncol=3, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=5.5, columnspacing=0.6, handletextpad=0.35)
    ax1.text(
        0.50, 0.855,
        "Healthy controls (n=12): 0% FP gated (vs 8.3% baseline)",
        transform=ax1.transAxes, ha="center", va="top", fontsize=5.4, color=NAVY,
        bbox=dict(boxstyle="round,pad=0.20", fc="#EEF8F9", ec="#94C5CC", lw=0.7),
    )
    ax1.set_title("(a) 2-Vendor Autonomous Repair (96 Runs)", loc="left", pad=8)

    mt = summary["multithread_batch_scaling"]
    ts = [r["threads"] for r in mt]
    v_tp = [r["verify_throughput_mb_s"] for r in mt]
    e_tp = [r["end_to_end_throughput_mb_s"] for r in mt]
    sp = [r["verify_speedup_vs_1t"] for r in mt]
    ax2.plot(ts, v_tp, "o-", color=TEAL, linewidth=2.0, markersize=5.5, label="Verify-only (MB/s)")
    ax2.plot(ts, e_tp, "s--", color=NAVY, linewidth=1.7, markersize=5.0, label="End-to-end incl. I/O (MB/s)")
    offsets = {1: (0, -28, "center"), 2: (-8, 12, "center"), 4: (0, 10, "center"), 8: (-6, 10, "center")}
    for t, vt, s in zip(ts, v_tp, sp):
        dx, dy, ha = offsets[t]
        ax2.annotate(f"{vt:.0f} MB/s\n({s:.2f}×)", xy=(t, vt), xytext=(dx, dy), textcoords="offset points",
                     ha=ha, fontsize=6.0, fontweight="bold" if t == 8 else "normal", color=TEAL)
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


def main():
    print(json.dumps({"fig2": make_fig2(), "fig4": make_fig4()}, indent=2))


if __name__ == "__main__":
    main()
