# `sciverify-rs` (v0.4.2 — Machine-Checked Soundness, Lossless Precision & Signed Flux Edition)

**Zero-Dependency, Machine-Checked (`Kani/CBMC`) Rust Physical Contract Verifier, Parallel Batch Auditor, and Persistent MCP Server for Automated Computational Physics Workflows**

- **DOI:** [`10.5281/zenodo.25510532`](https://doi.org/10.5281/zenodo.25510532) (`v0.4.2`; Concept DOI [`10.5281/zenodo.25509839`](https://doi.org/10.5281/zenodo.25509839) always resolves to latest)
- **License:** MIT (`LICENSE-MIT`)
- **Language:** Rust 2021 (`std` only, **0 external crate dependencies**) + Python 3.10+ zero-dependency adapter
- **Static Binary Size:** `619.0 KB` (`633,856 B`, Windows x86_64) / `903.5 KB` (`925,184 B`, native Linux x86_64 ELF)
- **Automated Tests & Formal Proofs:** `50` passing tests (`cargo test --workspace`) + **`13/13` machine-checked `Kani/CBMC` IEEE-754 proofs** (`cargo kani --workspace`: `sciverify-core` 6, `sciverify-dft` 3 [QE & LAMMPS pure helpers], `sciverify-cfd` 3 [incl. signed patch-flux], `sciverify-ml` 1; excluding `sciverify-cli`, VASP/ORCA/full log parsers, and `unsafe` SHA-NI intrinsics validated via scalar parity tests)
- **Hardware Hashing & MCP Surface:** Runtime-dispatched x86_64 **SHA-NI** (`sha`+`ssse3`+`sse4.1`, zero external crates, portable scalar fallback) + **8 persistent RFC 8259 JSON-RPC 2.0 MCP tools** (including native OpenFOAM `postProcessing/` GCI, standalone signed patch-flux `cfd-flux-native`, & `cross-verify`)
- **Domains (6):** Quantum ESPRESSO `pw.x`, VASP `OUTCAR`, ORCA 5/6 (ground-state & transition-state), LAMMPS (4 `--regime` profiles: `classical`, `plasma-eff`, `alchemical-fep`, `coarse-relax`; automatic `units lj` reduced-temperature ceiling `T* <= 100`), OpenFOAM (`checkMesh` + PISO/PIMPLE solver logs + native `postProcessing/` Roache 3-grid GCI & signed patch-flux conservation), and ML/triangle-closed three-way numerical parity + lightweight scalar `cross-verify`

`sciverify-rs` enforces fail-closed Tier-1 physical and numerical contracts at the solver boundary in linear $O(N)$ time, emitting structured JSON receipts anchored by zero-allocation FIPS 180-4 SHA-256 digests (`x86_64-sha-ni` or scalar), W3C RO-Crate 1.1 JSON-LD manifests (`--rocrate`), RFC 8259 JSON-RPC 2.0 Model Context Protocol (MCP) stdio responses (`initialize`, `tools/list`, `tools/call`), and exact binary rewards ($r \in \{0.0, 1.0\}$) for closed-loop solver repair and RLVR pipelines.

---

## Formal Soundness & Precision Upgrades (v0.4.0 → v0.4.2)

Formal symbolic auditing of `v0.3.1` with `Kani 0.68` (`CBMC 6.11`) exposed **10 silent IEEE-754 and contract soundness holes** (`crates/sciverify-cli/tests/soundness_v040.rs`), and `v0.4.2` closes three additional precision/soundness defects (`crates/sciverify-cli/tests/soundness_v042.rs`): (i) lossless IEEE-754 shortest round-trip JSON metric serialization (fixing `{:.6}` truncation in `format_json_f64`), (ii) signed outward-normal OpenFOAM patch-flux conservation (`|q_in + q_out| / max(|q_in|, |q_out|)` rejecting same-sign mass sources such as `(+q, +q)` with ratio `2.0`, plus standalone `cfd-flux-native`), and (iii) LAMMPS `units lj` reduced-temperature gating (`T* <= 100.0`) plus principled `energy_conservation_checked=0` exemption warnings for `alchemical-fep` and `coarse-relax` (replacing ad-hoc drift caps). All **`13/13` `Kani/CBMC` proofs** pass directly against crate code (`sciverify-core` 6, `sciverify-dft` 3, `sciverify-cfd` 3, `sciverify-ml` 1; excluding `sciverify-cli`, VASP/ORCA/full log parsers, and `unsafe` SHA-NI intrinsics verified via scalar parity tests). *(Six standalone abstract `Verus/Z3` integer/boolean models remain in `formal/sciverify_verus_contracts.rs` as unlinked specification illustrations only.)*

```bash
# Machine-checked formal verification (Linux / WSL2)
cargo kani --workspace                      # 13/13 IEEE-754 symbolic proofs (linked to crate code)
```

---

## Key Verified Benchmarks (v0.4.2, `x86_64-sha-ni`)

- **228-Log Standard Real Corpus (`111.60 MB`, 5 solvers + 6 non-classical LAMMPS probes = 234 logs, `115.52 MB`):** `0.0%` parser crashes and `0` verdict diffs vs `v0.3.1`/`v0.4.0` (`160` pass, `68` fail, `51/228 = 22.37%` silent clean-banner failures; `20/99 = 20.2%` in independent third-party public archives). Single-thread latency averages **`2.31 ms`** (`0.47 ms` median, `8.82 ms` p95; Spearman $\rho = 0.9707$, $p = 5.34 \times 10^{-142}$).
- **6/6 Head-to-Head Wins vs Zero-Regex Python Streaming:** Faster across all 6 cohorts against zero-regex `py_stream_verify` (**`1.65–4.68x`**), **`4.55–17.58x`** faster than compiled Python regular expressions, and **`2.92–37.05x`** faster than full-object Python domain libraries (`ASE`, `Custodian`, `pymatgen`, `cclib`; domain libs incur `8.5%–38.2%` parse-exception/`None` rates and `947–3,368 ms` cold imports, vs **`10.67 ms` quiet-disk median cold MCP init** [`n=25`, IQR `10.39–11.40 ms`, p95 `16.23 ms`; `452.41 ms` concurrent-disk reading in `v0.4.0`]).
- **Zero-Dependency Multi-Threaded Batch Audit (`std::thread::scope`):** Audits all `228` real logs (`111.60 MB`) in **`170.3 ms`** (`655.3 MB/s` verify, `3.27x` vs 1T `200.5 MB/s`, `40.9%` parallel efficiency; `232.0 ms` / `481.0 MB/s` end-to-end incl. disk I/O) across `8` threads.
- **3-Scale Independent Multi-Solver Cross-Verification (`cross-verify`, lossless IEEE-754 JSON):**
  - *Quantum Chemistry (ORCA 5.0 Tier-A 12-dec logs vs. PySCF 2.15.1, H₂O/STO-3G):* RHF **`10.46` digits** (`rel_err = 3.51e-11`), MP2 FC **`7.94` digits** (`1.14e-8`), CCSD FC **`8.41` digits** (`3.85e-9`), CCSD(T) FC **`8.47` digits** (`3.39e-9`, `4/4 PASS`).
  - *Atomistic MD (LAMMPS 2024 vs. direct Python LJ / ASE 3.22.1, 256-atom FCC static Step-0 energy):* unshifted vs direct Python **`14.18` digits** (`6.59e-15`), shifted vs ASE **`14.15` digits** (`7.05e-15`); intentional `shift=no` vs `ASE shift=True` mismatch caught automatically (**`1.18` digits, `FAIL`**).
  - *Continuum CFD (pressure-driven OpenFOAM 14 Poiseuille `40×40` vs. SciPy FD & Analytical):* `Q` **`8.16` digits** vs SciPy FD (`2.90` vs analytical), `u_max` **`8.14` digits**, wall shear `tau_w/rho` **`8.25` digits** (developed profile L2 rel err `0.086%`); direct Rust **`cfd-flux-native`** signed flux check **`mass_imbalance_ratio = 0.0` (`PASS`)**, and same-sign corruption (`+q, +q`) rejected **`mass_imbalance_ratio = 2.0` (`FAIL`)**.
- **Closed-Loop Repair Benchmark (Unpooled Panels, `of_02` Fixed):**
  - *Panel A — Symmetric Public Open-Weight (48 trajectories, identical prompt/input access, persistent MCP v0.4.2):* `Qwen 3.5-9B` (`4/9 → 7/9`, `2/9` blocked, `0/3` healthy edits, `0.247%` overhead); `Gemma 4-26B-A4B` (`7/9 → 8/9`, `1/9` blocked, `1/3 → 0/3` healthy edits, `0.234%` overhead). Combined: baseline `11/18` (`61.1%`) pass / `7/18` silent fails / `1/6` healthy edits → gated **`15/18` (`83.3%`, Fisher `p=0.2642`) pass / `3/18` blocked fail-closed (`0` committed silent, structural) / `0/6` healthy edits (`p=1.0`)**.
  - *Paired Transport Ablation (48 identical snapshot files, 3 rounds):* persistent MCP median **`20.30 ms`** (`0.021%` of `97.02 s` solver time; round 1 cold-cache `341.87 ms`) vs cold CLI subprocess **`1,436.59 ms`** (`1.481%`, **`70.76x` slower**).
  - *Panel B — Supplementary Preview Reference (48 unpooled trajectories, tail-only baseline, cold CLI):* two preview Gemini 4 agents (`0/9 → 9/9` each, `0/6` healthy edits, `1.27–1.32%` cold-CLI overhead).
- **Built-In Regression Suite (`bench-300`, 30,000 checks):** Windows **`47.05 ms`** (`1.382 us` mean, `2.700 us` p95), Linux WSL2 ELF **`27.61 ms`** (`0.829 us` mean, `1.587 us` p95); `100.0%` detection, `0.0%` false positives.
- **Non-Classical LAMMPS Regimes (6 Public Probes):** `6/6` fail default classical MD with `LAMMPS_REGIME_HINT_*` soft warnings, and **`6/6 PASS`** under named regimes (`plasma-eff` `T<=50,000 K`; `alchemical-fep` & `coarse-relax` emit `LAMMPS_ENERGY_CONSERVATION_EXEMPT_REGIME` with `energy_conservation_checked=0`, while `units lj` enforces `T*<=100.0`).

---

## Workspace Architecture

```text
sciverify-rs/
├── Cargo.toml                  # Zero-external-dependency Rust workspace (v0.4.2)
├── CITATION.cff                # Machine-readable software citation metadata (v0.4.2)
├── LICENSE-MIT                 # MIT License
├── formal/                     # Unlinked standalone abstract Verus/Z3 integer/boolean models
├── crates/
│   ├── sciverify-core/         # VerifierGate trait, GateReceipt (lossless f64 JSON), SWAR non-finite guard, RFC 8259 JSON, SHA-NI + scalar SHA-256, RO-Crate 1.1, cross-verify
│   ├── sciverify-dft/          # Multi-step QE pw.x, per-ionic-step VASP OUTCAR, ground/TS ORCA 5/6, 4-regime & units-aware LAMMPS
│   ├── sciverify-cfd/          # OpenFOAM checkMesh, PISO/PIMPLE solver-log parser, native postProcessing/ GCI & signed patch-flux parser
│   ├── sciverify-ml/           # Group-split leakage guard, NaN/Inf check, triangle-closed 3-way parity, SHA-256 integrity
│   └── sciverify-cli/          # Unified CLI (`sciverify`), `audit-dir --threads N`, `cfd-flux-native`, `cfd-gci-native`, `cross-verify`, `bench-300`, `mcp-stdio`, `soundness_v040.rs`, `soundness_v042.rs`
├── python/sciverify/           # Zero-dependency Python wrapper, persistent `McpClient`, and RLVR reward adapter
└── reproducibility/            # v0.3.1–v0.4.2 JSON receipts, full reproduction scripts, `tasks_12/` input decks, and Tier-A public SHA-256 manifest
```

---

## Quick Start

```bash
# Run all 50 unit, integration, edge-case, soundness, and determinism tests (offline-safe)
cargo test --workspace

# Build standalone release binary and run the 300-case (30,000-check) 6-domain benchmark
cargo build --release
./target/release/sciverify bench-300

# Verify solver outputs (JSON receipt or RO-Crate 1.1 JSON-LD)
./target/release/sciverify dft path/to/pw.out --max-force 0.01 --rocrate
./target/release/sciverify vasp path/to/OUTCAR --max-force 0.02 --rocrate
./target/release/sciverify orca path/to/orca.out --expected-imag 0 --rocrate
./target/release/sciverify lammps path/to/log.lammps --regime plasma-eff --rocrate
./target/release/sciverify cfd-flux-native inletFlux.dat outletFlux.dat --solver-log icoFoam.log
./target/release/sciverify cfd-gci-native coarse.dat medium.dat fine.dat --r 2.0
./target/release/sciverify cross-verify 0.186594509 0.188082585 --max-rel-err 0.02

# Multi-threaded batch audit of a directory of real solver logs (zero external crates)
./target/release/sciverify audit-dir dft path/to/qe_logs_dir --threads 8

# Launch persistent RFC 8259 JSON-RPC 2.0 stdio Model Context Protocol (MCP) server
./target/release/sciverify mcp-stdio
```

---

## Python & Closed-Loop MCP Integration

```python
from sciverify import McpClient, rlvr_verifiable_reward

with McpClient() as gate:
    receipt = gate.call_tool("verify_dft", {"path": "relax_01/pw.out", "max_force": 0.01})
    if not receipt["passed"]:
        print("Violations:", [v["code"] for v in receipt["violations"]])

rewards = rlvr_verifiable_reward(["rollout_01/pw.out", "rollout_02/pw.out"], domain="dft")
```

## License

Released under the [MIT License](LICENSE-MIT).
