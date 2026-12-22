# `sciverify-rs` (v0.4.1 — Formally Verified Soundness & Permanent DOI Edition)

**Zero-Dependency, Machine-Checked (`Kani/CBMC`) Rust Physical Contract Verifier, Parallel Batch Auditor, and Persistent MCP Server for Automated Computational Physics Workflows**

- **DOI:** [`10.5281/zenodo.25509840`](https://doi.org/10.5281/zenodo.25509840) (Zenodo archival release, `v0.4.1`)
- **License:** MIT (`LICENSE-MIT`)
- **Language:** Rust 2021 (`std` only, **0 external crate dependencies**) + Python 3.10+ zero-dependency adapter
- **Static Binary Size:** `605.5 KB` (`620,032 B`, Windows x86_64; `891 KB` native Linux x86_64 ELF)
- **Automated Tests & Formal Proofs:** `47` passing tests (`cargo test --workspace`) + **`12/12` machine-checked `Kani/CBMC` IEEE-754 proofs** (`cargo kani --workspace`, covering `core`/`cfd`/`ml`; excluding `dft`/`cli` and `unsafe` SHA-NI intrinsics validated via scalar parity tests) + **`6` standalone abstract `Verus/Z3` integer/boolean specification items** (`formal/sciverify_verus_contracts.rs` — lightweight unlinked contract illustrations, *not* end-to-end proofs of crate code)
- **Hardware Hashing & MCP Surface:** Runtime-dispatched x86_64 **SHA-NI** (`sha`+`ssse3`+`sse4.1`, zero external crates, portable scalar fallback) + **8 persistent RFC 8259 JSON-RPC 2.0 MCP tools** (including native OpenFOAM `postProcessing/` GCI/patch-flux & cross-solver `cross-verify`)
- **Domains (6):** Quantum ESPRESSO `pw.x`, VASP `OUTCAR`, ORCA 5/6 (ground-state & transition-state), LAMMPS (4 `--regime` profiles: `classical`, `plasma-eff`, `alchemical-fep`, `coarse-relax`), OpenFOAM (`checkMesh` + PISO/PIMPLE solver logs + native `postProcessing/` Roache 3-grid GCI & patch-flux conservation), and ML/triangle-closed three-way numerical parity + `cross-verify`

`sciverify-rs` enforces fail-closed Tier-1 physical and numerical contracts at the solver boundary in linear $O(N)$ time, emitting structured JSON receipts anchored by zero-allocation FIPS 180-4 SHA-256 digests (`x86_64-sha-ni` or scalar), W3C RO-Crate 1.1 JSON-LD manifests (`--rocrate`), RFC 8259 JSON-RPC 2.0 Model Context Protocol (MCP) stdio responses (`initialize`, `tools/list`, `tools/call`), and exact binary rewards ($r \in \{0.0, 1.0\}$) for closed-loop solver repair and RLVR pipelines.

---

## Formal Soundness & Performance Upgrades in v0.4.0 ("Verifying the Verifier")

Formal symbolic auditing of `v0.3.1` with `Kani 0.68` (`CBMC 6.11`) and `Verus 0.2026.12` (`Z3`) exposed **10 silent IEEE-754 and contract soundness holes** empirically reproduced in `crates/sciverify-cli/tests/soundness_v040.rs` (glibc/MSVC `-nan`/`-nan(ind)`/`1.#QNAN`/`NaNQ`/`NaNS` bypass, Roache GCI `r = NaN/+Inf` and extreme-finite `0.0 * Inf -> NaN` overflow, CFD negative metrics & microfluidic mass loss, `NaN` config threshold disablement across all 6 domains, naive 2-edge ML parity `2*tol` drift loophole, DFT negative metrics & duplicate `ecut` fake convergence, LAMMPS negative Kelvin temperatures, and `f64::max`/`f64::min` `NaN` erasure plus `hypot3` square-sum overflow). All 10 are eliminated in `v0.4.0` with **`12/12` `Kani` bit-exact IEEE-754 proofs** (linked directly to `core`/`cfd`/`ml` crate code), **`6` standalone abstract `Verus/Z3` integer/boolean specification items** (4 lightweight contract illustrations + 2 helper obligations in `formal/sciverify_verus_contracts.rs`, *not* linked to executable crate code), **0 external runtime dependencies**, and **0 verdict diffs** across the 228-log standard corpus (transparently surfacing ORCA 6.0 SHARK `P|l> ... -nan` diagnostic lines as `ORCA_BENIGN_SHARK_AUXDENS_NAN`).

`v0.4.0` also adds runtime-dispatched x86_64 SHA-NI hashing plus buffer-level SWAR non-finite scanning and first-byte `b0` dispatch (eliminating the `v0.3.1` VASP/ORCA scalar-hashing deficit against Python's OpenSSL `hashlib`), native OpenFOAM 14 `postProcessing/` GCI & patch-flux parsing (`cfd-gci-native`), `cross-verify` (`matching_significant_digits`), and 4 LAMMPS `--regime` profiles with Tier-2 auto-hints (`LAMMPS_REGIME_HINT_*`).

```bash
# Machine-checked formal verification (Linux / WSL2)
cargo kani --workspace                      # 12/12 IEEE-754 symbolic proofs (linked to crate code)
verus formal/sciverify_verus_contracts.rs   # 6 verified, 0 errors (standalone abstract SMT models)
```

---

## Key Verified Benchmarks (v0.4.1, `x86_64-sha-ni`)

- **228-Log Standard Real Corpus (`111.60 MB`, 5 solvers + 6 specialized LAMMPS boundary probes = 234 logs, `115.52 MB`):** `0.0%` parser crashes and `0` verdict diffs vs `v0.3.1` (`160` pass, `68` fail, `51/228 = 22.37%` silent clean-banner failures; `20/99 = 20.2%` in independent third-party public archives). Single-thread latency averages **`2.31 ms`** (`0.47 ms` median, `8.82 ms` p95; Spearman $\rho = 0.9707$, $p = 5.34 \times 10^{-142}$).
- **6/6 Head-to-Head Wins vs Zero-Regex Python Streaming:** Faster across all 6 cohorts against zero-regex `py_stream_verify` (**`1.65–4.68x`**), **`4.55–17.58x`** faster than compiled Python regular expressions, and **`2.92–37.05x`** faster than full-object Python domain libraries (`ASE`, `Custodian`, `pymatgen`, `cclib`; domain libs incur `8.5%–38.2%` parse-exception/`None` rates and `947–3,368 ms` cold imports, vs **`33.72 ms` quiet-disk median cold MCP init** [`n=5`; `452.41 ms` concurrent-disk reading in `v0.4.0`]).
- **Zero-Dependency Multi-Threaded Batch Audit (`std::thread::scope`):** Audits all `228` real logs (`111.60 MB`) in **`170.3 ms`** (`655.3 MB/s` verify, `3.27x` vs 1T `200.5 MB/s`, `40.9%` parallel efficiency; `232.0 ms` / `481.0 MB/s` end-to-end incl. disk I/O) across `8` threads.
- **3-Scale Independent Multi-Solver Cross-Verification (`cross-verify`):**
  - *Quantum Chemistry (ORCA 5.0 Tier-A vs. PySCF 2.15.1, H₂O/STO-3G):* RHF **`10.46` digits** (`rel_err = 3.51e-11`), MP2 FC **`8.05` digits**, CCSD FC **`8.86` digits**, CCSD(T) FC **`8.12` digits** (`4/4 PASS`).
  - *Atomistic MD (LAMMPS 2024 vs. ASE 3.22.1 & direct Python LJ, 256-atom FCC):* unshifted **`14.16` digits** (`rel_err = 6.99e-15`), shifted vs ASE **`14.13` digits** (`rel_err = 7.48e-15`); intentional `shift=no` vs `ASE shift=True` mismatch caught automatically (**`1.18` digits, `FAIL`**).
  - *Continuum CFD (OpenFOAM 14 Poiseuille 40×40 vs. SciPy FD & Analytical):* flux `Q` **`3.51` digits**, `u_max` **`2.79` digits**, `Delta p` **`2.35` digits**; standalone uncontaminated `verify_cfd` channel flux receipt **`mass_imbalance_ratio = 0.0`**, `0.431 ms`.
- **96-Trajectory 4-Model 2-Vendor Closed-Loop Benchmark (9 Flawed + 3 Healthy Controls):**
  - `Qwen 3.5-9B` (Alibaba open-weight, persistent MCP): Baseline `5/9` pass (`4/9` silent fail), `3/3` healthy OK → Gated **`6/9` pass, `0/9` committed (`3/9` blocked fail-closed), `3/3` healthy untouched (`0%` FP), `0.260%` overhead**.
  - `Gemma 4-26B-A4B` (Google open-weight, persistent MCP): Baseline `6/9` pass (`3/9` silent fail), `1/3` healthy unnecessarily edited (`33.3%` FP) → Gated **`8/9` pass, `0/9` committed (`1/9` blocked), `3/3` healthy untouched (`0%` FP), `0.285%` overhead**.
  - `Gemini 4 Helium (XHigh)` & `Gemini 4 Neon (XHigh)` (Google preview, cold CLI): Baseline `0/9` each (`18/18` silent commits), `6/6` healthy OK → Gated **`9/9` each (`18/18 = 100%` pass), `0/18` committed, `6/6` healthy untouched (`0%` FP), `1.27–1.32%` cold-CLI overhead**.
  - *Combined (`96` trajectories):* Baseline `11/36` (`30.6%`) flawed pass / `25/36` silent fails / `1/12` (`8.3%`) healthy FP → Gated **`32/36` (`88.9%`) flawed pass / `0/36` (`0.0%`) committed silent violations / `0/12` (`0.0%`) healthy FP**.
- **Built-In Regression Suite (`bench-300`, 30,000 checks):** Windows **`47.11 ms`** (`1.384 us` mean, `2.700 us` p95), Linux WSL2 ELF **`27.49 ms`** (`0.824 us` mean, `1.578 us` p95); `100.0%` detection, `0.0%` false positives.
- **Non-Classical LAMMPS Regimes (6 Public Probes):** `6/6` fail default classical MD with `LAMMPS_REGIME_HINT_*` soft warnings, and **`6/6 PASS`** under named regimes (`plasma-eff` `T<=50,000 K`, `alchemical-fep` `drift<=1.0`, `coarse-relax` `drift<=0.65`).

---

## Workspace Architecture

```text
sciverify-rs/
├── Cargo.toml                  # Zero-external-dependency Rust workspace (v0.4.0)
├── CITATION.cff                # Machine-readable software citation metadata (v0.4.0)
├── LICENSE-MIT                 # MIT License
├── formal/                     # Standalone abstract Verus/Z3 SMT contracts (6 verified, 0 errors)
├── crates/
│   ├── sciverify-core/         # VerifierGate trait, GateReceipt, SWAR non-finite guard, RFC 8259 JSON, SHA-NI + scalar SHA-256, RO-Crate 1.1, cross-verify
│   ├── sciverify-dft/          # Multi-step QE pw.x, per-ionic-step VASP OUTCAR, ground/TS ORCA 5/6, 4-regime LAMMPS
│   ├── sciverify-cfd/          # OpenFOAM checkMesh, PISO/PIMPLE solver-log parser, native postProcessing/ GCI & patch-flux parser
│   ├── sciverify-ml/           # Group-split leakage guard, NaN/Inf check, triangle-closed 3-way parity, SHA-256 integrity
│   └── sciverify-cli/          # Unified CLI (`sciverify`), `audit-dir --threads N`, `cfd-gci-native`, `cross-verify`, `bench-300`, `mcp-stdio`, `soundness_v040.rs`
├── python/sciverify/           # Zero-dependency Python wrapper, persistent `McpClient`, and RLVR reward adapter
└── reproducibility/            # Sanitized v0.3.1 & v0.4.0 JSON benchmark receipts and reproduction scripts
```

---

## Quick Start

```bash
# Run all 47 unit, integration, edge-case, soundness, and determinism tests (offline-safe)
cargo test --workspace

# Build standalone release binary and run the 300-case (30,000-check) 6-domain benchmark
cargo build --release
./target/release/sciverify bench-300

# Verify solver outputs (JSON receipt or RO-Crate 1.1 JSON-LD)
./target/release/sciverify dft path/to/pw.out --max-force 0.01 --rocrate
./target/release/sciverify vasp path/to/OUTCAR --max-force 0.02 --rocrate
./target/release/sciverify orca path/to/orca.out --expected-imag 0 --rocrate
./target/release/sciverify lammps path/to/log.lammps --regime plasma-eff --rocrate
./target/release/sciverify cfd-gci-native --coarse c.dat --medium m.dat --fine f.dat --r 2.0
./target/release/sciverify cross-verify --a 0.186594509 --b 0.188082585 --max-rel-err 0.02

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
