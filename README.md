# `sciverify-rs` (v0.4.0 — Formally Verified Soundness Edition)

**Zero-Dependency, Machine-Checked (`Kani/CBMC` + `Verus/Z3`) Rust Physical Contract Verifier, Parallel Batch Auditor, and Persistent MCP Server for Automated Computational Physics Workflows**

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

## Key Verified Benchmarks (v0.4.0, `x86_64-sha-ni`)

- **228-Log Standard Real Corpus (`111.60 MB`, 5 solvers + 6 specialized LAMMPS boundary probes = 234 logs, `115.52 MB`):** `0.0%` parser crashes and `0` verdict diffs vs `v0.3.1` (`160` pass, `68` fail, `51/228 = 22.37%` silent clean-banner failures; `20/99 = 20.2%` in independent third-party public archives). Single-thread latency drops to **`2.31 ms` mean** (`0.47 ms` median, `8.82 ms` p95; Spearman $\rho = 0.9707$, $p = 5.34 \times 10^{-142}$).
- **6/6 Head-to-Head Wins vs Zero-Regex Python Streaming:** Faster across all 6 cohorts against zero-regex `py_stream_verify` (**`1.65–4.68x`**: QE `1.68x`, VASP `2.49x`, ORCA `2.61x`, LAMMPS `4.68x`, OF Mesh `2.26x`, OF Solver `1.65x`), **`4.55–17.58x`** faster than compiled Python regular expressions, and **`2.92–37.05x`** faster than full-object Python domain libraries (`ASE` `2.92x` QE / `23.34x` VASP, `Custodian` `14.22x` VASP, `pymatgen` `31.01x` VASP, `cclib` `37.05x` ORCA; domain libs incur `8.5%–38.2%` exceptions and `947–3,368 ms` cold imports in the same environment, vs `452.41 ms` measured cold MCP init under concurrent disk load).
- **Zero-Dependency Multi-Threaded Batch Audit (`std::thread::scope`):** Audits all `228` real logs (`111.60 MB`) in **`170.3 ms`** (`655.3 MB/s` verify, `3.27x` vs 1T `200.5 MB/s`; `232.0 ms` / `481.0 MB/s` end-to-end incl. disk I/O) across `8` threads.
- **Pathological 1.0 MB Malformed Line:** `3.175 ms` in-process (`9.408 ms` MCP) vs `6.505 ms` linear Python stream and `38.310 ms` compiled Python `re` (`12.1x` faster).
- **Built-In Regression Suite (`bench-300`, 30,000 checks):** Windows **`47.11 ms`** (`1.384 us` mean, `2.700 us` p95), Linux WSL2 ELF **`27.49 ms`** (`0.824 us` mean, `1.578 us` p95); `100.0%` detection, `0.0%` false positives.
- **Non-Classical LAMMPS Regimes (6 Public Probes):** `6/6` fail default classical MD while emitting `LAMMPS_REGIME_HINT_*` soft warnings, and **`6/6 PASS`** under explicit `--regime` (`coarse-relax`, `plasma-eff`, `alchemical-fep`).
- **Native OpenFOAM 14 `postProcessing/` & `cross-verify`:** 3-grid cavity GCI (`p = 1.5869`, `GCI_fine = 0.4935%`, `0.141 ms`), channel patch flux (`mass_imbalance_ratio = 0.0`, `0.179 ms`), `cross-verify` (`rel_err = 0.007912`, `2.10` matching significant digits, `0.003 ms`).
- **Autonomous 2-Model Closed-Loop Repair (36 Real Trajectories: `Gemini 4 Helium (XHigh)` & `Gemini 4 Neon (XHigh)`):** Across 9 silent-failure QE 7.6, LAMMPS 2024, and OpenFOAM 14 tasks per model, unverified exit-code/banner baselines silently committed **`18/18` (`100.0%`)** invalid outputs, whereas `sciverify-rs` CLI gating rejected `18/18` initially and drove **`18/18` (`100.0%`)** to verified convergence on Run 2 (`2.00` mean runs, `1.20%` overhead across `36` cold-CLI verification checks / `1,070.7 ms`; complements the 30-task rule-guided persistent MCP reference achieving `66.7% -> 0.0%` committed violations at `0.059%` overhead).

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
