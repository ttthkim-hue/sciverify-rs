# `sciverify-rs` (v0.3.1)

**Zero-Dependency Rust Physical Contract Verifier, Parallel Batch Auditor, and Persistent MCP Server for Automated Computational Physics Workflows**

- **License:** MIT (`LICENSE-MIT`)
- **Language:** Rust 2021 (`std` only, **0 external crate dependencies**) + Python 3.10+ zero-dependency adapter
- **Static Binary Size:** `532.5 KB` (`target/release/sciverify`)
- **Automated Tests:** `35` passing unit, integration, physics edge-case, multi-threaded determinism, and adversarial streaming tests (`cargo test --workspace`)
- **Domains (6):** Quantum ESPRESSO `pw.x`, VASP `OUTCAR`, ORCA 5/6 (ground-state & transition-state), LAMMPS (multi-block & canonical ensemble-aware), OpenFOAM (`checkMesh` + PISO/PIMPLE solver logs + Roache 3-grid GCI), and ML/three-way numerical parity

`sciverify-rs` enforces fail-closed Tier-1 physical and numerical contracts at the solver boundary in linear $O(N)$ time, emitting structured JSON receipts anchored by zero-allocation FIPS 180-4 SHA-256 digests, W3C RO-Crate 1.1 JSON-LD manifests (`--rocrate`), RFC 8259 JSON-RPC 2.0 Model Context Protocol (MCP) stdio responses (`initialize`, `tools/list`, `tools/call`), and exact binary rewards ($r \in \{0.0, 1.0\}$) for closed-loop solver repair and RLVR pipelines.

---

## Key Verified Benchmarks (v0.3.1)

- **228-Log Standard Real Corpus (`111.60 MB`, 5 solvers + 6 specialized LAMMPS boundary probes = 234 logs, `115.52 MB`):** `0.0%` parser crashes across all 234 logs, `8.27 ms` mean single-thread latency on the 228-log standard corpus (Spearman $\rho = 0.9781$), catching `51/228` (`22.4%`) silent clean-banner physical violations (`20/99 = 20.2%` in independent third-party public archives).
- **Zero-Dependency Multi-Threaded Batch Audit (`std::thread::scope`):** Audits all `228` real logs (`111.60 MB`) in **`0.75 s`** (`149.4 MB/s` verify, `128.7 MB/s` end-to-end incl. disk I/O) across `8` threads.
- **Head-to-Head Steady-State Parsing:** `3.75–6.01x` faster than compiled Python regular expressions and `2.31–12.47x` faster than established full-object Python domain libraries (`ASE`, `Custodian`, `pymatgen`, `cclib`, which incur `8.5%–38.2%` exceptions and `2.09–6.36 s` cold imports).
- **Built-In Regression Suite (`bench-300`):** `30,000` checks across `300` cases in `109.05 ms` (`3.331 us` mean, `5.700 us` p95, `100.0%` detection, `0.0%` false positives).
- **Live 30-Task Closed-Loop Repair (QE 7.6, LAMMPS 2024, OpenFOAM 14):** Eliminates silently committed violations from `66.7%` to `0.0%` and drives `30/30` tasks to verified convergence at `0.059%` total verification overhead.

---

## Workspace Architecture

```text
sciverify-rs/
├── Cargo.toml                  # Zero-external-dependency Rust workspace (v0.3.1)
├── CITATION.cff                # Machine-readable software citation metadata
├── LICENSE-MIT                 # MIT License
├── crates/
│   ├── sciverify-core/         # VerifierGate trait, GateReceipt, Violation, prefiltered non-finite guard, RFC 8259 JSON parser, zero-alloc FIPS SHA-256, RO-Crate 1.1
│   ├── sciverify-dft/          # Multi-step QE pw.x, per-ionic-step VASP OUTCAR, ground/TS ORCA 5/6, multi-block/ensemble LAMMPS
│   ├── sciverify-cfd/          # OpenFOAM checkMesh, PISO/PIMPLE solver-log residual/Courant/continuity parser, mass balance, Roache 3-grid GCI
│   ├── sciverify-ml/           # Group-split leakage guard, NaN/Inf check, 3-way numeric parity (1e-6 default), SHA-256 integrity
│   └── sciverify-cli/          # Unified CLI (`sciverify`), parallel `audit-dir --threads N`, `self-bench`, `bench-300`, and `mcp-stdio`
├── python/sciverify/           # Zero-dependency Python wrapper, persistent `McpClient`, and RLVR reward adapter
└── reproducibility/            # Sanitized JSON benchmark receipts and reproduction scripts
```

---

## Quick Start

```bash
# Run all 35 unit, integration, edge-case, and multi-threaded determinism tests (offline-safe)
cargo test --workspace

# Build standalone release binary and run the 300-case (30,000-check) 6-domain benchmark
cargo build --release
./target/release/sciverify bench-300

# Verify solver outputs (JSON receipt or RO-Crate 1.1 JSON-LD)
./target/release/sciverify dft path/to/pw.out --max-force 0.01 --rocrate
./target/release/sciverify vasp path/to/OUTCAR --max-force 0.02 --rocrate
./target/release/sciverify orca path/to/orca.out --expected-imag 0 --rocrate
./target/release/sciverify lammps path/to/log.lammps --ensemble auto --rocrate
./target/release/sciverify cfd-mesh path/to/checkMesh.log --solver-log path/to/icoFoam.log --rocrate
./target/release/sciverify cfd-solver path/to/icoFoam.log --max-courant 1.0 --rocrate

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
