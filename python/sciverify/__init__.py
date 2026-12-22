"""Zero-dependency Python, MCP client, and RLVR reward adapter for `sciverify-rs` (v0.4.0)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any


def find_sciverify_binary(repo_root: Path | None = None) -> Path:
    """Locate compiled `sciverify` binary (release preferred, fallback debug)."""
    root = repo_root or Path(__file__).resolve().parents[2]
    for profile in ("release", "debug"):
        for name in ("sciverify.exe", "sciverify"):
            cand = root / "target" / profile / name
            if cand.exists():
                return cand
    raise FileNotFoundError(
        "Compiled `sciverify` binary not found. Run `cargo build --release` in sciverify-rs/."
    )


def _run_subcommand(
    subcmd: str,
    path: str | Path,
    extra_args: list[str] | None = None,
    *,
    binary: Path | None = None,
) -> dict[str, Any]:
    exe = binary or find_sciverify_binary()
    cmd = [str(exe), subcmd, str(path)] + (extra_args or [])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return json.loads(proc.stdout)


def verify_dft_file(pw_out_path: str | Path, *, binary: Path | None = None) -> dict[str, Any]:
    """Run deterministic Quantum ESPRESSO `pw.x` contract gate and return parsed JSON receipt."""
    return _run_subcommand("dft", pw_out_path, binary=binary)


def verify_vasp_file(outcar_path: str | Path, *, binary: Path | None = None) -> dict[str, Any]:
    """Run deterministic VASP OUTCAR contract gate and return parsed JSON receipt."""
    return _run_subcommand("vasp", outcar_path, binary=binary)


def verify_orca_file(
    orca_out_path: str | Path,
    *,
    expected_imag: int | None = None,
    binary: Path | None = None,
) -> dict[str, Any]:
    """Run deterministic ORCA quantum-chemistry contract gate and return parsed JSON receipt."""
    extra = ["--expected-imag", str(expected_imag)] if expected_imag is not None else None
    return _run_subcommand("orca", orca_out_path, extra, binary=binary)


def verify_lammps_file(
    lammps_log_path: str | Path,
    *,
    ensemble: str = "auto",
    regime: str = "classical",
    binary: Path | None = None,
) -> dict[str, Any]:
    """Run deterministic LAMMPS molecular-dynamics contract gate and return parsed JSON receipt."""
    return _run_subcommand(
        "lammps",
        lammps_log_path,
        ["--ensemble", ensemble, "--regime", regime],
        binary=binary,
    )


def verify_cfd_mesh_file(
    checkmesh_path: str | Path,
    *,
    solver_log_path: str | Path | None = None,
    max_non_ortho: float | None = None,
    binary: Path | None = None,
) -> dict[str, Any]:
    """Run deterministic OpenFOAM checkMesh (+ optional solver log) contract gate."""
    extra: list[str] = []
    if solver_log_path is not None:
        extra.extend(["--solver-log", str(solver_log_path)])
    if max_non_ortho is not None:
        extra.extend(["--max-non-ortho", str(max_non_ortho)])
    return _run_subcommand("cfd-mesh", checkmesh_path, extra, binary=binary)


def verify_cfd_solver_file(
    solver_log_path: str | Path,
    *,
    max_courant: float | None = None,
    binary: Path | None = None,
) -> dict[str, Any]:
    """Run deterministic OpenFOAM solver log contract gate."""
    extra = ["--max-courant", str(max_courant)] if max_courant is not None else None
    return _run_subcommand("cfd-solver", solver_log_path, extra, binary=binary)


def verify_cfd_gci_native(
    coarse_pp_path: str | Path,
    medium_pp_path: str | Path,
    fine_pp_path: str | Path,
    *,
    r: float = 2.0,
    col: int = 1,
    solver_log_path: str | Path | None = None,
    inlet_flux_path: str | Path | None = None,
    outlet_flux_path: str | Path | None = None,
    binary: Path | None = None,
) -> dict[str, Any]:
    """Run native disk-parsed OpenFOAM postProcessing 3-grid Roache GCI verification."""
    exe = binary or find_sciverify_binary()
    cmd = [
        str(exe),
        "cfd-gci-native",
        str(coarse_pp_path),
        str(medium_pp_path),
        str(fine_pp_path),
        "--r",
        str(r),
        "--col",
        str(col),
    ]
    if solver_log_path is not None:
        cmd.extend(["--solver-log", str(solver_log_path)])
    if inlet_flux_path is not None and outlet_flux_path is not None:
        cmd.extend(["--inlet-flux", str(inlet_flux_path), "--outlet-flux", str(outlet_flux_path)])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return json.loads(proc.stdout)


def cross_verify_codes(
    value_a: float,
    value_b: float,
    *,
    max_rel_err: float = 1e-3,
    label_a: str = "solver_a",
    label_b: str = "solver_b",
    binary: Path | None = None,
) -> dict[str, Any]:
    """Compute floating-point cross-verification relative error and matching significant digits."""
    exe = binary or find_sciverify_binary()
    cmd = [
        str(exe),
        "cross-verify",
        str(value_a),
        str(value_b),
        "--max-rel-err",
        str(max_rel_err),
        "--label-a",
        label_a,
        "--label-b",
        label_b,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return json.loads(proc.stdout)


class McpClient:
    """Persistent zero-spawn JSON-RPC 2.0 stdio client for `sciverify mcp-stdio`."""

    def __init__(self, binary: Path | None = None) -> None:
        exe = binary or find_sciverify_binary()
        self._proc = subprocess.Popen(
            [str(exe), "mcp-stdio"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        self._req_id = 0
        self.initialize()

    def _rpc(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._req_id += 1
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": self._req_id, "method": method}
        if params is not None:
            payload["params"] = params
        self._proc.stdin.write(json.dumps(payload) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            raise RuntimeError("sciverify mcp-stdio process closed unexpectedly")
        return json.loads(line)

    def initialize(self) -> dict[str, Any]:
        return self._rpc("initialize")

    def list_tools(self) -> list[dict[str, Any]]:
        resp = self._rpc("tools/list")
        return resp["result"]["tools"]

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        resp = self._rpc("tools/call", {"name": name, "arguments": arguments})
        if "error" in resp:
            raise RuntimeError(f"MCP error {resp['error']}")
        text = resp["result"]["content"][0]["text"]
        return json.loads(text)

    def close(self) -> None:
        if self._proc.stdin:
            self._proc.stdin.close()
        self._proc.wait(timeout=5)

    def __enter__(self) -> "McpClient":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


def rlvr_verifiable_reward(
    artifacts: list[str | Path],
    *,
    domain: str = "dft",
    binary: Path | None = None,
) -> list[float]:
    """Binary verifiable reward function `r in {0.0, 1.0}` via persistent MCP client."""
    tool_map = {
        "dft": "verify_dft",
        "vasp": "verify_vasp",
        "orca": "verify_orca",
        "lammps": "verify_lammps",
        "cfd": "verify_cfd",
    }
    if domain not in tool_map:
        raise ValueError(f"Unsupported domain for reward adapter: {domain}")
    tool_name = tool_map[domain]
    rewards: list[float] = []
    with McpClient(binary=binary) as client:
        for path in artifacts:
            rec = client.call_tool(tool_name, {"path": str(path)})
            rewards.append(float(rec.get("reward", 0.0)))
    return rewards
