#!/usr/bin/env python3
"""Reproducible size, token and speed benchmark for Sculta.

One entry point that re-measures every headline number in README.md, AGENTS.md,
SKILL.md and llms.txt that a machine can measure without an LLM, and writes a
results JSON with the environment it ran in.

    bench/reproduce.sh                      # creates a venv with pinned deps, then runs this
    python3 bench/reproduce.py --help       # if tiktoken==TIKTOKEN_PIN is already installed

Only dependency outside the standard library: tiktoken (pinned below), for o200k_base.
Tools it calls: cargo (source build), and optionally node + npm (published package).
Method, pass rules and caveats: docs/benchmarks.md.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import gzip
import hashlib
import json
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

TIKTOKEN_PIN = "0.11.0"
ENCODING = "o200k_base"
NPM_PACKAGE = "sculta-3d"
DEFAULT_NPM_VERSION = "0.4.6"
SCHEMA_VERSION = 1

ROOT = Path(__file__).resolve().parent.parent
INPUTS = ROOT / "bench" / "reproduce" / "inputs"
EXE = ".exe" if os.name == "nt" else ""
MB = 1_000_000  # claims are read as decimal megabytes; MiB is reported alongside
KB = 1_000

# ---------------------------------------------------------------------------
# Claims under test, as the docs state them now. `original` is what the docs said at
# origin/main ef4024e, before this benchmark existed; it is judged too, so the results
# file records which old claims did not hold. `source` is where the number appears.
#
# rule: approx    -> |measured - value| <= 10% of value (sizes, tokens)
#       le        -> measured <= value (budgets, "< N")
#       le_approx -> measured <= value * 1.10 (speed: being faster is not a contradiction)
#       range     -> lo <= measured <= hi for every sample
# Timing claims are reported INCONCLUSIVE when the host was overloaded while timing ran.
# ---------------------------------------------------------------------------
CLAIMS: List[Dict[str, Any]] = [
    {"id": "native_cli_size", "claim": "native `sculta` ~3.4 MB from `cargo build --release` (macOS arm64)",
     "source": "README.md:3, README.md:16, README.md:47, AGENTS.md:3, SKILL.md:3, SKILL.md:8, llms.txt:3",
     "metric": "sizes.native.release.sculta.bytes", "unit": "MB", "rule": "approx", "value": 3.4,
     "original": {"text": "~1.7 MB native", "rule": "approx", "value": 1.7}},
    {"id": "native_cli_size_stripped", "claim": "native `sculta` ~2.5 MB with `--profile static-release` (LTO, stripped; macOS arm64)",
     "source": "README.md:3, README.md:16, llms.txt:29",
     "metric": "sizes.native.static-release.sculta.bytes", "unit": "MB", "rule": "approx", "value": 2.5,
     "original": {"text": "~1.7-1.8 MB stripped native", "rule": "range", "value": [1.7, 1.8]}},
    {"id": "wasm_size", "claim": "`wasm/sculta.wasm` in the repo ~1.5 MB",
     "source": "README.md:3, README.md:16, README.md:140, AGENTS.md:3, SKILL.md:3, SKILL.md:8, llms.txt:3, package.json",
     "metric": "sizes.wasm.committed.bytes", "unit": "MB", "rule": "approx", "value": 1.5,
     "original": {"text": "~0.8 MB WASM", "rule": "approx", "value": 0.8}},
    {"id": "wasm_size_npm", "claim": "WASM in the published npm package ~1.3 MB",
     "source": "README.md:3, README.md:16, docs/agent-setup.md:22",
     "metric": "npm.wasm.bytes", "unit": "MB", "rule": "approx", "value": 1.3,
     "original": {"text": "~0.8 MB WASM (README.md:16 allows up to 0.99 MB)", "rule": "range", "value": [0.8, 0.99]}},
    {"id": "mcp_tools_tokens", "claim": "native MCP `tools/list` response ~1,060 o200k tokens",
     "source": "README.md:18, README.md:91, AGENTS.md:9, SKILL.md:28, llms.txt:16, llms.txt:82, "
               "docs/how-to/connect-ai-agents.md:7, docs/explanation/architecture.md:35, docs/explanation/architecture.md:80, "
               "docs/explanation/why-sculta.md:39, docs/agent-setup.md:3, docs/reference/apis.md:13, CONTRIBUTING.md:28, bin/sculta-mcp.mjs:3",
     "metric": "tokens.mcp_native.tools_list_response", "unit": "tokens", "rule": "approx", "value": 1060,
     "original": {"text": "900 tokens (README, SKILL); 721/723 (llms.txt, docs); ~1,000 (AGENTS); < 800 budget (apis.md, CONTRIBUTING)",
                  "rule": "approx", "value": 900}},
    {"id": "mcp_tools_budget_800", "claim": "(former budget) MCP tool schemas `< 800` o200k tokens",
     "source": "docs/reference/apis.md:13, docs/agent-setup.md:3, docs/explanation/architecture.md:35, CONTRIBUTING.md:28",
     "metric": "tokens.mcp_native.tools_list_response", "unit": "tokens", "rule": "le", "value": 800, "historical": True},
    {"id": "mcp_tools_tokens_721", "claim": "(former figure) MCP `tools/list` 721 o200k tokens",
     "source": "llms.txt:16, llms.txt:82, docs/how-to/connect-ai-agents.md:7, docs/explanation/architecture.md:80 (723)",
     "metric": "tokens.mcp_native.tools_list_response", "unit": "tokens", "rule": "approx", "value": 721, "historical": True},
    {"id": "mcp_tools_tokens_wasm", "claim": "WASM MCP (`bin/sculta-mcp.mjs` + committed `wasm/sculta.wasm`) `tools/list` ~1,050 o200k tokens",
     "source": "README.md:18",
     "metric": "tokens.mcp_wasm_repo.tools_list_response", "unit": "tokens", "rule": "approx", "value": 1050,
     "original": {"text": "Native = WASM", "rule": "approx", "value": 900}},
    {"id": "spec_tokens", "claim": "`sculta spec` ~640 o200k tokens",
     "source": "README.md:106, AGENTS.md:45, SKILL.md:37, llms.txt:32",
     "metric": "tokens.spec", "unit": "tokens", "rule": "approx", "value": 640,
     "original": {"text": "~485 tokens", "rule": "approx", "value": 485}},
    {"id": "diagnostic_tokens", "claim": "AGENTS.md flange diagnostic ~180 o200k tokens",
     "source": "AGENTS.md:63",
     "metric": "tokens.eval_diagnostic_flange", "unit": "tokens", "rule": "approx", "value": 180,
     "original": {"text": "~85 tokens", "rule": "approx", "value": 85}},
    {"id": "eval_diff_tokens", "claim": "MCP `eval` diff for the flange ~180 o200k tokens",
     "source": "llms.txt:84",
     "metric": "tokens.mcp_eval_flange", "unit": "tokens", "rule": "approx", "value": 180,
     "original": {"text": "~100-token diff", "rule": "approx", "value": 100}},
    {"id": "png_size", "claim": "512 px quad studio PNG ~15-130 KB (13 committed inputs)",
     "source": "README.md:27, AGENTS.md:36",
     "metric": "png_sizes.quad512_kb", "unit": "KB", "rule": "range", "value": [15, 130],
     "original": {"text": "~20-75 KB", "rule": "range", "value": [20, 75]}},
    {"id": "peak_rss", "claim": "peak RSS ~6-14 MB (CLI eval + export + render + blueprint of the flange)",
     "source": "README.md:17, README.md:140",
     "metric": "rss.agents_example_full_mb", "unit": "MB", "rule": "range", "value": [6, 14]},
    {"id": "fused_one_call", "claim": "one fused MCP `eval(out=[glb, stl, svg, png])` call writes every output",
     "source": "AGENTS.md:101, README.md:18",
     "metric": "mcp_fused.calls_needed", "unit": "calls", "rule": "le", "value": 1},
    {"id": "render_inprocess", "claim": "512 px 4-view studio render ~2.8 ms in-process (`perf_bench` `render_512px`)",
     "source": "README.md:27, README.md:274, AGENTS.md:36, AGENTS.md:104, SKILL.md:32",
     "metric": "timing.perf_bench.render_512px_ms.median", "unit": "ms", "rule": "le_approx", "value": 2.81},
    {"id": "render_mcp_warm", "claim": "studio render ~4 ms (MCP `export` to .png in a warm session, server-reported)",
     "source": "docs/agent-setup.md:22",
     "metric": "timing.mcp_warm.export_png_quad512_reported_ms.median", "unit": "ms", "rule": "le_approx", "value": 4},
    {"id": "render_cli", "claim": "`sculta render --out preview.png` (whole CLI run) ~2.8 ms",
     "source": "README.md:110 (before this change)",
     "metric": "timing.cli.render_flange_quad512.median_ms", "cpu_metric": "timing.cli.render_flange_quad512.cpu_ms.median",
     "unit": "ms", "rule": "le_approx", "value": 2.8, "historical": True},
    {"id": "agents_example_eval", "claim": "AGENTS.md CLI example (build + check + .glb + 4-view PNG + SVG) ~15 ms",
     "source": "AGENTS.md:49",
     "metric": "timing.cli.agents_example_full.median_ms", "cpu_metric": "timing.cli.agents_example_full.cpu_ms.median",
     "unit": "ms", "rule": "le_approx", "value": 15},
    {"id": "cold_eval_glb", "claim": "cold-start CLI eval + GLB export ~16.9 ms",
     "source": "llms.txt:3",
     "metric": "timing.cli.eval_glb_flange.median_ms", "cpu_metric": "timing.cli.eval_glb_flange.cpu_ms.median",
     "unit": "ms", "rule": "le_approx", "value": 16.9},
    {"id": "suite_8_inprocess", "claim": "8-model CSG suite 15.3 ms in-process (sum of medians, `perf_bench`)",
     "source": "README.md:13, README.md:273",
     "metric": "timing.perf_bench.total_suite_ms.median", "unit": "ms", "rule": "le_approx", "value": 15.25},
    {"id": "batch_flange_inprocess", "claim": "batch flange 3.9 ms in-process (`perf_bench` `flange_batch_5h`)",
     "source": "README.md:13",
     "metric": "timing.perf_bench.flange_batch_5h_ms.median", "unit": "ms", "rule": "le_approx", "value": 3.9},
    {"id": "canonical_12_cli", "claim": "12 canonical meshes build + .glb in 61.2 ms total (sum of per-mesh CLI medians)",
     "source": "README.md:258",
     "metric": "timing.cli.canonical12_sum_of_medians_ms", "cpu_metric": "timing.cli.canonical12_cpu_sum_of_medians_ms",
     "unit": "ms", "rule": "le_approx", "value": 61.2},
    {"id": "eval_range", "claim": "each canonical script evaluates + exports in ~5-17 ms (CLI)",
     "source": "SKILL.md:8",
     "metric": "timing.cli.canonical12_median_ms_each", "cpu_metric": "timing.cli.canonical12_cpu_median_ms_each",
     "unit": "ms", "rule": "range", "value": [0, 17]},
]

# Claims that need an LLM, a Blender install, or a different target. Listed so the
# results file says explicitly that this script does not reproduce them.
NOT_REPRODUCED: List[Dict[str, str]] = [
    {"claim": "`6.0 -> 1.0` median MCP tool turns (100 scenes)", "source": "AGENTS.md:101, README.md:268",
     "why": "Counts calls in hand-written call sequences in bench/stress_matrix_100.py (separate eval + per-format "
            "export vs one fused eval(out=[...])). No LLM is involved, so it is an API-shape count, not agent "
            "behaviour. This script checks the mechanical part (one fused call writes every output: `fused_one_call`). "
            "Real cold agents (draft PR #367) needed a median of 3 calls before their first build."},
    {"claim": "completion tokens 3.49x fewer, pass rates, median code tokens 115 vs 644", "source": "README.md:14-15, README.md:224-256",
     "why": "LLM evaluations (bench/eval_*.py, OpenRouter). Not deterministic; logs in bench/results/. "
            "Draft PR #367 (cold agents, no skill file) measured Sculta at 2.2x bpy's tokens."},
    {"claim": "Blender 953 MB / 1,306.8 ms / 223 MB baselines and the derived x-factors", "source": "README.md:9-17",
     "why": "Needs a Blender 5.3 install; this script measures only Sculta's side."},
    {"claim": "~1.3 MB static musl Linux binary; `< 5 MB` FROM scratch image", "source": "README.md:140, README.md:29",
     "why": "Needs a musl target / Docker. The static-release size on the runner OS is measured instead."},
    {"claim": "11,000 fuzz ops in 2.46 s", "source": "README.md:259",
     "why": "Test-suite timing (cargo test), not a headline size/token/speed number; not covered."},
    {"claim": "100-scene token totals and per-edit token medians (82,510 / 166 / 110 tokens)", "source": "README.md:269-272",
     "why": "Produced by bench/stress_matrix_100.py, which needs a second 'before' build and trimesh; not covered."},
]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def run(argv: List[str], cwd: Path = ROOT, check: bool = True, **kw: Any) -> subprocess.CompletedProcess:
    log("$ " + " ".join(str(a) for a in argv))
    return subprocess.run([str(a) for a in argv], cwd=str(cwd), check=check, text=True, encoding="utf-8", **kw)


def capture(argv: List[str], cwd: Path = ROOT) -> Optional[str]:
    try:
        r = subprocess.run([str(a) for a in argv], cwd=str(cwd), capture_output=True, text=True, encoding="utf-8", timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def stats(samples: List[float]) -> Dict[str, Any]:
    s = sorted(samples)
    n = len(s)
    p90 = s[max(0, math.ceil(0.9 * n) - 1)]
    return {"n": n, "median": round(statistics.median(s), 3), "p90": round(p90, 3),
            "min": round(s[0], 3), "max": round(s[-1], 3), "mean": round(statistics.fmean(s), 3)}


def file_size(p: Path) -> Dict[str, Any]:
    data = p.read_bytes()
    gz = gzip.compress(data, compresslevel=9, mtime=0)
    return {"path": str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else p.name,
            "bytes": len(data), "MB": round(len(data) / MB, 3), "MiB": round(len(data) / 2**20, 3),
            "gzip9_bytes": len(gz), "gzip9_MB": round(len(gz) / MB, 3),
            "sha256": hashlib.sha256(data).hexdigest()}


LOAD_SAMPLES: List[float] = []


def sample_load() -> None:
    la = loadavg()
    if la:
        LOAD_SAMPLES.append(la[0])


def time_cmd(argv: List[str], n: int, warmup: int, cwd: Path = ROOT) -> Dict[str, Any]:
    """Wall-clock of a whole process run, spawn to exit, measured from Python.

    On POSIX it also records the child's CPU time (user + sys, from wait4). The engine is
    single-threaded for these inputs, so CPU time is close to what wall-clock would be on an
    idle machine and is much less sensitive to other load on the host.
    """
    sample_load()

    def once() -> tuple:
        with tempfile.TemporaryFile() as errf:  # a file, not a pipe: never blocks the child
            t0 = time.perf_counter()
            p = subprocess.Popen([str(a) for a in argv], cwd=str(cwd), stdin=subprocess.DEVNULL,
                                 stdout=subprocess.DEVNULL, stderr=errf)
            cpu = None
            if hasattr(os, "wait4"):
                _, status, ru = os.wait4(p.pid, 0)
                dt = (time.perf_counter() - t0) * 1000.0
                code = os.waitstatus_to_exitcode(status)
                p.returncode = code
                cpu = (ru.ru_utime + ru.ru_stime) * 1000.0
            else:
                code = p.wait()
                dt = (time.perf_counter() - t0) * 1000.0
            if code != 0:
                errf.seek(0)
                raise RuntimeError(f"{argv} exited {code}: {errf.read().decode(errors='replace')[:400]}")
        return dt, cpu
    for _ in range(warmup):
        once()
    runs = [once() for _ in range(n)]
    out = stats([r[0] for r in runs])
    out["median_ms"] = out["median"]
    out["p90_ms"] = out["p90"]
    if runs[0][1] is not None:
        out["cpu_ms"] = stats([r[1] for r in runs])
    out["argv"] = [Path(a).name if os.path.isabs(str(a)) else str(a) for a in argv]
    return out


def peak_rss_mb(argv: List[str], cwd: Path) -> Optional[float]:
    """Peak resident set size of one child process (POSIX only; None on Windows)."""
    if not hasattr(os, "wait4"):
        return None
    p = subprocess.Popen([str(a) for a in argv], cwd=str(cwd), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    _, status, ru = os.wait4(p.pid, 0)
    p.returncode = os.waitstatus_to_exitcode(status) if hasattr(os, "waitstatus_to_exitcode") else status
    if p.returncode != 0:
        raise RuntimeError(f"{argv} exited {p.returncode}")
    # macOS reports bytes, Linux reports KiB.
    maxrss = ru.ru_maxrss if sys.platform == "darwin" else ru.ru_maxrss * 1024
    return round(maxrss / MB, 2)


def loadavg() -> Optional[List[float]]:
    """1/5/15-minute load average (POSIX). High values mean the timings below are pessimistic."""
    try:
        return [round(x, 2) for x in os.getloadavg()]
    except (AttributeError, OSError):
        return None


def cpu_idle_pct() -> Optional[float]:
    """Whole-machine idle CPU share over ~1 s (macOS via top, Linux via /proc/stat)."""
    try:
        if sys.platform == "darwin":
            out = subprocess.run(["top", "-l", "2", "-n", "0", "-s", "1"], capture_output=True, text=True, encoding="utf-8",
                                 timeout=20).stdout
            idle = re.findall(r"([0-9.]+)% idle", out)
            return float(idle[-1]) if idle else None
        if sys.platform.startswith("linux"):
            def snap() -> List[int]:
                return [int(x) for x in Path("/proc/stat").read_text().splitlines()[0].split()[1:]]
            a = snap()
            time.sleep(1)
            b = snap()
            d = [y - x for x, y in zip(a, b)]
            return round(100.0 * (d[3] + d[4]) / max(1, sum(d)), 1)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    return None


def get_path(d: Dict[str, Any], dotted: str) -> Any:
    cur: Any = d
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


# ---------------------------------------------------------------------------
# MCP client (stdio, newline-delimited JSON-RPC 2.0)
# ---------------------------------------------------------------------------
class Mcp:
    def __init__(self, argv: List[str], cwd: Path) -> None:
        self.p = subprocess.Popen([str(a) for a in argv], cwd=str(cwd), stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        self.next_id = 1

    def call_raw(self, method: str, params: Dict[str, Any]) -> bytes:
        msg = {"jsonrpc": "2.0", "id": self.next_id, "method": method, "params": params}
        self.next_id += 1
        assert self.p.stdin and self.p.stdout
        self.p.stdin.write((json.dumps(msg) + "\n").encode())
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError(f"MCP server closed the pipe on {method}")
        return line

    def call(self, method: str, params: Dict[str, Any]) -> Dict[str, Any]:
        return json.loads(self.call_raw(method, params))

    def tool(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        resp = self.call("tools/call", {"name": name, "arguments": args})
        if "error" in resp or resp.get("result", {}).get("isError"):
            raise RuntimeError(f"MCP tool {name} failed: {json.dumps(resp)[:400]}")
        return resp

    def close(self) -> None:
        try:
            assert self.p.stdin
            self.p.stdin.close()
            self.p.wait(timeout=10)
        except Exception:
            self.p.kill()


def mcp_tools_tokens(argv: List[str], cwd: Path, enc: Any) -> Dict[str, Any]:
    m = Mcp(argv, cwd)
    try:
        m.call("initialize", {"protocolVersion": "2024-11-05", "capabilities": {},
                              "clientInfo": {"name": "sculta-bench", "version": "1"}})
        raw = m.call_raw("tools/list", {})
    finally:
        m.close()
    text = raw.decode().rstrip("\n")
    tools = json.loads(text)["result"]["tools"]
    return {
        "tools": [t["name"] for t in tools],
        "tools_list_response": len(enc.encode(text)),
        "tools_array_compact": len(enc.encode(json.dumps(tools, separators=(",", ":"), ensure_ascii=False))),
        "tools_array_pydefault": len(enc.encode(json.dumps(tools))),
        "tools_array_canonical": len(enc.encode(json.dumps(tools, separators=(",", ":"), sort_keys=True, ensure_ascii=False))),
        "tools_canonical_sha256": hashlib.sha256(
            json.dumps(tools, separators=(",", ":"), sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
        "response_bytes": len(raw),
        "response_sha256": hashlib.sha256(raw).hexdigest(),
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def environment(npm_version: Optional[str]) -> Dict[str, Any]:
    cpu = platform.processor() or None
    if sys.platform == "darwin":
        cpu = capture(["sysctl", "-n", "machdep.cpu.brand_string"]) or cpu
    elif sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.lower().startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
        except OSError:
            pass
    elif os.name == "nt":
        cpu = os.environ.get("PROCESSOR_IDENTIFIER", cpu)
    import tiktoken  # noqa: PLC0415
    status = capture(["git", "status", "--porcelain", "--untracked-files=no"])
    return {
        "os": platform.system(), "os_release": platform.release(), "os_version": platform.version(),
        "machine": platform.machine(), "cpu": cpu, "cpu_count": os.cpu_count(),
        "python": platform.python_version(), "tiktoken": tiktoken.__version__, "encoding": ENCODING,
        "rustc": capture(["rustc", "-vV"]), "cargo": capture(["cargo", "-V"]),
        "node": capture(["node", "--version"]), "npm": capture([shutil.which("npm") or "npm", "--version"]),
        "git_commit": capture(["git", "rev-parse", "HEAD"]),
        "git_dirty_tracked_files": bool(status) if status is not None else None,
        "workspace_version": re.search(r'^version\s*=\s*"([^"]+)"', (ROOT / "Cargo.toml").read_text(), re.M).group(1),
        "npm_package": f"{NPM_PACKAGE}@{npm_version}" if npm_version else None,
        "ci": bool(os.environ.get("CI")), "github_runner": os.environ.get("RUNNER_NAME"),
        "utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "loadavg_start": loadavg(),
    }


def build(args: argparse.Namespace, res: Dict[str, Any]) -> None:
    if args.skip_build:
        res["build"] = {"skipped": True}
        return
    b: Dict[str, Any] = {}
    for label, argv in [
        ("release", ["cargo", "build", "--locked", "--release"]),
        ("static-release", ["cargo", "build", "--locked", "--profile", "static-release", "-p", "sculta-cli", "-p", "sculta-mcp"]),
        ("perf_bench", ["cargo", "build", "--locked", "--release", "-p", "sculta-core", "--example", "perf_bench"]),
    ]:
        t0 = time.perf_counter()
        run(argv)
        b[label] = {"argv": argv, "seconds": round(time.perf_counter() - t0, 1)}
    if not args.skip_wasm_build:
        argv = ["cargo", "build", "--locked", "--profile", "wasm-release", "--target", "wasm32-unknown-unknown", "-p", "sculta-wasm"]
        r = run(argv, check=False)
        b["wasm-release"] = {"argv": argv, "ok": r.returncode == 0}
    res["build"] = b


def measure_sizes(args: argparse.Namespace, res: Dict[str, Any]) -> None:
    sizes: Dict[str, Any] = {"native": {}, "wasm": {}}
    for prof in ("release", "static-release"):
        sizes["native"][prof] = {}
        for name in ("sculta", "sculta-mcp"):
            p = ROOT / "target" / prof / f"{name}{EXE}"
            if p.exists():
                sizes["native"][prof][name] = file_size(p)
    sizes["wasm"]["committed"] = file_size(ROOT / "wasm" / "sculta.wasm")
    built = ROOT / "target" / "wasm32-unknown-unknown" / "wasm-release" / "sculta_wasm.wasm"
    if built.exists() and not args.skip_wasm_build:
        sizes["wasm"]["source_build_no_wasm_opt"] = file_size(built)
        wasm_opt = shutil.which("wasm-opt")
        if wasm_opt:
            out = ROOT / "target" / "bench-reproduce" / "sculta.opt.wasm"
            out.parent.mkdir(parents=True, exist_ok=True)
            run([wasm_opt, "-Oz", "--enable-bulk-memory", "--enable-sign-ext", "--enable-mutable-globals",
                 "--enable-nontrapping-float-to-int", built, "-o", out])
            sizes["wasm"]["source_build_wasm_opt"] = file_size(out)
            sizes["wasm"]["wasm_opt"] = capture([wasm_opt, "--version"])
        else:
            sizes["wasm"]["wasm_opt"] = None
    res["sizes"] = sizes


def fetch_npm(version: str, workdir: Path, res: Dict[str, Any]) -> Optional[Path]:
    npm = shutil.which("npm")
    if not npm:
        res["npm"] = {"skipped": "npm not found"}
        return None
    dest = workdir / "npm"
    dest.mkdir(parents=True, exist_ok=True)
    r = run([npm, "pack", f"{NPM_PACKAGE}@{version}", "--json", "--pack-destination", dest], capture_output=True)
    info = json.loads(r.stdout)[0]
    tgz = dest / info["filename"]
    with tarfile.open(tgz) as tf:
        if hasattr(tarfile, "data_filter"):
            tf.extractall(dest, filter="data")
        else:  # pragma: no cover - Python < 3.12
            tf.extractall(dest)
    pkg = dest / "package"
    res["npm"] = {
        "package": f"{NPM_PACKAGE}@{info['version']}", "integrity": info.get("integrity"),
        "tarball_bytes": info.get("size"), "tarball_MB": round(info.get("size", 0) / MB, 3),
        "unpacked_bytes": info.get("unpackedSize"), "unpacked_MB": round(info.get("unpackedSize", 0) / MB, 3),
        "files": info.get("entryCount"),
        "wasm": file_size(pkg / "wasm" / "sculta.wasm"),
    }
    res["npm"]["wasm"]["path"] = f"{NPM_PACKAGE}@{info['version']}/wasm/sculta.wasm"
    res["npm"]["wasm_identical_to_committed"] = (
        res["npm"]["wasm"]["sha256"] == res["sizes"]["wasm"]["committed"]["sha256"])
    return pkg


def measure_tokens(res: Dict[str, Any], sculta: Path, mcp: Path, npm_pkg: Optional[Path], tmp: Path) -> None:
    import tiktoken  # noqa: PLC0415
    enc = tiktoken.get_encoding(ENCODING)
    t: Dict[str, Any] = {}
    t["mcp_native"] = mcp_tools_tokens([mcp], tmp, enc)
    node = shutil.which("node")
    if node:
        t["mcp_wasm_repo"] = mcp_tools_tokens([node, ROOT / "bin" / "sculta-mcp.mjs"], tmp, enc)
        if npm_pkg:
            t["mcp_wasm_npm"] = mcp_tools_tokens([node, npm_pkg / "bin" / "sculta-mcp.mjs"], tmp, enc)
        # Native (serde) sorts object keys, the JS server keeps insertion order, so the raw
        # responses differ in byte order. Parity is judged on key-sorted compact JSON.
        t["mcp_parity_delta"] = abs(t["mcp_native"]["tools_array_canonical"] - t["mcp_wasm_repo"]["tools_array_canonical"])
        t["mcp_parity_raw_delta"] = abs(t["mcp_native"]["tools_list_response"] - t["mcp_wasm_repo"]["tools_list_response"])
        t["mcp_parity_identical_schema"] = (
            t["mcp_native"]["tools_canonical_sha256"] == t["mcp_wasm_repo"]["tools_canonical_sha256"])
    spec = subprocess.run([sculta, "spec"], capture_output=True, text=True, encoding="utf-8", check=True).stdout
    t["spec"] = len(enc.encode(spec))
    t["spec_bytes"] = len(spec.encode())
    if node:
        spec_wasm = subprocess.run([node, ROOT / "bin" / "sculta.mjs", "spec"], capture_output=True, text=True, encoding="utf-8",
                                   check=True, cwd=str(tmp)).stdout
        t["spec_wasm_repo"] = len(enc.encode(spec_wasm))
    for topic in ("deform", "curves", "uv", "remesh", "scene"):
        r = subprocess.run([sculta, "spec", "--topic", topic], capture_output=True, text=True, encoding="utf-8")
        if r.returncode == 0:
            t.setdefault("spec_topics", {})[topic] = len(enc.encode(r.stdout))
    # The AGENTS.md section 2 command, verbatim, on the committed flange input.
    diag = subprocess.run(agents_example_argv(sculta, tmp), capture_output=True, text=True, encoding="utf-8", check=True, cwd=str(tmp))
    t["eval_diagnostic_flange"] = len(enc.encode(diag.stdout))
    t["eval_diagnostic_flange_text"] = diag.stdout
    res["tokens"] = t


def agents_example_argv(sculta: Path, tmp: Path) -> List[Any]:
    return [sculta, "eval", "--strict", "--critique", "--scene", "--out", tmp / "part.glb",
            "--render", tmp / "preview.png", "--draw", tmp / "blueprint.svg", INPUTS / "flange.sculta"]


def measure_timing(args: argparse.Namespace, res: Dict[str, Any], sculta: Path, npm_pkg: Optional[Path], tmp: Path) -> None:
    n, w = args.n, args.warmup
    cli: Dict[str, Any] = {}
    flange = INPUTS / "flange.sculta"
    cli["process_floor_version"] = time_cmd([sculta, "--version"], n, w, cwd=tmp)
    cli["eval_only_flange"] = time_cmd([sculta, "eval", "--strict", flange], n, w, cwd=tmp)
    cli["eval_glb_flange"] = time_cmd([sculta, "eval", "--strict", "--out", tmp / "f.glb", flange], n, w, cwd=tmp)
    cli["render_flange_quad512"] = time_cmd([sculta, "render", "--out", tmp / "r.png", flange], n, w, cwd=tmp)
    cli["agents_example_full"] = time_cmd(agents_example_argv(sculta, tmp), n, w, cwd=tmp)
    canon = sorted(INPUTS.glob("canonical_*.sculta"))
    per: Dict[str, Any] = {}
    for f in canon:
        name = f.stem.replace("canonical_", "")
        per[name] = time_cmd([sculta, "eval", "--strict", "--out", tmp / f"{name}.glb", f], n, w, cwd=tmp)
    cli["canonical12"] = per
    cli["canonical12_sum_of_medians_ms"] = round(sum(v["median"] for v in per.values()), 2)
    cli["canonical12_per_mesh_ms"] = round(cli["canonical12_sum_of_medians_ms"] / len(per), 2)
    cli["canonical12_median_ms_each"] = [v["median"] for v in per.values()]
    if all("cpu_ms" in v for v in per.values()):
        cli["canonical12_cpu_sum_of_medians_ms"] = round(sum(v["cpu_ms"]["median"] for v in per.values()), 2)
        cli["canonical12_cpu_median_ms_each"] = [v["cpu_ms"]["median"] for v in per.values()]
    node = shutil.which("node")
    if node and npm_pkg:
        nn = max(5, n // 3)
        cli["npm_wasm_eval_glb_flange"] = time_cmd(
            [node, npm_pkg / "bin" / "sculta.mjs", "eval", "--strict", "--out", "fw.glb", flange], nn, w, cwd=tmp)
    res.setdefault("timing", {})["cli"] = cli


def measure_mcp_warm(args: argparse.Namespace, res: Dict[str, Any], mcp: Path, tmp: Path) -> None:
    """Round-trip latency inside one long-lived MCP session (no process start)."""
    code = (INPUTS / "flange.sculta").read_text()
    m = Mcp([mcp], tmp)
    out: Dict[str, Any] = {}
    try:
        m.call("initialize", {"protocolVersion": "2024-11-05", "capabilities": {},
                              "clientInfo": {"name": "sculta-bench", "version": "1"}})
        evals, internal, exports = [], [], []
        for i in range(args.warmup + args.n):
            t0 = time.perf_counter()
            r = m.tool("eval", {"code": code, "strict": True})
            dt = (time.perf_counter() - t0) * 1000
            text = r["result"]["content"][0]["text"]
            if i == 0:  # first eval in a fresh session: the full "+flange" diff an agent sees
                import tiktoken  # noqa: PLC0415
                res["tokens"]["mcp_eval_flange"] = len(tiktoken.get_encoding(ENCODING).encode(text))
                res["tokens"]["mcp_eval_flange_text"] = text
            mm = re.search(r"\[([0-9.]+)ms\]", text)
            if i >= args.warmup:
                evals.append(dt)
                if mm:
                    internal.append(float(mm.group(1)))
        export_internal = []
        for i in range(args.warmup + args.n):
            p = tmp / f"warm_{i}.png"
            t0 = time.perf_counter()
            r = m.tool("export", {"path": str(p)})
            dt = (time.perf_counter() - t0) * 1000
            mm = re.search(r"\[([0-9.]+)ms\]", r["result"]["content"][0]["text"])
            if i >= args.warmup:
                exports.append(dt)
                if mm:
                    export_internal.append(float(mm.group(1)))
        out["eval_roundtrip_ms"] = stats(evals)
        if internal:
            out["eval_reported_ms"] = stats(internal)
        out["export_png_quad512_roundtrip_ms"] = stats(exports)
        if export_internal:
            out["export_png_quad512_reported_ms"] = stats(export_internal)
        # Fused call: one eval writes every requested output.
        fused = [tmp / f"fused.{ext}" for ext in ("glb", "stl", "svg", "png")]
        for f in fused:
            if f.exists():
                f.unlink()
        m.tool("eval", {"code": code, "strict": True, "out": [str(f) for f in fused]})
        written = [f.name for f in fused if f.exists() and f.stat().st_size > 0]
        res["mcp_fused"] = {"outputs_requested": [f.name for f in fused], "outputs_written": written,
                            "calls_needed": 1 if len(written) == len(fused) else None}
    finally:
        m.close()
    res.setdefault("timing", {})["mcp_warm"] = out


PERF_KEYS = {
    "render_512px_ms": (re.compile(r"render_512px:\s+([0-9.]+) us"), 1e-3),
    "write_glb_ms": (re.compile(r"write_glb:\s+([0-9.]+) us"), 1e-3),
    "total_suite_ms": (re.compile(r"TOTAL SUITE SCORE \(lower is better\): ([0-9.]+) ms"), 1.0),
    "flange_batch_5h_ms": (re.compile(r"flange_batch_5h\s+([0-9.]+) ms"), 1.0),
    "flange_plate_seq_ms": (re.compile(r"flange_plate\s+([0-9.]+) ms"), 1.0),
}


def measure_perf_bench(args: argparse.Namespace, res: Dict[str, Any]) -> None:
    exe = ROOT / "target" / "release" / "examples" / f"perf_bench{EXE}"
    if not exe.exists():
        res.setdefault("timing", {})["perf_bench"] = {"skipped": "perf_bench example not built"}
        return
    runs: Dict[str, List[float]] = {k: [] for k in PERF_KEYS}
    for _ in range(args.perf_runs):
        sample_load()
        out = subprocess.run([exe], capture_output=True, text=True, encoding="utf-8", check=True, cwd=str(ROOT)).stdout
        for k, (rx, scale) in PERF_KEYS.items():
            mm = rx.search(out)
            if mm:
                runs[k].append(float(mm.group(1)) * scale)
    pb: Dict[str, Any] = {"runs": args.perf_runs,
                          "note": "each run reports its own internal median (render: 10 iters + 1 warmup; "
                                  "pipelines: median of 3); figures here are the median across runs"}
    for k, v in runs.items():
        if v:
            pb[k] = stats(v)
    res.setdefault("timing", {})["perf_bench"] = pb


def measure_png_and_rss(res: Dict[str, Any], sculta: Path, tmp: Path) -> None:
    kb = []
    files = [INPUTS / "flange.sculta"] + sorted(INPUTS.glob("canonical_*.sculta"))
    sizes: Dict[str, float] = {}
    for f in files:
        p = tmp / f"png_{f.stem}.png"
        subprocess.run([sculta, "render", "--out", p, f], check=True, capture_output=True, cwd=str(tmp))
        sizes[f.stem] = round(p.stat().st_size / KB, 1)
        kb.append(sizes[f.stem])
    res["png_sizes"] = {"quad512_kb": kb, "by_input_kb": sizes, "min_kb": min(kb), "max_kb": max(kb)}
    rss = {
        "eval_glb_flange_mb": peak_rss_mb([sculta, "eval", "--strict", "--out", tmp / "x.glb", INPUTS / "flange.sculta"], tmp),
        "agents_example_full_mb": peak_rss_mb(agents_example_argv(sculta, tmp), tmp),
    }
    res["rss"] = rss


def check(rule: str, v: Any, measured: Any) -> bool:
    vals = measured if isinstance(measured, list) else [measured]
    if rule == "approx":
        return all(abs(x - v) <= 0.10 * v for x in vals)
    if rule == "le":
        return all(x <= v for x in vals)
    if rule == "le_approx":
        return all(x <= v * 1.10 for x in vals)
    if rule == "range":
        return all(v[0] <= x <= v[1] for x in vals)
    raise ValueError(rule)


def host_overloaded(res: Dict[str, Any]) -> bool:
    """True when the 1-minute load average exceeded the CPU count while timing ran, or the
    machine had under 10% idle CPU just before or after timing."""
    cpus = res["env"].get("cpu_count") or 1
    idle = [res["env"].get(k) for k in ("cpu_idle_pct_before_timing", "cpu_idle_pct_after_timing")]
    busy = any(i is not None and i < 10.0 for i in idle)
    return busy or (bool(LOAD_SAMPLES) and max(LOAD_SAMPLES) > cpus)


def judge(res: Dict[str, Any]) -> List[Dict[str, Any]]:
    overloaded = host_overloaded(res)
    out = []
    for c in CLAIMS:
        raw = get_path(res, c["metric"])
        measured: Any = raw
        row: Dict[str, Any] = dict(c)
        if raw is None:
            verdict = "not measured"
        else:
            if c["unit"] == "MB" and c["metric"].endswith("bytes"):
                measured = round(raw / MB, 3)
            verdict = "PASS" if check(c["rule"], c["value"], measured) else "FAIL"
            if c["unit"] == "ms" and overloaded:
                # Wall-clock on a saturated host says nothing about the claim either way.
                verdict = "INCONCLUSIVE (host overloaded)"
        if c.get("cpu_metric"):
            cpu = get_path(res, c["cpu_metric"])
            row["measured_cpu"] = cpu
            if cpu is not None:
                row["verdict_cpu"] = "PASS" if check(c["rule"], c["value"], cpu) else "FAIL"
        row["measured"] = measured
        row["verdict"] = verdict
        if c.get("original") and raw is not None:
            o = c["original"]
            row["original_verdict"] = "PASS" if check(o["rule"], o["value"], measured) else "FAIL"
        out.append(row)
    return out


def fmt_value(v: Any) -> str:
    if isinstance(v, list):
        if len(v) == 2 and all(isinstance(x, (int, float)) for x in v) and len(v) == 2:
            return f"{v[0]}-{v[1]}"
        return f"{min(v)}-{max(v)}"
    return str(v)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-n", type=int, default=30, help="timed repetitions per CLI/MCP case (default 30)")
    ap.add_argument("--warmup", type=int, default=3, help="untimed warmup runs per case (default 3)")
    ap.add_argument("--perf-runs", type=int, default=5, help="runs of the in-process perf_bench example (default 5)")
    ap.add_argument("--npm-version", default=DEFAULT_NPM_VERSION,
                    help=f"published {NPM_PACKAGE} version to download and measure, or 'none' (default {DEFAULT_NPM_VERSION})")
    ap.add_argument("--skip-build", action="store_true", help="reuse existing target/ binaries")
    ap.add_argument("--skip-wasm-build", action="store_true", help="do not build sculta-wasm from source")
    ap.add_argument("--out", type=Path, default=None,
                    help="results JSON path (default bench/results/reproduce/<os>-<arch>.json)")
    args = ap.parse_args()

    try:
        import tiktoken  # noqa: F401, PLC0415
    except ImportError:
        log(f"tiktoken is missing: pip install tiktoken=={TIKTOKEN_PIN}  (or run bench/reproduce.sh)")
        return 2
    if tiktoken.__version__ != TIKTOKEN_PIN:
        log(f"warning: tiktoken {tiktoken.__version__} != pinned {TIKTOKEN_PIN}; o200k counts should not change, "
            "but the result records the version used")

    npm_version = None if args.npm_version.lower() == "none" else args.npm_version
    res: Dict[str, Any] = {"schema": SCHEMA_VERSION, "env": environment(npm_version),
                           "config": {"n": args.n, "warmup": args.warmup, "perf_runs": args.perf_runs}}
    build(args, res)
    sculta = ROOT / "target" / "release" / f"sculta{EXE}"
    mcp = ROOT / "target" / "release" / f"sculta-mcp{EXE}"
    for p in (sculta, mcp):
        if not p.exists():
            log(f"missing {p}; run without --skip-build")
            return 2
    measure_sizes(args, res)
    work = ROOT / "target" / "bench-reproduce"
    work.mkdir(parents=True, exist_ok=True)
    npm_pkg = None
    if npm_version:
        npm_pkg = fetch_npm(npm_version, work, res)
    res["env"]["cpu_idle_pct_before_timing"] = cpu_idle_pct()
    with tempfile.TemporaryDirectory(prefix="sculta-bench-") as td:
        tmp = Path(td)
        measure_tokens(res, sculta, mcp, npm_pkg, tmp)
        measure_png_and_rss(res, sculta, tmp)
        measure_timing(args, res, sculta, npm_pkg, tmp)
        measure_mcp_warm(args, res, mcp, tmp)
    measure_perf_bench(args, res)
    res["env"]["loadavg_end"] = loadavg()
    res["env"]["cpu_idle_pct_after_timing"] = cpu_idle_pct()
    res["env"]["load_1min_samples_during_timing"] = LOAD_SAMPLES
    res["env"]["host_overloaded_during_timing"] = host_overloaded(res)
    res["claims"] = judge(res)
    res["not_reproduced"] = NOT_REPRODUCED

    machine = platform.machine().lower().replace("amd64", "x86_64").replace("aarch64", "arm64")
    osname = {"darwin": "macos", "win32": "windows"}.get(sys.platform, "linux" if sys.platform.startswith("linux") else sys.platform)
    out = args.out or ROOT / "bench" / "results" / "reproduce" / f"{osname}-{machine}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n| Claim | Claimed | Measured | Verdict | Originally claimed | Original verdict | CPU time (verdict) |")
    print("|---|---:|---:|---|---|---|---|")
    for c in res["claims"]:
        m = fmt_value(c["measured"]) if c["measured"] is not None else "-"
        cpu = (f"{fmt_value(c['measured_cpu'])} ms ({c.get('verdict_cpu')})"
               if c.get("measured_cpu") is not None else "")
        orig = c.get("original", {}).get("text", "")
        print(f"| {c['claim']} | {fmt_value(c['value'])} {c['unit']} | {m} {c['unit']} | {c['verdict']} | "
              f"{orig} | {c.get('original_verdict', '')} | {cpu} |")
    counts: Dict[str, int] = {}
    for c in res["claims"]:
        counts[c["verdict"]] = counts.get(c["verdict"], 0) + 1
    print(f"\n{counts}  load(1m) during timing: max {max(LOAD_SAMPLES) if LOAD_SAMPLES else 'n/a'} "
          f"on {res['env']['cpu_count']} CPUs. Results: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
