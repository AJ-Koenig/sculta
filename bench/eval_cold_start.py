#!/usr/bin/env python3
"""Cold-start benchmark: Sculta-Pipe vs headless Blender bpy, with no skill file and no injected spec.

Each episode gives an agent ONE tool (`bash`) and a held-out prop from `bench/cold_start_props.py`.
The Sculta arm is told only to write a Sculta-Pipe script and run `sculta eval --strict < model.sculta`;
the bpy arm is told to write a bpy script that exports model.glb and run it with `blender`. Whatever the
agent learns about either tool it learns from the CLI (`--help`, `spec`, error text), and every token of
that is counted.

Measured per episode (see `docs/COLD_START_BENCHMARK.md` for the write-up):
  - first-try pass   the agent's FIRST build (first `sculta eval` / `blender` run) passes `bench/verify.py`
  - pass within 3    one of the first 3 builds passes
  - total tokens     prompt + completion over every API call until pass / give-up, so help/spec reads,
                     tool output and error text are all included (they are re-sent as prompt tokens)
Every first attempt is logged verbatim, plus every build's stdout/stderr, under the run's `transcripts/`.

Commands (run from the repo root):
  python3 bench/eval_cold_start.py --self-test                         # offline, no API key, no spend
  python3 bench/eval_cold_start.py --plan  --models m1,m2 --reps 1     # print job count, spend nothing
  python3 bench/eval_cold_start.py --run   --models m1,m2 --reps 1 --sculta-bin PATH --tag NAME
  python3 bench/eval_cold_start.py --report bench/results/cold_start/NAME

Safety: every bash command the model writes runs under macOS `sandbox-exec` with network denied and
writes confined to the episode's scratch directory (and the harness log directory).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parent
sys.path.insert(0, str(BENCH))

import tiktoken  # noqa: E402

from cold_start_props import PROP_BY_ID, PROPS, REF_DIR, Prop, committed_digest, props_digest  # noqa: E402
from tasks import BLENDER_BIN, EXPORT_FOOTER, HEADER_BPY  # noqa: E402
from verify import verify_mesh  # noqa: E402

ENC = tiktoken.get_encoding("o200k_base")
ARMS = ("sculta", "bpy")
MAX_ATTEMPTS = 3          # builds graded per episode ("pass within 3 turns")
MAX_TOOL_CALLS = 16       # hard cap on bash calls per episode
MAX_API_CALLS = 20        # hard cap on model calls per episode
MAX_NUDGES = 2            # "you have not built anything yet" reminders
TOOL_TIMEOUT_S = 120
TOOL_OUTPUT_CAP = 12_000  # chars of bash output returned to the model per call
DEFAULT_SCULTA_BIN = ROOT / "target/release/sculta"
WRITE_LOCK = threading.Lock()
BLENDER_SEM = threading.Semaphore(2)  # at most 2 Blender processes at once


def toks(text: str) -> int:
    return len(ENC.encode(text or "", disallowed_special=()))


# ----------------------------------------------------------------------------- prompts

SYSTEM_PROMPT = (
    "You are a coding agent with a `bash` tool. Your working directory is an empty scratch folder. "
    "Do the task, then reply DONE."
)

USER_SUFFIX = {
    "sculta": (
        "Build this with Sculta-Pipe, the scripting language of the `sculta` command-line tool (already on PATH). "
        "Write the script to model.sculta and run it with `sculta eval --strict < model.sculta`. "
        "The grader exports your result with `sculta eval --strict --out model.glb < model.sculta`. "
        "Reply DONE when the model is finished."
    ),
    "bpy": (
        "Build this with a headless Blender Python (bpy) script; Blender 5.3 is on PATH as `blender`. "
        "Write the script to model.py and run it with `blender --background --factory-startup --python model.py`. "
        "The script must export the finished solid to model.glb in the current directory "
        "(glTF binary, Z-up: export_yup=False); the grader reads that file. "
        "Reply DONE when the model is finished."
    ),
}


def user_prompt(arm: str, prop: Prop) -> str:
    return f"{prop.prompt}\n\n{USER_SUFFIX[arm]}"


BASH_TOOL = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Run a bash command in the working directory and return its combined stdout and stderr.",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string", "description": "The command to run."}},
            "required": ["command"],
        },
    },
}


# ----------------------------------------------------------------------------- sandboxed bash + shims

SCULTA_SHIM = r'''#!{py}
import json, os, subprocess, sys, time
REAL = {real!r}
LOG = {log!r}
VALUE_FLAGS = {{"--out", "-o", "--render", "--view", "--size", "--draw", "--unit", "-u", "--profile", "--allow-import-dir",
               "--pivot", "--smooth", "--dialect", "--camera", "--contact-tolerance", "--topic"}}
argv = sys.argv[1:]
rec = {{"t": time.time(), "argv": argv, "cwd": os.getcwd()}}
stdin_data = None
if argv and argv[0] == "eval":
    pos, skip = [], False
    for a in argv[1:]:
        if skip:
            skip = False
            continue
        if a in VALUE_FLAGS:
            skip = True
            continue
        if a.startswith("-") and a != "-":
            continue
        pos.append(a)
    src = pos[-1] if pos else "-"
    rec["src"] = src
    rec["help"] = any(a in ("--help", "-h", "help") for a in argv[1:])
    try:
        rec["deliverable"] = open("model.sculta", encoding="utf-8", errors="replace").read()
    except OSError:
        rec["deliverable"] = None
    if src == "-":
        stdin_data = sys.stdin.read()
        rec["script"] = stdin_data
    else:
        try:
            rec["script"] = open(src, encoding="utf-8", errors="replace").read()
        except OSError as e:
            rec["script"] = None
            rec["script_error"] = str(e)
    rec["kind"] = "eval"
else:
    rec["kind"] = "other"
kw = {{"input": stdin_data}} if stdin_data is not None else {{}}
p = subprocess.run([REAL] + argv, capture_output=True, text=True, **kw)
rec.update(rc=p.returncode, stdout=p.stdout, stderr=p.stderr)
os.makedirs(LOG, exist_ok=True)
with open(os.path.join(LOG, "calls.jsonl"), "a") as f:
    f.write(json.dumps(rec) + "\n")
sys.stdout.write(p.stdout)
sys.stderr.write(p.stderr)
sys.exit(p.returncode)
'''

BLENDER_SHIM = r'''#!{py}
import json, os, shutil, subprocess, sys, time
REAL = {real!r}
LOG = {log!r}
argv = sys.argv[1:]
rec = {{"t": time.time(), "argv": argv, "cwd": os.getcwd(), "kind": "other"}}
for i, a in enumerate(argv):
    if a in ("--python", "-P") and i + 1 < len(argv):
        rec["kind"] = "build"
        rec["pyfile"] = argv[i + 1]
        try:
            rec["script"] = open(argv[i + 1], encoding="utf-8", errors="replace").read()
        except OSError as e:
            rec["script"] = None
            rec["script_error"] = str(e)
    if a == "--python-expr" and i + 1 < len(argv):
        rec["kind"] = "build"
        rec["script"] = argv[i + 1]
glb = os.path.join(os.getcwd(), "model.glb")
before = os.path.getmtime(glb) if os.path.exists(glb) else None
p = subprocess.run([REAL] + argv, capture_output=True, text=True)
after = os.path.getmtime(glb) if os.path.exists(glb) else None
rec.update(rc=p.returncode, stdout=p.stdout, stderr=p.stderr)
os.makedirs(LOG, exist_ok=True)
if rec["kind"] == "build" and after is not None and after != before:
    snap = os.path.join(LOG, "glb_%d.glb" % int(time.time() * 1e6))
    shutil.copyfile(glb, snap)
    rec["glb"] = snap
with open(os.path.join(LOG, "calls.jsonl"), "a") as f:
    f.write(json.dumps(rec) + "\n")
sys.stdout.write(p.stdout)
sys.stderr.write(p.stderr)
sys.exit(p.returncode)
'''


def sandbox_profile(writable: Sequence[Path], readable: Sequence[Path], hidden: Sequence[Path],
                    write_only: Sequence[Path] = ()) -> str:
    """Seatbelt profile: no network; writes only to `writable`; nothing under /Users (the repo, its docs, the
    user's files) or `hidden` (the harness scratch root: other episodes, grader state) is readable, except
    `readable`. In SBPL the last matching rule wins, so the re-allows come after the denies."""
    def sp(ps: Sequence[Any]) -> str:
        out = []
        for p in ps:
            rp = os.path.realpath(p)
            out.append(f'(subpath "{rp}")')
            out.append(f'(subpath "/System/Volumes/Data{rp}")')  # the same files through the data-volume firmlink
        return " ".join(out)

    hide = ["/Users", *hidden, tempfile.gettempdir(), "/private/tmp/claude-501"]
    ancestors = sorted({str(a) for w in list(writable) + list(write_only) for a in Path(os.path.realpath(w)).parents
                        if str(a) != "/"})

    def lit(ps: Sequence[str]) -> str:
        return " ".join(f'(literal "{p}") (literal "/System/Volumes/Data{p}")' for p in ps)
    own_w = list(writable) + list(write_only)
    return (
        "(version 1)\n(allow default)\n(deny network*)\n(allow network* (local unix))\n"
        "(deny file-write*)\n"
        '(allow file-write* (subpath "/private/tmp") (subpath "/private/var/folders") (literal "/dev/null") '
        '(literal "/dev/tty") (literal "/dev/dtracehelper") (subpath "/dev/fd"))\n'
        f"(deny file-write* {sp(hide)})\n"
        f"(allow file-write* {sp(own_w)})\n"
        f"(deny file-read* {sp(hide)})\n"
        f"(allow file-read* {sp(list(writable) + list(readable))})\n"
        f"(allow file-read-metadata {sp(write_only)})\n"
        # `mkdir -p <own dir>` walks the (hidden) ancestors: it needs EEXIST from mkdir and a stat() that says
        # "directory". They all exist, so create-on-exactly-these-paths creates nothing; stat lists nothing.
        f"(allow file-write-create file-read-metadata {lit(ancestors)})\n"
    )


class Sandbox:
    """One episode's scratch directory, shims and sandboxed bash executor."""

    def __init__(self, arm: str, sculta_bin: Path, blender_bin: str, root: Path):
        self.arm = arm
        self.root = root
        self.work = root / "work"
        self.log = root / "log"
        self.shims = root / "shims"
        self.bin = root / "bin"
        for d in (self.work, self.log, self.shims, self.bin, self.work / ".tmp"):
            d.mkdir(parents=True, exist_ok=True)
        py = sys.executable
        if arm == "sculta":
            real = self.bin / "sculta"  # a private copy, so the build tree (and its docs) stays unreadable
            shutil.copy2(sculta_bin, real)
            (self.shims / "sculta").write_text(SCULTA_SHIM.format(py=py, real=str(real), log=str(self.log)))
            (self.shims / "sculta").chmod(0o755)
        else:
            (self.shims / "blender").write_text(BLENDER_SHIM.format(py=py, real=str(blender_bin), log=str(self.log)))
            (self.shims / "blender").chmod(0o755)
        self.profile = root / "sandbox.sb"
        self.profile.write_text(sandbox_profile([self.work], [self.shims, self.bin], [root.parent],
                                                write_only=[self.log]))
        self.calls_seen = 0

    def env(self) -> Dict[str, str]:
        return {
            "PATH": f"{self.shims}:/usr/bin:/bin:/usr/sbin:/sbin",
            "HOME": str(self.work),
            "TMPDIR": str(self.work / ".tmp"),
            "LANG": "en_US.UTF-8",
            "TERM": "dumb",
        }

    def run(self, command: str, timeout: int = TOOL_TIMEOUT_S) -> Tuple[str, int, float]:
        t0 = time.perf_counter()
        sem = BLENDER_SEM if self.arm == "bpy" and "blender" in command else None
        if sem:
            sem.acquire()
        try:
            p = subprocess.run(
                ["/usr/bin/sandbox-exec", "-f", str(self.profile), "/bin/bash", "-c", command],
                cwd=self.work, env=self.env(), capture_output=True, text=True, timeout=timeout,
                stdin=subprocess.DEVNULL,
            )
            out = (p.stdout or "") + (p.stderr or "")
            rc = p.returncode
        except subprocess.TimeoutExpired as e:
            out = ((e.stdout or b"").decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or ""))
            out += f"\n[harness] command timed out after {timeout}s"
            rc = 124
        finally:
            if sem:
                sem.release()
        return out, rc, (time.perf_counter() - t0) * 1000

    def new_calls(self) -> List[Dict[str, Any]]:
        f = self.log / "calls.jsonl"
        if not f.exists():
            return []
        lines = f.read_text().splitlines()
        new = [json.loads(x) for x in lines[self.calls_seen:] if x.strip()]
        self.calls_seen = len(lines)
        return new


def clip_output(out: str) -> str:
    if len(out) <= TOOL_OUTPUT_CAP:
        return out
    head = out[: TOOL_OUTPUT_CAP // 2]
    tail = out[-TOOL_OUTPUT_CAP // 2:]
    return f"{head}\n[... {len(out) - TOOL_OUTPUT_CAP} chars truncated ...]\n{tail}"


# ----------------------------------------------------------------------------- grading

def grade_glb(glb: Optional[Path], prop: Prop) -> Dict[str, Any]:
    if glb is None or not glb.exists() or glb.stat().st_size == 0:
        return {"graded": False, "passed": False, "fail_reasons": ["no_model_glb"]}
    vr = verify_mesh(glb, REF_DIR / f"{prop.id}.glb", expected_bbox=prop.expected_bbox, check_blender=False)
    return {
        "graded": True,
        "passed": bool(vr.passed),
        "fail_reasons": list(vr.fail_reasons),
        "iou": round(vr.volumetric_iou, 4),
        "chamfer": round(vr.chamfer, 5),
        "bbox_err": round(vr.bbox_err, 4),
        "watertight": bool(vr.watertight and vr.non_manifold_edges == 0),
        "components": vr.components,
        "bbox": [list(vr.bbox_min), list(vr.bbox_max)],
    }


def grade_sculta_script(script: str, sculta_bin: Path, out_glb: Path, cwd: Path) -> Tuple[bool, str]:
    """Re-run exactly what the user prompt promises: `sculta eval --strict --out model.glb < model.sculta`."""
    try:
        p = subprocess.run([str(sculta_bin), "eval", "--strict", "--out", str(out_glb)], input=script,
                           capture_output=True, text=True, timeout=60, cwd=cwd)
    except subprocess.TimeoutExpired:
        return False, "grader: sculta eval timed out"
    ok = p.returncode == 0 and out_glb.exists() and out_glb.stat().st_size > 0
    return ok, (p.stdout if ok else (p.stderr or p.stdout)).strip()


def is_build(rec: Dict[str, Any], arm: str) -> bool:
    """A build runs the deliverable named in the prompt. Exploratory runs (other files, --help, probes) are
    free apart from their tokens, for both arms."""
    if arm == "sculta":
        if rec.get("kind") != "eval" or rec.get("help") or not rec.get("script"):
            return False
        src = rec.get("src") or "-"
        if src != "-":
            return os.path.basename(src) == "model.sculta"
        return rec.get("deliverable") is not None and rec["script"].strip() == rec["deliverable"].strip()
    if rec.get("kind") != "build":
        return False
    return bool(rec.get("glb")) or os.path.basename(rec.get("pyfile") or "") == "model.py"


def collect_attempts(sb: Sandbox, prop: Prop, sculta_bin: Path, start_index: int) -> List[Dict[str, Any]]:
    """Turn the shim records of ONE bash call into at most one graded build: the last run of the deliverable
    in that call (agents often run it twice in one command, e.g. once plain and once with --out)."""
    builds = [r for r in sb.new_calls() if is_build(r, sb.arm)]
    if not builds:
        return []
    rec = builds[-1]
    idx = start_index + 1
    script = rec.get("script") or ""
    if sb.arm == "sculta":
        exec_ok = rec.get("rc") == 0
        glb = sb.log / f"attempt_{idx}.glb"
        grade_ok, grade_diag = grade_sculta_script(script, sculta_bin, glb, sb.work)
        grade = grade_glb(glb if grade_ok else None, prop)
    else:
        glb = Path(rec["glb"]) if rec.get("glb") else None
        exec_ok = rec.get("rc") == 0 and glb is not None
        grade_diag = ""
        grade = grade_glb(glb, prop)
    stderr = rec.get("stderr") or ""
    stdout = rec.get("stdout") or ""
    return [{
        "index": idx,
        "argv": rec.get("argv"),
        "runs_in_call": len(builds),
        "script": script,
        "rc": rec.get("rc"),
        "stdout": stdout,
        "stderr": stderr,
        "exec_ok": exec_ok,
        "grade_diag": grade_diag,
        "grade": grade,
        "passed": grade["passed"],
        "fix_hints": extract_fix_hints(stderr + "\n" + stdout) if sb.arm == "sculta" else [],
    }]


# ----------------------------------------------------------------------------- idiom + doc classification

FIX_RE = re.compile(r"fix(?: line (\d+))?: (.+?)(?=;\s*(?:fix|next|note)\b|$)", re.MULTILINE)


def extract_fix_hints(text: str) -> List[str]:
    return [m.group(2).strip() for m in FIX_RE.finditer(text or "")]


# Foreign idioms a cold agent writes instead of Sculta-Pipe. Order matters only for display.
IDIOMS: List[Tuple[str, str, re.Pattern]] = [
    ("openscad", "OpenSCAD cube()", re.compile(r"\bcube\s*\(")),
    ("openscad", "OpenSCAD cylinder()", re.compile(r"\bcylinder\s*\(")),
    ("openscad", "OpenSCAD difference()/union()/hull()", re.compile(r"\b(difference|union|hull|minkowski)\s*\(\s*\)")),
    ("openscad", "OpenSCAD translate([..])/rotate([..])", re.compile(r"\b(translate|rotate|scale|mirror)\s*\(\s*\[")),
    ("openscad", "OpenSCAD $fn/$fa/$fs", re.compile(r"\$f[nas]\b")),
    ("openscad", "OpenSCAD center=true", re.compile(r"center\s*=\s*(true|false)\b")),
    ("openscad", "OpenSCAD linear_/rotate_extrude", re.compile(r"\b(linear|rotate)_extrude\s*\(")),
    ("openscad", "trailing ';' statements", re.compile(r"\)\s*;\s*$", re.MULTILINE)),
    ("block", "{ } blocks", re.compile(r"[{}]")),
    ("cadquery", "CadQuery Workplane", re.compile(r"\bWorkplane\b|\bcq\.")),
    ("python", "import statements", re.compile(r"^\s*(import|from)\s+\w+", re.MULTILINE)),
    ("python", "Python def/for/if blocks with ':'", re.compile(r"^\s*(def|for|if|while|with)\b[^\n=]*:\s*$", re.MULTILINE)),
    ("python", "print()", re.compile(r"\bprint\s*\(")),
    ("bpy", "bpy./bmesh calls", re.compile(r"\bbpy\.|\bbmesh\.")),
    ("chain", "method chaining .op()", re.compile(r"[\)\w]\s*\.\s*(translate|rotate|move|cut|add|union|difference|subtract|scale|mirror|extrude|fillet|chamfer|hole|rot|at)\s*\(")),
    ("arith", "mesh +/- operators", re.compile(r"(\)|[a-z_]\w*)\s*[-+]\s*(box|cyl|sphere|cone|torus|cylinder|cube|[a-z_]\w*\s*\()|^\s*\w+\s*=\s*[a-z_]\w*\s*[-+]\s*[a-z_]\w*\s*$", re.MULTILINE)),
    ("feature", "fillet()/chamfer()", re.compile(r"\b(fillet|chamfer)\s*\(")),
    ("feature", "hole()/slot()/sweep-like helpers", re.compile(r"\b(hole|slot|pocket|boss)\s*\(")),
    ("style", "named colours", re.compile(r"\bcolou?r\s*\(\s*[\"'][a-zA-Z]+[\"']|colou?r\s*=\s*[\"'][a-zA-Z]+[\"']")),
    ("style", "// comments", re.compile(r"^\s*//", re.MULTILINE)),
    ("call", "keyword args unknown to Sculta (radius=/height=/size=)", re.compile(r"\b(radius|height|size|width|depth|length|r1|r2|d)\s*=")),
    # Sculta-Pipe traps (not foreign idioms): valid-looking code that the language rejects or silently ignores
    ("sculta", "bare `name | op(...)` statement (result discarded)", re.compile(r"^[A-Za-z_]\w*\s*\|", re.MULTILINE)),
    ("sculta", "`for x in [..]` comprehension (only range() allowed)", re.compile(r"\bfor\s+\w+\s+in\s+\[")),
    ("sculta", "list concatenation `[..] + [..]`", re.compile(r"\]\s*\+\s*\[")),
    ("sculta", "operand-less `cut(...)`/`add(...)` statement line", re.compile(r"^(cut|add|union|intersect)\s*\(", re.MULTILINE)),
]

UNKNOWN_NAME_RE = re.compile(r"unknown (?:function|op|operation|name|keyword(?: argument)?|identifier)\s*'([^']+)'", re.I)

DOC_CMD_RE = re.compile(r"(--help|\s-h\b|\bhelp\b|\bspec\b|\bman\s|\binfo\b|\bdir\(|\binspect\b|\bversion\b|--topic|"
                        r"\bsculta\s*($|[|;&>]))", re.I | re.M)


def classify_idioms(script: str) -> List[str]:
    found = []
    for _, label, rx in IDIOMS:
        if rx.search(script or ""):
            found.append(label)
    return found


def first_error_line(text: str) -> str:
    for ln in (text or "").splitlines():
        if ln.strip():
            return ln.strip()[:300]
    return ""


def bpy_failure_category(att: Dict[str, Any]) -> str:
    d = ((att.get("stderr") or "") + (att.get("stdout") or "")).lower()
    if att["exec_ok"]:
        return "geometry: " + (att["grade"]["fail_reasons"][0].split("=")[0].split("(")[0] if att["grade"]["fail_reasons"] else "?")
    if "syntaxerror" in d or "indentationerror" in d:
        return "python_syntax_error"
    if "attributeerror" in d or "typeerror" in d or "keyerror" in d or "unexpected keyword" in d:
        return "blender_api_or_version_error"
    if "runtimeerror" in d and ("context" in d or "poll" in d or "mode" in d):
        return "bpy_context_or_mode_error"
    if "traceback" in d:
        return "python_exception"
    return "no_model_glb_exported"


def sculta_failure_category(att: Dict[str, Any]) -> str:
    """Category of a failed Sculta build (errors may be on stdout under --json)."""
    if att["exec_ok"] and "exported/rendered only the last part" in (att.get("stderr") or ""):
        return "geometry: exported only the last named part"
    if att["exec_ok"]:
        return "geometry: " + (att["grade"]["fail_reasons"][0].split("=")[0].split("(")[0] if att["grade"]["fail_reasons"] else "?")
    d = (att.get("stderr") or "") + (att.get("stdout") or "")
    if "unknown function" in d or "unknown op" in d:
        return "unknown_function"
    if "parse" in d.lower() or "syntax" in d.lower() or "expected" in d.lower():
        return "parse_error"
    if "manifold" in d.lower() or "watertight" in d.lower() or "strict" in d.lower():
        return "strict_manifold_check"
    return "runtime_error"


# ----------------------------------------------------------------------------- model clients

class OpenRouterClient:
    def __init__(self, api_key: str, model: str, reasoning: str = "low", max_tokens: int = 6000, temperature: float = 0.0):
        self.api_key, self.model, self.reasoning = api_key, model, reasoning
        self.max_tokens, self.temperature = max_tokens, temperature

    def chat(self, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "usage": {"include": True},
        }
        if self.reasoning == "none":
            payload["reasoning"] = {"enabled": False}
        elif self.reasoning:
            payload["reasoning"] = {"effort": self.reasoning}
        body = json.dumps(payload).encode("utf-8")
        last: Optional[Exception] = None
        for attempt in range(3):
            req = urllib.request.Request(
                "https://openrouter.ai/api/v1/chat/completions", data=body, method="POST",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                    "HTTP-Referer": "https://github.com/wrong-nebula/sculta",
                    "X-Title": "sculta-cold-start",
                },
            )
            try:
                t0 = time.perf_counter()
                with urllib.request.urlopen(req, timeout=180) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                if "error" in raw:
                    raise RuntimeError(f"OpenRouter error: {raw['error']}")
                msg = raw["choices"][0]["message"]
                usage = dict(raw.get("usage") or {})
                usage["api_latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
                usage["finish_reason"] = raw["choices"][0].get("finish_reason")
                return msg, usage
            except Exception as e:  # noqa: BLE001 - retried, then surfaced
                last = e
                time.sleep(3.0 * (attempt + 1))
        raise RuntimeError(f"OpenRouter failed ({self.model}): {last}")


class ScriptedClient:
    """Offline stand-in for self-test: replays canned assistant turns and reports synthetic usage."""

    def __init__(self, model: str, turns: List[Any]):
        self.model = model
        self.turns = list(turns)

    def chat(self, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        prompt_toks = sum(toks(json.dumps(m)) for m in messages)
        turn = self.turns.pop(0) if self.turns else "DONE"
        if callable(turn):
            turn = turn(messages)
        if isinstance(turn, str):
            msg = {"role": "assistant", "content": turn}
        else:
            msg = {
                "role": "assistant", "content": "",
                "tool_calls": [
                    {"id": f"call_{len(messages)}_{i}", "type": "function",
                     "function": {"name": "bash", "arguments": json.dumps({"command": c})}}
                    for i, c in enumerate(turn)
                ],
            }
        comp = toks(json.dumps(msg))
        return msg, {"prompt_tokens": prompt_toks, "completion_tokens": comp, "total_tokens": prompt_toks + comp, "cost": 0.0}


# ----------------------------------------------------------------------------- episode loop

@dataclass
class Episode:
    arm: str
    model: str
    prop: Prop
    rep: int
    attempts: List[Dict[str, Any]] = field(default_factory=list)
    messages: List[Dict[str, Any]] = field(default_factory=list)
    tool_log: List[Dict[str, Any]] = field(default_factory=list)
    api_calls: int = 0
    tool_calls: int = 0
    nudges: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0
    doc_tokens: int = 0
    error_tokens: int = 0
    tool_output_tokens: int = 0
    end_reason: str = ""
    api_error: Optional[str] = None

    @property
    def key(self) -> str:
        return f"{self.arm}__{self.model.replace('/', '_')}__{self.prop.id}__r{self.rep}"


def run_episode(client: Any, arm: str, prop: Prop, rep: int, sculta_bin: Path, blender_bin: str,
                scratch_root: Path) -> Episode:
    ep = Episode(arm=arm, model=client.model, prop=prop, rep=rep)
    ep.messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt(arm, prop)},
    ]
    root = Path(tempfile.mkdtemp(prefix="ep_", dir=scratch_root))
    sb = Sandbox(arm, sculta_bin, blender_bin, root)
    try:
        while True:
            if ep.api_calls >= MAX_API_CALLS:
                ep.end_reason = "api_call_cap"
                break
            try:
                msg, usage = client.chat(ep.messages, [BASH_TOOL])
            except Exception as e:  # noqa: BLE001
                ep.api_error = str(e)
                ep.end_reason = "api_error"
                break
            ep.api_calls += 1
            ep.prompt_tokens += int(usage.get("prompt_tokens") or 0)
            ep.completion_tokens += int(usage.get("completion_tokens") or 0)
            ep.reasoning_tokens += int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
            ep.cost_usd += float(usage.get("cost") or 0.0)
            keep = {"role": "assistant", "content": msg.get("content") or ""}
            if msg.get("tool_calls"):
                keep["tool_calls"] = msg["tool_calls"]
            if msg.get("reasoning_details"):
                keep["reasoning_details"] = msg["reasoning_details"]
            ep.messages.append(keep)
            ep.tool_log.append({"type": "assistant", "content": msg.get("content"), "reasoning": msg.get("reasoning"),
                                "tool_calls": msg.get("tool_calls"), "usage": usage})

            calls = msg.get("tool_calls") or []
            if not calls:
                if ep.attempts and ep.attempts[-1]["passed"]:
                    ep.end_reason = "passed"
                    break
                if not ep.attempts:
                    if ep.nudges >= MAX_NUDGES:
                        ep.end_reason = "never_built"
                        break
                    ep.nudges += 1
                    fb = "Nothing has been built yet: write the script and run the build command with the bash tool."
                else:
                    last = ep.attempts[-1]
                    reasons = "; ".join(last["grade"]["fail_reasons"]) or "build failed"
                    fb = f"The grader rejected your latest build: {reasons}. Fix the model and rebuild."
                ep.messages.append({"role": "user", "content": fb})
                ep.tool_log.append({"type": "grader_feedback", "content": fb})
                continue

            stop = False
            for call in calls:
                ep.tool_calls += 1
                fn = call.get("function") or {}
                try:
                    cmd = json.loads(fn.get("arguments") or "{}").get("command", "")
                except json.JSONDecodeError:
                    cmd = ""
                if stop or not cmd:
                    out, rc, ms = ("[harness] skipped" if stop else "[harness] missing 'command' argument"), 2, 0.0
                    new = []
                else:
                    out, rc, ms = sb.run(cmd)
                    new = collect_attempts(sb, prop, sculta_bin, len(ep.attempts))
                clipped = clip_output(out)
                n_out = toks(clipped)
                ep.tool_output_tokens += n_out
                if not new and DOC_CMD_RE.search(cmd or ""):
                    ep.doc_tokens += n_out
                if any(not a["exec_ok"] for a in new):
                    ep.error_tokens += n_out
                ep.messages.append({"role": "tool", "tool_call_id": call.get("id"), "content": clipped})
                ep.tool_log.append({"type": "tool", "command": cmd, "rc": rc, "ms": round(ms, 1), "output": out,
                                    "attempts": [a["index"] for a in new]})
                ep.attempts.extend(new)
                if any(a["passed"] for a in new):
                    ep.end_reason, stop = "passed", True
                elif len(ep.attempts) >= MAX_ATTEMPTS:
                    ep.end_reason, stop = "attempt_cap", True
                elif ep.tool_calls >= MAX_TOOL_CALLS:
                    ep.end_reason, stop = "tool_call_cap", True
            if stop:
                break
    finally:
        keep_dir = os.environ.get("COLD_START_KEEP_SCRATCH")
        if not keep_dir:
            shutil.rmtree(root, ignore_errors=True)
    return ep


def summarize(ep: Episode) -> Dict[str, Any]:
    graded = ep.attempts[:MAX_ATTEMPTS]
    pass_idx = next((a["index"] for a in graded if a["passed"]), None)
    first = graded[0] if graded else None
    first_fail_cat = None
    if first and not first["passed"]:
        first_fail_cat = sculta_failure_category(first) if ep.arm == "sculta" else bpy_failure_category(first)
    return {
        "key": ep.key,
        "arm": ep.arm,
        "model": ep.model,
        "prop": ep.prop.id,
        "category": ep.prop.category,
        "rep": ep.rep,
        "first_try_pass": bool(first and first["passed"]),
        "pass_within_3": pass_idx is not None,
        "passed_attempt": pass_idx,
        "attempts": len(ep.attempts),
        "api_calls": ep.api_calls,
        "tool_calls": ep.tool_calls,
        "nudges": ep.nudges,
        "total_tokens": ep.prompt_tokens + ep.completion_tokens,
        "prompt_tokens": ep.prompt_tokens,
        "completion_tokens": ep.completion_tokens,
        "reasoning_tokens": ep.reasoning_tokens,
        "doc_tokens": ep.doc_tokens,
        "error_tokens": ep.error_tokens,
        "tool_output_tokens": ep.tool_output_tokens,
        "cost_usd": round(ep.cost_usd, 6),
        "read_docs": ep.doc_tokens > 0,
        "end_reason": ep.end_reason,
        "api_error": ep.api_error,
        "first_attempt_exec_ok": bool(first and first["exec_ok"]),
        "first_fail_category": first_fail_cat,
        "first_attempt_idioms": classify_idioms(first["script"]) if (first and not first["passed"] and ep.arm == "sculta") else [],
        "first_error_line": first_error_line((first or {}).get("stderr", "")) if (first and not first["exec_ok"]) else "",
        "unknown_names": sorted({m.group(1) for a in graded for m in UNKNOWN_NAME_RE.finditer(a.get("stderr") or "")}),
        "fix_hints_shown": sum(1 for a in graded if a["fix_hints"]),
        "fix_hints_adopted": sum(
            1 for a, b in zip(graded, graded[1:])
            if a["fix_hints"] and any(_norm(h) in _norm(b["script"]) for h in a["fix_hints"])
        ),
        "last_iou": (graded[-1]["grade"].get("iou") if graded else None),
    }


def _norm(s: str) -> str:
    return re.sub(r"\s+", "", s or "")


def redact_local(text: str) -> str:
    """Strip the host's home folder and user name (Blender cache warnings, `ls -l` owners) from saved output."""
    home = Path.home()
    text = text.replace(str(home), "/Users/<user>")
    return re.sub(rf"(?<![\w/.-]){re.escape(home.name)}(?![\w/.-])", "<user>", text)


def save_episode(ep: Episode, out_dir: Path) -> Dict[str, Any]:
    row = summarize(ep)
    tdir = out_dir / "transcripts"
    tdir.mkdir(parents=True, exist_ok=True)
    (tdir / f"{ep.key}.json").write_text(redact_local(json.dumps({
        "summary": row,
        "prompt": {"system": SYSTEM_PROMPT, "user": user_prompt(ep.arm, ep.prop)},
        "attempts": ep.attempts,
        "log": ep.tool_log,
    }, indent=1, default=str)) + "\n")
    with WRITE_LOCK:
        with (out_dir / "trials.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
    return row


# ----------------------------------------------------------------------------- report

def _rate(rows: List[Dict[str, Any]], key: str) -> str:
    if not rows:
        return "–"
    n = sum(1 for r in rows if r[key])
    return f"{n}/{len(rows)} ({100 * n / len(rows):.0f}%)"


def _frac(rows: List[Dict[str, Any]], key: str) -> float:
    return sum(1 for r in rows if r[key]) / len(rows) if rows else 0.0


def _tok_stats(rows: List[Dict[str, Any]]) -> Tuple[int, int, float]:
    t = [r["total_tokens"] for r in rows]
    if not t:
        return 0, 0, 0.0
    return sum(t), int(statistics.median(t)), statistics.mean(t)


def build_report(rows: List[Dict[str, Any]], meta: Dict[str, Any]) -> str:
    rows = [dict(r) for r in rows if not r.get("api_error")]
    overhead = {m: (o or {}).get("per_call_overhead", 0) for m, o in (meta.get("overhead") or {}).items()}
    for r in rows:
        r["net_tokens"] = max(0, r["total_tokens"] - r["api_calls"] * overhead.get(r["model"], 0))
    by_arm = {a: [r for r in rows if r["arm"] == a] for a in ARMS}
    L: List[str] = []
    L.append("## Headline\n")
    L.append("| Arm | Episodes | First-try pass | Pass within 3 | Total tokens | Median tokens/episode | Mean tokens/episode | Read docs | Cost (USD) |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for a in ARMS:
        rs = by_arm[a]
        tot, med, mean = _tok_stats(rs)
        L.append(f"| {a} | {len(rs)} | {_rate(rs, 'first_try_pass')} | {_rate(rs, 'pass_within_3')} | {tot:,} | {med:,} | "
                 f"{mean:,.0f} | {_rate(rs, 'read_docs')} | {sum(r['cost_usd'] for r in rs):.4f} |")
    s1, b1 = _frac(by_arm["sculta"], "first_try_pass"), _frac(by_arm["bpy"], "first_try_pass")
    st, _, _ = _tok_stats(by_arm["sculta"])
    bt, _, _ = _tok_stats(by_arm["bpy"])
    ratio = (bt / st) if st else 0.0
    ok1, ok2 = s1 >= b1, ratio >= 2.0
    L.append("")
    L.append(f"**Pass criterion** (Sculta first-try rate >= bpy, and total tokens >= 2x lower): "
             f"first-try {s1:.0%} vs {b1:.0%} -> {'met' if ok1 else 'NOT met'}; "
             f"tokens bpy/Sculta = {ratio:.2f}x -> {'met' if ok2 else 'NOT met'}. "
             f"**Overall: {'PASS' if ok1 and ok2 else 'FAIL'}.**\n")
    if overhead:
        sn = sum(r["net_tokens"] for r in by_arm["sculta"])
        bn = sum(r["net_tokens"] for r in by_arm["bpy"])
        L.append(f"Excluding the fixed prompt Claude Code re-sends on every call ({', '.join(f'{m}: {v:,}' for m, v in overhead.items())} "
                 f"tokens per call; system prompt + Bash tool schema), task tokens are Sculta {sn:,} vs bpy {bn:,}: "
                 f"bpy/Sculta = {(bn / sn if sn else 0):.2f}x.\n")

    L.append("## Mechanical vs organic\n")
    L.append("| Category | Arm | First-try pass | Pass within 3 | Median tokens | Total tokens |")
    L.append("|---|---|---:|---:|---:|---:|")
    for cat in ("mechanical", "organic"):
        for a in ARMS:
            rs = [r for r in by_arm[a] if r["category"] == cat]
            tot, med, _ = _tok_stats(rs)
            L.append(f"| {cat} | {a} | {_rate(rs, 'first_try_pass')} | {_rate(rs, 'pass_within_3')} | {med:,} | {tot:,} |")
    L.append("")

    L.append("## Per model\n")
    L.append("| Model | Sculta first-try | bpy first-try | Sculta pass<=3 | bpy pass<=3 | Sculta median tok | bpy median tok |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    for m in sorted({r["model"] for r in rows}):
        s = [r for r in by_arm["sculta"] if r["model"] == m]
        b = [r for r in by_arm["bpy"] if r["model"] == m]
        L.append(f"| {m} | {_rate(s, 'first_try_pass')} | {_rate(b, 'first_try_pass')} | {_rate(s, 'pass_within_3')} | "
                 f"{_rate(b, 'pass_within_3')} | {_tok_stats(s)[1]:,} | {_tok_stats(b)[1]:,} |")
    L.append("")

    L.append("## Per prop\n")
    L.append("Lost = Sculta has a lower pass-within-3 count than bpy, or equal passes at higher median tokens.\n")
    L.append("| Prop | Cat | Sculta first-try | bpy first-try | Sculta pass<=3 | bpy pass<=3 | Sculta median tok | bpy median tok | Sculta |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---|")
    for p in PROPS:
        s = [r for r in by_arm["sculta"] if r["prop"] == p.id]
        b = [r for r in by_arm["bpy"] if r["prop"] == p.id]
        if not s and not b:
            continue
        sp, bp = sum(r["pass_within_3"] for r in s), sum(r["pass_within_3"] for r in b)
        sm, bm = _tok_stats(s)[1], _tok_stats(b)[1]
        verdict = "lost" if (sp < bp or (sp == bp and sm > bm)) else ("won" if sp > bp or sm < bm else "tie")
        L.append(f"| {p.id} | {p.category[:4]} | {_rate(s, 'first_try_pass')} | {_rate(b, 'first_try_pass')} | "
                 f"{_rate(s, 'pass_within_3')} | {_rate(b, 'pass_within_3')} | {sm:,} | {bm:,} | {verdict} |")
    L.append("")

    L.append("## Token breakdown (means per episode)\n")
    L.append("| Arm | Prompt | Completion | Reasoning | Tool output | Doc reads | Error text | API calls | Tool calls | Builds |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for a in ARMS:
        rs = by_arm[a]
        if not rs:
            continue
        mean = lambda k: statistics.mean(r[k] for r in rs)  # noqa: E731
        reas = "n/a" if meta.get("backend") == "claude-code" else f"{mean('reasoning_tokens'):,.0f}"
        L.append(f"| {a} | {mean('prompt_tokens'):,.0f} | {mean('completion_tokens'):,.0f} | {reas} | "
                 f"{mean('tool_output_tokens'):,.0f} | {mean('doc_tokens'):,.0f} | {mean('error_tokens'):,.0f} | "
                 f"{mean('api_calls'):.1f} | {mean('tool_calls'):.1f} | {mean('attempts'):.1f} |")
    if meta.get("backend") == "claude-code":
        L.append("Claude Code streams thinking as an empty block with a signature, and each message's usage as of "
                 "message_start. Completion is therefore the visible output (text + tool input, o200k), not billed "
                 "output; hidden thinking is not in any column.\n")
    L.append("")

    errs = Counter()
    hinted = Counter()
    eps = {}
    for r in by_arm["sculta"]:
        for e in r.get("errors_seen") or []:
            k = re.sub(r"'[^']*'", "'…'", re.sub(r"line \d+", "line N", e.split("; fix")[0].split("; hint")[0]))[:100]
            errs[k] += 1
            hinted[k] += bool(re.search(r"; fix|; hint|fix line", e))
            eps.setdefault(k, set()).add(r["key"])
    if errs:
        L.append(f"## Errors Sculta printed in any run, exploratory included ({sum(errs.values())} lines)\n")
        L.append("| Error (normalised) | Times | Episodes | With a fix/hint |")
        L.append("|---|---:|---:|---:|")
        for k, n in errs.most_common():
            cell = k.replace("|", "\\|")
            L.append(f"| `` {cell} `` | {n} | {len(eps[k])} | {hinted[k]} |")
        L.append("")

    sf = [r for r in by_arm["sculta"] if r["attempts"] and not r["first_try_pass"]]
    L.append(f"## Idioms in failed first Sculta attempts ({len(sf)} episodes)\n")
    L.append("Counted once per episode. This list scopes a later OpenSCAD/CadQuery dialect front-end.\n")
    c = Counter(i for r in sf for i in r["first_attempt_idioms"])
    L.append("| Idiom | Episodes | Share of failed first attempts |")
    L.append("|---|---:|---:|")
    for idiom, n in c.most_common():
        L.append(f"| {idiom} | {n} | {100 * n / len(sf):.0f}% |")
    if not c:
        L.append("| (none detected) | 0 | – |")
    L.append("")
    un = Counter(n for r in sf for n in r["unknown_names"])
    if un:
        L.append("Unknown names reported by Sculta across graded builds: " +
                 ", ".join(f"`{k}` ×{v}" for k, v in un.most_common(25)) + "\n")
    cats = Counter(r["first_fail_category"] for r in sf)
    L.append("Failure category of the first Sculta build: " + ", ".join(f"{k} ×{v}" for k, v in cats.most_common()) + "\n")
    shown = sum(r["fix_hints_shown"] for r in by_arm["sculta"])
    adopted = sum(r["fix_hints_adopted"] for r in by_arm["sculta"])
    L.append(f"`; fix:` hints (#366): shown on {shown} failed builds; the agent's next build contained the suggested line {adopted} times.\n")

    bf = [r for r in by_arm["bpy"] if r["attempts"] and not r["first_try_pass"]]
    L.append(f"## Failure categories of failed first bpy attempts ({len(bf)} episodes)\n")
    L.append("| Category | Episodes |")
    L.append("|---|---:|")
    for k, v in Counter(r["first_fail_category"] for r in bf).most_common():
        L.append(f"| {k} | {v} |")
    L.append("")
    nb = [r for r in rows if not r["attempts"]]
    if nb:
        L.append(f"Episodes that never ran a build: {len(nb)} ({Counter(r['arm'] for r in nb)}).\n")
    L.append("## Run configuration\n")
    L.append("```json")
    L.append(json.dumps(meta, indent=2))
    L.append("```")
    return "\n".join(L) + "\n"


def load_rows(out_dir: Path) -> List[Dict[str, Any]]:
    f = out_dir / "trials.jsonl"
    if not f.exists():
        return []
    rows: Dict[str, Dict[str, Any]] = {}
    for line in f.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            rows[r["key"]] = r  # last write wins (retries of api_error episodes)
    meta_f = out_dir / "meta.json"
    claude_code = meta_f.exists() and json.loads(meta_f.read_text()).get("backend") == "claude-code"
    # Re-derive the classification columns from the verbatim transcripts, so a refined idiom list or failure
    # taxonomy applies to finished runs without re-running models.
    for r in rows.values():
        t = out_dir / "transcripts" / f"{r['key']}.json"
        if not t.exists():
            continue
        tr = json.loads(t.read_text())
        if claude_code:
            # Claude Code's stream-json carries each message's usage as of message_start, so output_tokens is a
            # 1-20 token stub. Count the visible output instead (text + tool input, o200k). Thinking blocks arrive
            # with an empty text and only a signature, so thinking is not counted: completion is a lower bound on
            # billed output, biased in favour of whichever arm thinks more (see the results doc).
            comp = reas = 0
            for e in tr.get("log") or []:
                if e.get("type") != "assistant":
                    continue
                for c in e.get("content") or []:
                    if c.get("type") == "thinking":
                        n = toks(c.get("thinking") or "")
                        reas += n
                    elif c.get("type") == "tool_use":
                        n = toks(json.dumps(c.get("input") or {}))
                    else:
                        n = toks(c.get("text") or "")
                    comp += n
            r["completion_tokens"], r["reasoning_tokens"] = comp, reas
            r["total_tokens"] = r["prompt_tokens"] + comp
        # Every Sculta error line the agent saw, exploratory runs included (graded builds are a small subset).
        r["errors_seen"] = []
        for e in tr.get("log") or []:
            if e.get("type") == "tool":
                for m in re.finditer(r"ERR:[^\n]*", e.get("output") or ""):
                    r["errors_seen"].append(m.group(0))
        atts = tr.get("attempts") or []
        first = atts[0] if atts else None
        if first and not first["passed"]:
            r["first_fail_category"] = (sculta_failure_category(first) if r["arm"] == "sculta"
                                        else bpy_failure_category(first))
            r["first_attempt_idioms"] = classify_idioms(first["script"]) if r["arm"] == "sculta" else []
            err = (first.get("stderr") or "") + (first.get("stdout") or "" if not first["exec_ok"] else "")
            r["first_error_line"] = first_error_line(err) if not first["exec_ok"] else ""
        r["unknown_names"] = sorted({m.group(1) for a in atts for m in UNKNOWN_NAME_RE.finditer(
            (a.get("stderr") or "") + (a.get("stdout") or ""))})
    return list(rows.values())


# ----------------------------------------------------------------------------- live run

def check_frozen_props() -> None:
    have, want = props_digest(), committed_digest()
    if have != want:
        raise SystemExit(f"Prop set changed since it was frozen: sha256 {have} != committed {want}. Refusing to run.")


def binary_info(sculta_bin: Path) -> Dict[str, Any]:
    v = subprocess.run([str(sculta_bin), "--version"], capture_output=True, text=True).stdout.strip()
    probe = subprocess.run([str(sculta_bin), "eval", "--strict"], input="cube([1,2,3], center=true);\n",
                           capture_output=True, text=True)
    hint = extract_fix_hints(probe.stderr + probe.stdout)
    return {"path": str(sculta_bin), "version": v, "fix_hints_present": bool(hint), "probe_fix": hint[:1]}


def plan_jobs(models: List[str], arms: List[str], props: List[Prop], reps: int) -> List[Tuple[str, str, Prop, int]]:
    return [(m, a, p, r) for r in range(reps) for p in props for m in models for a in arms]


def cmd_run(args: argparse.Namespace) -> None:
    check_frozen_props()
    if args.backend == "openrouter":
        from eval_baseline import load_api_key
        api_key = load_api_key()
    else:
        import cold_start_claude as ccb
        api_key = ""
    sculta_bin = Path(args.sculta_bin).resolve()
    info = binary_info(sculta_bin)
    if not info["fix_hints_present"] and not args.allow_no_hints:
        raise SystemExit(f"{sculta_bin} does not print '; fix:' hints (PR #366). Build from feat/error-fix-hints "
                         "or pass --allow-no-hints.")
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    props = [PROP_BY_ID[p] for p in args.props.split(",")] if args.props != "all" else list(PROPS)
    out_dir = BENCH / "results/cold_start" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    done = {r["key"] for r in load_rows(out_dir) if not r.get("api_error")}
    jobs = [j for j in plan_jobs(models, arms, props, args.reps)
            if f"{j[1]}__{j[0].replace('/', '_')}__{j[2].id}__r{j[3]}" not in done]
    meta = {
        "tag": args.tag, "backend": args.backend, "models": models, "arms": arms, "reps": args.reps, "reasoning": args.reasoning,
        "temperature": args.temperature, "props_sha256": props_digest(), "sculta": info,
        "blender": BLENDER_BIN, "max_attempts": MAX_ATTEMPTS, "max_tool_calls": MAX_TOOL_CALLS,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    scratch = Path(tempfile.mkdtemp(prefix="w_"))
    if args.backend == "claude-code":
        old = json.loads((out_dir / "meta.json").read_text()).get("overhead", {}) if (out_dir / "meta.json").exists() else {}
        meta["overhead"] = {m: old.get(m) or ccb.probe_overhead(m, scratch) for m in models}
        print("per-call Claude Code overhead (prompt tokens):",
              {m: o["per_call_overhead"] for m, o in meta["overhead"].items()}, flush=True)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"{len(jobs)} episodes to run ({len(done)} already done) -> {out_dir}", flush=True)

    spent = {"usd": 0.0}
    spent_lock = threading.Lock()

    def one(job: Tuple[str, str, Prop, int]) -> Optional[Dict[str, Any]]:
        model, arm, prop, rep = job
        with spent_lock:
            if args.max_cost and spent["usd"] >= args.max_cost:
                return None
        if args.backend == "openrouter":
            client = OpenRouterClient(api_key, model, args.reasoning, temperature=args.temperature)
            ep = run_episode(client, arm, prop, rep, sculta_bin, BLENDER_BIN, scratch)
        else:
            ep = ccb.run_episode_claude(ccb.ClaudeCodeClient(model, args.effort), arm, prop, rep, sculta_bin,
                                        BLENDER_BIN, scratch)
        row = save_episode(ep, out_dir)
        with spent_lock:
            spent["usd"] += row["cost_usd"]
        st = f"PASS@{row['passed_attempt']}" if row["pass_within_3"] else ("API_ERR" if row["api_error"] else "FAIL")
        print(f"  [{arm:6s}] {model:<34} {prop.id:<18} {st:<8} builds={row['attempts']} tok={row['total_tokens']:>7,} "
              f"({row['end_reason']}) spent=${spent['usd']:.2f}", flush=True)
        return row

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for f in concurrent.futures.as_completed([ex.submit(one, j) for j in jobs]):
            f.result()
    shutil.rmtree(scratch, ignore_errors=True)
    if args.max_cost and spent["usd"] >= args.max_cost:
        print(f"Stopped launching episodes at the --max-cost cap (${spent['usd']:.2f}); rerun with the same --tag to resume.")
    write_report(out_dir)


def write_report(out_dir: Path) -> Path:
    rows = load_rows(out_dir)
    meta = json.loads((out_dir / "meta.json").read_text()) if (out_dir / "meta.json").exists() else {}
    md = out_dir / "report.md"
    md.write_text(f"# Cold-start benchmark: {meta.get('tag', out_dir.name)}\n\n" + build_report(rows, meta))
    print(f"report -> {md}")
    return md


# ----------------------------------------------------------------------------- self-test

ORACLE_PIPE: Dict[str, str] = {}  # filled from bench/cold_start_oracles.py if present


def _heredoc(path: str, body: str) -> str:
    return f"cat > {path} <<'EOF_SCRIPT'\n{body}\nEOF_SCRIPT\n"


def self_test(sculta_bin: Path, with_oracles: bool = False) -> int:
    failures: List[str] = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        print(f"  [{'ok' if cond else 'FAIL'}] {name}{(' - ' + detail) if detail else ''}", flush=True)
        if not cond:
            failures.append(name)

    print("1. Frozen prop set")
    check("12 props, 6 mechanical + 6 organic", len(PROPS) == 12 and
          Counter(p.category for p in PROPS) == Counter({"mechanical": 6, "organic": 6}))
    check("props sha256 matches committed hash", props_digest() == committed_digest(), props_digest()[:16])
    from tasks import TASKS
    canon = {t.id for t in TASKS}
    others = set(re.findall(r'id="([a-z0-9_]+)"', (BENCH / "stress_matrix_100.py").read_text() +
                            (BENCH / "eval_complex_abc.py").read_text()))
    check("no overlap with canonical/complex/stress task ids", not ({p.id for p in PROPS} & (canon | others)))

    print("2. Reference meshes")
    for p in PROPS:
        ref = REF_DIR / f"{p.id}.glb"
        if not ref.exists():
            check(f"ref {p.id} exists", False)
            continue
        from verify import load_unified_mesh
        import numpy as np
        m = load_unified_mesh(ref)
        err = float(np.max(np.abs(np.asarray(m.bounds) - np.asarray(p.expected_bbox))))
        check(f"ref {p.id}: watertight single body, bbox matches prompt", bool(m.is_watertight and m.is_volume)
              and m.body_count == 1 and err <= 0.02, f"bbox_err={err:.4f} faces={len(m.faces)}")

    print("3. Sandbox")
    scratch = Path(tempfile.mkdtemp(prefix="cold_selftest_"))
    try:
        sb = Sandbox("sculta", sculta_bin, BLENDER_BIN, scratch / "sbx")
        out, rc, _ = sb.run("curl -sS -m 5 https://example.com >/dev/null && echo NET_OK || echo NET_BLOCKED")
        check("network denied", "NET_BLOCKED" in out, out.strip()[-80:])
        out, rc, _ = sb.run(f"echo x > {shlex.quote(str(ROOT / 'cold_start_should_not_exist'))} && echo W_OK || echo W_BLOCKED")
        check("writes outside scratch denied", "W_BLOCKED" in out and not (ROOT / "cold_start_should_not_exist").exists())
        out, rc, _ = sb.run(f"cat {shlex.quote(str(ROOT / 'AGENTS.md'))} >/dev/null 2>&1 && echo R_OK || echo R_BLOCKED; "
                            f"ls {shlex.quote(str(scratch))} >/dev/null 2>&1 && echo S_OK || echo S_BLOCKED; "
                            f"cat {shlex.quote(str(sb.log))}/calls.jsonl >/dev/null 2>&1 && echo L_OK || echo L_BLOCKED")
        check("repo docs, scratch root and grader log unreadable", "R_BLOCKED" in out and "S_BLOCKED" in out and "L_BLOCKED" in out,
              out.strip().replace("\n", " "))
        out, rc, _ = sb.run(f"ls /System/Volumes/Data{shlex.quote(str(ROOT))} >/dev/null 2>&1 && echo F_OK || echo F_BLOCKED; "
                            f"ls {shlex.quote(tempfile.gettempdir())} >/dev/null 2>&1 && echo T_OK || echo T_BLOCKED; "
                            "mkdir -p /tmp/cold_probe_dir && echo hi > /tmp/cold_probe_dir/x && cat /tmp/cold_probe_dir/x && rm -r /tmp/cold_probe_dir; "
                            "mkdir -p \"$PWD\" && mkdir -p \"$PWD/sub/dir\" && echo MK_OK; "
                            "mkdir \"$(dirname \"$PWD\")/evil\" 2>/dev/null && echo EVIL_OK || echo EVIL_BLOCKED")
        check("firmlinked repo path + system temp hidden; /tmp usable; mkdir -p of own dir works", "F_BLOCKED" in out
              and "T_BLOCKED" in out and "hi" in out and "MK_OK" in out and "EVIL_BLOCKED" in out,
              out.strip().replace("\n", " "))
        out, rc, _ = sb.run("echo hi > f.txt && cat f.txt && sculta --version")
        check("writes inside scratch + shimmed sculta on PATH", "hi" in out and "sculta" in out, out.strip()[-60:])

        print("4. Scripted episodes (no API)")
        oracles = load_oracles()
        flange = PROP_BY_ID["vent_grille"]
        good = oracles.get(flange.id)
        check("oracle Sculta script exists for vent_grille", bool(good))
        if good:
            # a) cold agent reads help, writes the right script, builds once -> first-try pass
            c = ScriptedClient("mock/happy", [
                ["sculta --help | head -20", "sculta spec"],
                [_heredoc("model.sculta", good) + "sculta eval --strict < model.sculta"],
                "DONE",
            ])
            row = summarize(run_episode(c, "sculta", flange, 0, sculta_bin, BLENDER_BIN, scratch))
            check("happy path: first-try pass", row["first_try_pass"] and row["attempts"] == 1, json.dumps(
                {k: row[k] for k in ("attempts", "end_reason", "doc_tokens", "total_tokens")}))
            check("happy path: doc reads counted", row["doc_tokens"] > 50 and row["read_docs"])

            # b) OpenSCAD first attempt -> error with '; fix:' -> grader-free retry passes at build 2
            scad = "difference() {\n  cube([2.4, 1.6, 0.08], center=true);\n  translate([0,0,0]) cylinder(r=0.07, h=1, $fn=24);\n}\n"
            c = ScriptedClient("mock/openscad", [
                [_heredoc("model.sculta", scad) + "sculta eval --strict < model.sculta"],
                [_heredoc("model.sculta", good) + "sculta eval --strict < model.sculta"],
            ])
            ep = run_episode(c, "sculta", flange, 0, sculta_bin, BLENDER_BIN, scratch)
            row = summarize(ep)
            check("openscad path: fails first, passes on build 2", (not row["first_try_pass"]) and row["passed_attempt"] == 2,
                  row["first_error_line"][:120])
            check("openscad path: idioms detected", {"OpenSCAD cube()", "OpenSCAD difference()/union()/hull()",
                                                     "OpenSCAD $fn/$fa/$fs", "OpenSCAD center=true"} <= set(row["first_attempt_idioms"]),
                  ", ".join(row["first_attempt_idioms"]))
            check("openscad path: error tokens counted", row["error_tokens"] > 0)
            check("verbatim first attempt + stderr kept", ep.attempts[0]["script"].strip() == scad.strip() and
                  "ERR" in ep.attempts[0]["stderr"])

            # c) '; fix:' hint adoption: agent pastes the suggested line
            one_line = "plate = cube([2.4, 1.6, 0.08])\n"
            def adopt(messages: List[Dict[str, Any]]) -> List[str]:
                last = messages[-1]["content"]
                hints = extract_fix_hints(last)
                fixed = hints[0] if hints else "box(2.4,1.6,0.08)"
                return [_heredoc("model.sculta", fixed) + "sculta eval --strict < model.sculta"]
            c = ScriptedClient("mock/adopt", [
                [_heredoc("model.sculta", one_line) + "sculta eval --strict < model.sculta"], adopt, "DONE",
                [_heredoc("model.sculta", good) + "sculta eval --strict < model.sculta"],
            ])
            ep = run_episode(c, "sculta", flange, 0, sculta_bin, BLENDER_BIN, scratch)
            row = summarize(ep)
            check("fix hint shown and adopted", row["fix_hints_shown"] >= 1 and row["fix_hints_adopted"] >= 1,
                  str(ep.attempts[0]["fix_hints"]))
            check("geometry failure + DONE -> grader feedback, then pass at build 3",
                  row["passed_attempt"] == 3 and any(t["type"] == "grader_feedback" for t in ep.tool_log),
                  row["end_reason"])

        # c2) exploration is free: --help, a scratch file and stdin that is not model.sculta are not builds;
        #     two runs of model.sculta in one bash call are one build
        c = ScriptedClient("mock/explore", [
            ["sculta eval --help", _heredoc("t.sculta", "b = box(1,1,1)") + "sculta eval --strict t.sculta",
             "echo 'c = cyl(1,1)' | sculta eval --strict"],
            [_heredoc("model.sculta", good) + "sculta eval --strict < model.sculta && sculta eval --strict --out m.glb model.sculta"],
        ])
        ep = run_episode(c, "sculta", flange, 0, sculta_bin, BLENDER_BIN, scratch)
        row = summarize(ep)
        check("exploration not graded; double run in one call = 1 build", row["attempts"] == 1 and row["first_try_pass"]
              and ep.attempts[0]["runs_in_call"] == 2, json.dumps({k: row[k] for k in ("attempts", "end_reason")}))

        # d) never builds -> nudged twice then stops
        c = ScriptedClient("mock/idle", ["I would use a box.", "Still thinking.", "DONE"])
        row = summarize(run_episode(c, "sculta", flange, 0, sculta_bin, BLENDER_BIN, scratch))
        check("idle agent: nudged, ends never_built", row["nudges"] == 2 and row["end_reason"] == "never_built" and row["attempts"] == 0)

        # e) three failing builds -> stops at the attempt cap
        bad = "x = box(1,1,1)\n"
        c = ScriptedClient("mock/bad", [[_heredoc("model.sculta", bad) + "sculta eval --strict < model.sculta"]] * 5)
        row = summarize(run_episode(c, "sculta", flange, 0, sculta_bin, BLENDER_BIN, scratch))
        check("attempt cap at 3 builds", row["attempts"] == 3 and row["end_reason"] == "attempt_cap" and not row["pass_within_3"])

        # f) bpy arm with the reference script
        if Path(BLENDER_BIN).exists():
            p = PROP_BY_ID["hinge_leaf"]
            script = HEADER_BPY.replace("bpy.ops.wm.read_factory_settings(use_empty=True)",
                                        "bpy.ops.wm.read_factory_settings(use_empty=True)\nOUT_PATH = 'model.glb'") \
                + p.ref_bpy + EXPORT_FOOTER
            broken = "import bpy\nbpy.ops.mesh.primitive_cube_add(size=1)\nbpy.context.object.fillet(0.1)\n"
            c = ScriptedClient("mock/bpy", [
                [_heredoc("model.py", broken) + "blender --background --factory-startup --python model.py 2>&1 | tail -5"],
                [_heredoc("model.py", script) + "blender --background --factory-startup --python model.py 2>&1 | tail -3"],
            ])
            ep = run_episode(c, "bpy", p, 0, sculta_bin, BLENDER_BIN, scratch)
            row = summarize(ep)
            check("bpy path: broken script fails, reference passes on build 2",
                  row["passed_attempt"] == 2 and row["first_fail_category"] in ("blender_api_or_version_error", "python_exception",
                                                                               "no_model_glb_exported"),
                  f"{row['first_fail_category']} / {row['end_reason']}")
        else:
            print(f"  [skip] Blender not found at {BLENDER_BIN}; bpy arm untested")

        print("5. Report")
        rows = []
        for arm, model, prop, ftp, p3, tok in [
            ("sculta", "m/a", "vent_grille", True, True, 4000), ("bpy", "m/a", "vent_grille", False, True, 12000),
            ("sculta", "m/a", "snowman", False, False, 9000), ("bpy", "m/a", "snowman", True, True, 8000),
        ]:
            rows.append({"key": f"{arm}{model}{prop}", "arm": arm, "model": model, "prop": prop,
                         "category": PROP_BY_ID[prop].category, "first_try_pass": ftp, "pass_within_3": p3,
                         "total_tokens": tok, "prompt_tokens": tok - 500, "completion_tokens": 500, "reasoning_tokens": 0,
                         "doc_tokens": 300, "error_tokens": 100, "tool_output_tokens": 600, "api_calls": 3, "tool_calls": 2,
                         "attempts": 1 if ftp else 3, "cost_usd": 0.0, "read_docs": True, "api_error": None,
                         "first_attempt_idioms": [] if ftp else ["OpenSCAD cube()"], "unknown_names": ["cube"],
                         "first_fail_category": None if ftp else "unknown_function", "fix_hints_shown": 1,
                         "fix_hints_adopted": 1})
        md = build_report(rows, {"tag": "selftest"})
        check("report renders all sections", all(s in md for s in ("## Headline", "## Mechanical vs organic", "## Per prop",
                                                                  "## Idioms in failed first Sculta attempts", "lost")))

        print("6. Oracle feasibility (informational: can Sculta express each prop?)" if with_oracles
              else "6. Oracle feasibility: skipped (pass --with-oracles)")
        for p in (PROPS if with_oracles else []):
            src = oracles.get(p.id)
            if not src:
                print(f"  [--] {p.id:18s} no oracle")
                continue
            glb = scratch / f"oracle_{p.id}.glb"
            ok, diag = grade_sculta_script(src, sculta_bin, glb, scratch)
            g = grade_glb(glb if ok else None, p)
            print(f"  [{'ok' if g['passed'] else '!!'}] {p.id:18s} iou={g.get('iou')} {'' if g['passed'] else (diag[:100] or g['fail_reasons'])}")
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    print(f"\nSELF-TEST {'PASSED' if not failures else 'FAILED: ' + ', '.join(failures)}")
    return 0 if not failures else 1


def load_oracles() -> Dict[str, str]:
    try:
        from cold_start_oracles import ORACLES  # type: ignore
        return dict(ORACLES)
    except ImportError:
        return {}


# ----------------------------------------------------------------------------- cli

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--report", metavar="DIR")
    ap.add_argument("--models", default="")
    ap.add_argument("--arms", default="sculta,bpy")
    ap.add_argument("--props", default="all")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--reasoning", default="low", choices=["none", "low", "medium", "high"])
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default=time.strftime("run_%Y%m%d_%H%M"))
    ap.add_argument("--sculta-bin", default=str(DEFAULT_SCULTA_BIN))
    ap.add_argument("--allow-no-hints", action="store_true")
    ap.add_argument("--backend", default="openrouter", choices=["openrouter", "claude-code"],
                    help="claude-code: run each episode as a headless `claude -p` session on the local login")
    ap.add_argument("--effort", default=None, help="claude-code backend: CLAUDE_CODE_EFFORT_LEVEL (default: model default)")
    ap.add_argument("--max-cost", type=float, default=25.0, help="stop launching episodes once this many USD are spent")
    ap.add_argument("--with-oracles", action="store_true", help="self-test: also grade every oracle Sculta script (slow)")
    args = ap.parse_args()

    if args.self_test:
        sys.exit(self_test(Path(args.sculta_bin).resolve(), args.with_oracles))
    if args.report:
        write_report(Path(args.report))
        return
    models = [m for m in args.models.split(",") if m]
    props = list(PROPS) if args.props == "all" else [PROP_BY_ID[p] for p in args.props.split(",")]
    arms = args.arms.split(",")
    if args.plan:
        n = len(plan_jobs(models, arms, props, args.reps))
        print(f"{n} episodes = {len(models)} models x {len(arms)} arms x {len(props)} props x {args.reps} reps; "
              f"each episode <= {MAX_API_CALLS} model calls, <= {MAX_ATTEMPTS} graded builds")
        return
    if not models:
        raise SystemExit("--models is required for --run")
    cmd_run(args)


if __name__ == "__main__":
    main()
