"""Claude Code backend for the cold-start benchmark (`eval_cold_start.py --backend claude-code`).

Runs each episode as a headless `claude -p` session on the local Claude Code login (no API key needed):
  --tools Bash                     the agent gets only a shell, like the OpenRouter backend
  --system-prompt                  replaces Claude Code's default prompt with the benchmark's one-liner
  --setting-sources project        the scratch folder has no settings, so no user hooks/permissions/plugins
  --strict-mcp-config              no MCP servers
The episode runs in a scratch folder outside the repo, so no CLAUDE.md/AGENTS.md/SKILL.md is in reach.

Three hooks (this file, `--hook pre|post|stop`) reproduce the OpenRouter loop's rules:
  PreToolUse   rewrites every Bash command to run under `sandbox-exec` (network denied, writes confined to
               the episode folder) with the shimmed `sculta` / `blender` first on PATH
  PostToolUse  grades new builds; stops the session at the first passing build, after 3 builds, or at the
               bash-call cap
  Stop         when the agent stops early, sends the same grader feedback / "nothing built yet" nudge
"""
from __future__ import annotations

import fcntl
import json
import os
import shlex
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

BENCH = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH))

import eval_cold_start as ecs  # noqa: E402
from cold_start_props import PROP_BY_ID, Prop  # noqa: E402

CLAUDE_BIN = os.environ.get("CLAUDE_BIN") or str(Path.home() / ".local/bin/claude")


# ----------------------------------------------------------------------------- episode state (shared with hooks)

@contextmanager
def locked_state(root: Path) -> Iterator[Dict[str, Any]]:
    path = root / "state.json"
    with open(root / "state.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        st = json.loads(path.read_text())
        yield st
        path.write_text(json.dumps(st))
        fcntl.flock(lk, fcntl.LOCK_UN)


def attach_sandbox(root: Path, arm: str, calls_seen: int) -> ecs.Sandbox:
    sb = ecs.Sandbox.__new__(ecs.Sandbox)
    sb.arm, sb.root = arm, root
    sb.work, sb.log, sb.shims = root / "work", root / "log", root / "shims"
    sb.profile = root / "sandbox.sb"
    sb.bin = root / "bin"
    sb.calls_seen = calls_seen
    return sb


def hook_main(kind: str) -> None:
    root = Path(os.environ["COLD_EP"])
    data = json.loads(sys.stdin.read() or "{}")
    if kind == "pre":  # normally served by the standalone hooks/pre script (see write_settings)
        raise SystemExit("pre hook is the standalone script written by write_settings()")

    if kind == "post":
        tid = data.get("tool_use_id") or ""
        wrapped_log = root / "log" / "wrapped.log"
        wrapped = wrapped_log.exists() and tid and tid in wrapped_log.read_text().split()
        if not wrapped:
            # The PreToolUse rewrite did not apply, so this command ran outside the sandbox. Void the episode;
            # it is re-run on resume. (Claude Code runs with an empty PATH, so such a command finds no tools.)
            with locked_state(root) as st:
                st["end_reason"] = st["end_reason"] or "unsandboxed_command"
                st["end_tool_id"] = st.get("end_tool_id") or tid
                st["unsandboxed"].append({"id": tid, "command": (data.get("tool_input") or {}).get("command", "")})
            (root / "ended").touch()
            return
        with locked_state(root) as st:
            prop = PROP_BY_ID[st["prop"]]
            sb = attach_sandbox(root, st["arm"], st["calls_seen"])
            new = ecs.collect_attempts(sb, prop, Path(st["sculta_bin"]), len(st["attempts"]))
            st["calls_seen"] = sb.calls_seen
            st["attempts"].extend(new)
            st["tool_calls"] += 1
            for a in new:
                st["attempt_tool_ids"][str(a["index"])] = data.get("tool_use_id")
            if any(a["passed"] for a in new):
                st["end_reason"] = "passed"
            elif len(st["attempts"]) >= ecs.MAX_ATTEMPTS:
                st["end_reason"] = "attempt_cap"
            elif st["tool_calls"] >= ecs.MAX_TOOL_CALLS:
                st["end_reason"] = "tool_call_cap"
            if st["end_reason"] and not st.get("end_tool_id"):
                st["end_tool_id"] = data.get("tool_use_id")
            end = st["end_reason"]
        if end:
            # `continue: false` does not stop a -p session, so the runner kills it when this marker appears,
            # and PreToolUse refuses any command in between.
            (root / "ended").touch()
        return

    if kind == "stop":
        with locked_state(root) as st:
            if st["end_reason"]:
                return
            if not st["attempts"]:
                if st["nudges"] >= ecs.MAX_NUDGES:
                    st["end_reason"] = "never_built"
                    (root / "ended").touch()
                    return
                st["nudges"] += 1
                fb = "Nothing has been built yet: write the script and run the build command with the bash tool."
            else:
                last = st["attempts"][-1]
                reasons = "; ".join(last["grade"]["fail_reasons"]) or "build failed"
                fb = f"The grader rejected your latest build: {reasons}. Fix the model and rebuild."
                st["feedback"] += 1
                if st["feedback"] > ecs.MAX_ATTEMPTS:
                    st["end_reason"] = "feedback_cap"
                    (root / "ended").touch()
                    return
            st["feedback_log"].append({"t": time.time(), "content": fb})
        print(json.dumps({"decision": "block", "reason": fb}))
        return
    raise SystemExit(f"unknown hook {kind}")


# ----------------------------------------------------------------------------- episode runner

class ClaudeCodeClient:
    """Marker object so the generic runner can print/label the model."""

    def __init__(self, model: str, effort: Optional[str] = None):
        self.model = model
        self.effort = effort


def claude_cmd(model: str, prompt: str, settings: Path) -> List[str]:
    return [
        CLAUDE_BIN, "-p", prompt,
        "--model", model,
        "--tools", "Bash",
        "--system-prompt", ecs.SYSTEM_PROMPT,
        "--settings", str(settings),
        "--setting-sources", "project",
        "--strict-mcp-config",
        "--no-session-persistence",
        "--max-turns", str(ecs.MAX_API_CALLS),
        "--permission-mode", "bypassPermissions",
        "--output-format", "stream-json", "--verbose",
    ]


def write_settings(root: Path) -> Path:
    # Claude Code prints a blocking hook's command next to its message ("[cmd]: reason"), so the hook is a
    # neutral launcher inside the (unreadable) episode root rather than a path into the repo.
    launcher = root / "hooks" / "grader"
    launcher.parent.mkdir(exist_ok=True)
    # PreToolUse: stdlib only, no lock, no harness imports, so it cannot be starved by a grading PostToolUse
    # (a 30 s hook timeout makes Claude Code run the ORIGINAL command). Each wrapped command first records its
    # tool_use_id in log/wrapped.log; PostToolUse voids the episode if the id is missing.
    sb = attach_sandbox(root, json.loads((root / "state.json").read_text())["arm"], 0)
    envs = " ".join(f"{k}={shlex.quote(v)}" for k, v in sb.env().items())
    pre = root / "hooks" / "pre"
    pre.write_text(
        f"#!{sys.executable} -S\nimport json, shlex, sys\n"
        "import os\n"
        f"if os.path.exists({str(root / 'ended')!r}):\n"
        "    print(json.dumps({'hookSpecificOutput': {'hookEventName': 'PreToolUse', 'permissionDecision': 'deny',"
        " 'permissionDecisionReason': 'The task is finished.'}}))\n"
        "    sys.exit(0)\n"
        "d = json.loads(sys.stdin.read() or '{}')\n"
        "ti = d.get('tool_input') or {}\n"
        "tid = str(d.get('tool_use_id') or 'none')\n"
        f"mark = '/bin/echo ' + shlex.quote(tid) + ' >> ' + {shlex.quote(str(root / 'log' / 'wrapped.log'))!r} + '; '\n"
        f"cmd = mark + {('/usr/bin/env -i ' + envs + ' /usr/bin/sandbox-exec -f ' + shlex.quote(str(sb.profile)) + ' /bin/bash -c ')!r}"
        " + shlex.quote(ti.get('command', '')) + ' < /dev/null'\n"
        "print(json.dumps({'hookSpecificOutput': {'hookEventName': 'PreToolUse', 'permissionDecision': 'allow',"
        " 'updatedInput': dict(ti, command=cmd)}}))\n")
    pre.chmod(0o755)
    launcher.write_text(f"#!{sys.executable}\nimport sys\nsys.path.insert(0, {str(BENCH)!r})\n"
                        "import cold_start_claude\ncold_start_claude.hook_main(sys.argv[1])\n")
    launcher.chmod(0o755)
    hook = str(launcher)
    settings = {
        "hooks": {
            "PreToolUse": [{"matcher": "Bash", "hooks": [{"type": "command", "command": str(pre), "timeout": 60}]}],
            "PostToolUse": [{"matcher": "Bash", "hooks": [{"type": "command", "command": f"{hook} post", "timeout": 180}]}],
            "Stop": [{"hooks": [{"type": "command", "command": f"{hook} stop", "timeout": 30}]}],
        },
        "permissions": {"allow": ["Bash"]},
    }
    p = root / "settings.json"
    p.write_text(json.dumps(settings))
    return p


def parse_stream(lines: List[str], end_tool_id: Optional[str] = None) -> Dict[str, Any]:
    """Collapse stream-json events into per-call usage, tool calls/results and the final result record.
    With `end_tool_id`, everything after that tool's result is dropped: the episode was over there."""
    calls: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []
    tool_uses: Dict[str, str] = {}
    tool_results: List[Tuple[str, str]] = []
    events: List[Dict[str, Any]] = []
    result: Dict[str, Any] = {}
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        try:
            e = json.loads(ln)
        except json.JSONDecodeError:
            continue
        events.append(e)
        t = e.get("type")
        if t == "assistant":
            msg = e.get("message") or {}
            mid = msg.get("id") or f"anon{len(order)}"
            if mid not in calls:
                calls[mid] = {"usage": {}, "content": []}
                order.append(mid)
            calls[mid]["usage"] = msg.get("usage") or calls[mid]["usage"]
            for c in msg.get("content") or []:
                calls[mid]["content"].append(c)
                if c.get("type") == "tool_use":
                    tool_uses[c.get("id")] = (c.get("input") or {}).get("command", "")
        elif t == "user":
            for c in (e.get("message") or {}).get("content") or []:
                if isinstance(c, dict) and c.get("type") == "tool_result":
                    content = c.get("content")
                    if isinstance(content, list):
                        content = "\n".join(x.get("text", "") for x in content if isinstance(x, dict))
                    tool_results.append((c.get("tool_use_id"), str(content or "")))
                    if end_tool_id and c.get("tool_use_id") == end_tool_id:
                        return {"calls": [calls[m] for m in order], "tool_uses": tool_uses,
                                "tool_results": tool_results, "events": events, "result": result, "cut": True}
        elif t == "result":
            result = e
    return {"calls": [calls[m] for m in order], "tool_uses": tool_uses, "tool_results": tool_results,
            "events": events, "result": result}


def run_episode_claude(client: ClaudeCodeClient, arm: str, prop: Prop, rep: int, sculta_bin: Path,
                       blender_bin: str, scratch_root: Path) -> ecs.Episode:
    ep = ecs.Episode(arm=arm, model=client.model, prop=prop, rep=rep)
    root = Path(tempfile.mkdtemp(prefix="ep_", dir=scratch_root))
    ecs.Sandbox(arm, sculta_bin, blender_bin, root)  # creates work/, log/, shims and the sandbox profile
    (root / "state.json").write_text(json.dumps({
        "arm": arm, "prop": prop.id, "sculta_bin": str(sculta_bin), "attempts": [], "calls_seen": 0,
        "tool_calls": 0, "nudges": 0, "feedback": 0, "end_reason": "", "commands": [], "feedback_log": [],
        "attempt_tool_ids": {}, "unsandboxed": [],
    }))
    settings = write_settings(root)
    prompt = ecs.user_prompt(arm, prop)
    ep.messages = [{"role": "system", "content": ecs.SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDE_CODE_", "CLAUDECODE", "ANTHROPIC_"))}
    empty_bin = root / "nobin"
    empty_bin.mkdir(exist_ok=True)
    (empty_bin / "security").symlink_to("/usr/bin/security")  # Claude Code reads its login via `security`
    # Near-empty PATH: if a PreToolUse rewrite ever fails to apply, the raw command finds no cat/curl/sculta/
    # blender by name; PostToolUse then voids the episode (see hook_main).
    env.update(COLD_EP=str(root), COLD_ARM=arm, PATH=str(empty_bin), SHELL="/bin/bash")
    if client.effort:
        env["CLAUDE_CODE_EFFORT_LEVEL"] = client.effort
    out_f, err_f = root / "stream.jsonl", root / "stderr.txt"
    with open(out_f, "w") as fo, open(err_f, "w") as fe:
        proc = subprocess.Popen(claude_cmd(client.model, prompt, settings), cwd=root / "work", env=env,
                                stdout=fo, stderr=fe, stdin=subprocess.DEVNULL, text=True)
        t0, killed = time.time(), ""
        limit = float(os.environ.get("COLD_START_EPISODE_TIMEOUT", "3600"))
        while proc.poll() is None:
            if (root / "ended").exists():
                time.sleep(0.5)
                killed = "episode over"
                break
            if time.time() - t0 > limit:
                killed = f"episode timed out after {limit:.0f}s"
                break
            time.sleep(0.25)
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    stderr = err_f.read_text() + (f"\n[harness] {killed}" if killed else "")
    st = json.loads((root / "state.json").read_text())
    parsed = parse_stream(out_f.read_text().splitlines(), st.get("end_tool_id"))

    for c in parsed["calls"]:
        u = c["usage"] or {}
        prompt_toks = int(u.get("input_tokens") or 0) + int(u.get("cache_creation_input_tokens") or 0) + \
            int(u.get("cache_read_input_tokens") or 0)
        ep.prompt_tokens += prompt_toks
        ep.completion_tokens += int(u.get("output_tokens") or 0)
        ep.reasoning_tokens += int((u.get("output_tokens_details") or {}).get("thinking_tokens") or 0)
        ep.api_calls += 1
        ep.tool_log.append({"type": "assistant", "content": c["content"], "usage": u})
    ep.cost_usd = float(parsed["result"].get("total_cost_usd") or 0.0)
    attempt_ids = set(st["attempt_tool_ids"].values())
    failed_ids = {st["attempt_tool_ids"][str(a["index"])] for a in st["attempts"] if not a["exec_ok"]}
    for tid, out in parsed["tool_results"]:
        cmd = parsed["tool_uses"].get(tid, "")
        n = ecs.toks(out)
        ep.tool_output_tokens += n
        if tid not in attempt_ids and ecs.DOC_CMD_RE.search(cmd or ""):
            ep.doc_tokens += n
        if tid in failed_ids:
            ep.error_tokens += n
        ep.tool_log.append({"type": "tool", "id": tid, "command": cmd, "output": out})
    for fb in st["feedback_log"]:
        ep.tool_log.append({"type": "grader_feedback", **fb})
    ep.tool_calls = st["tool_calls"]
    ep.nudges = st["nudges"]
    ep.attempts = st["attempts"]
    res = parsed["result"]
    if (not res and not parsed.get("cut") and not st["end_reason"]) or res.get("is_error") or \
            (ep.api_calls and not ep.prompt_tokens):
        err_text = (res.get("result") if res else "") or stderr[-500:]
        if not ep.attempts:
            ep.api_error = f"claude -p failed: {str(err_text)[:300]}"
    if killed.startswith("episode timed out"):
        # --max-turns bounds the agent, so a wall-clock timeout is the host (load, swap, a stalled hook):
        # void the episode so a resume reruns it instead of scoring it as the agent's failure.
        ep.api_error = f"infra: {killed}"
    if st.get("unsandboxed"):
        ep.api_error = f"unsandboxed command (PreToolUse rewrite did not apply): {st['unsandboxed'][0]['command'][:200]}"
    ep.end_reason = st["end_reason"] or ("api_error" if ep.api_error else
                                         ("max_turns" if res.get("subtype") == "error_max_turns" else "agent_stopped"))
    ep.tool_log.append({"type": "result", "result": res, "stderr": stderr[-2000:]})
    if not os.environ.get("COLD_START_KEEP_SCRATCH"):
        import shutil
        shutil.rmtree(root, ignore_errors=True)
    return ep


def probe_overhead(model: str, scratch_root: Path) -> Dict[str, Any]:
    """Prompt tokens Claude Code adds to every call (system prompt, Bash tool schema, attachments)."""
    root = Path(tempfile.mkdtemp(prefix="probe_", dir=scratch_root))
    (root / "work").mkdir()
    settings = root / "settings.json"
    settings.write_text("{}")
    text = "Reply with the single word DONE."
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDE_CODE_", "CLAUDECODE", "ANTHROPIC_"))}
    p = subprocess.run(claude_cmd(model, text, settings), cwd=root / "work", env=env, capture_output=True,
                       text=True, timeout=300, stdin=subprocess.DEVNULL)
    parsed = parse_stream(p.stdout.splitlines())
    if not parsed["calls"]:
        raise RuntimeError(f"claude -p probe failed for {model}: {(parsed['result'] or {}).get('result') or p.stderr[-400:]}")
    u = parsed["calls"][0]["usage"]
    prompt_toks = int(u.get("input_tokens") or 0) + int(u.get("cache_creation_input_tokens") or 0) + \
        int(u.get("cache_read_input_tokens") or 0)
    return {"model": model, "first_call_prompt_tokens": prompt_toks,
            "per_call_overhead": max(0, prompt_toks - ecs.toks(ecs.SYSTEM_PROMPT) - ecs.toks(text)),
            "reply": str((parsed["result"] or {}).get("result"))[:40]}


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--hook":
        hook_main(sys.argv[2])
    elif len(sys.argv) >= 2 and sys.argv[1] == "--probe":
        print(json.dumps(probe_overhead(sys.argv[2] if len(sys.argv) > 2 else "claude-haiku-5-5",
                                        Path(tempfile.mkdtemp())), indent=2))
    else:
        raise SystemExit("usage: cold_start_claude.py --hook pre|post|stop | --probe MODEL")
