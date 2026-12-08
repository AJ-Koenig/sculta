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
    if kind == "pre":
        cmd = (data.get("tool_input") or {}).get("command", "")
        sb = attach_sandbox(root, os.environ["COLD_ARM"], 0)
        envs = " ".join(f"{k}={shlex.quote(v)}" for k, v in sb.env().items())
        wrapped = (f"/usr/bin/env -i {envs} /usr/bin/sandbox-exec -f {shlex.quote(str(sb.profile))} "
                   f"/bin/bash -c {shlex.quote(cmd)} < /dev/null")
        with locked_state(root) as st:
            st["commands"].append({"id": data.get("tool_use_id"), "command": cmd, "t": time.time()})
        print(json.dumps({"hookSpecificOutput": {
            "hookEventName": "PreToolUse", "permissionDecision": "allow",
            "updatedInput": {**(data.get("tool_input") or {}), "command": wrapped}}}))
        return

    if kind == "post":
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
            end = st["end_reason"]
        if end:
            print(json.dumps({"continue": False, "stopReason": f"benchmark episode over: {end}"}))
        return

    if kind == "stop":
        with locked_state(root) as st:
            if st["end_reason"]:
                return
            if not st["attempts"]:
                if st["nudges"] >= ecs.MAX_NUDGES:
                    st["end_reason"] = "never_built"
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
    launcher.write_text(f"#!{sys.executable}\nimport sys\nsys.path.insert(0, {str(BENCH)!r})\n"
                        "import cold_start_claude\ncold_start_claude.hook_main(sys.argv[1])\n")
    launcher.chmod(0o755)
    hook = str(launcher)
    settings = {
        "hooks": {
            "PreToolUse": [{"matcher": "Bash", "hooks": [{"type": "command", "command": f"{hook} pre", "timeout": 30}]}],
            "PostToolUse": [{"matcher": "Bash", "hooks": [{"type": "command", "command": f"{hook} post", "timeout": 180}]}],
            "Stop": [{"hooks": [{"type": "command", "command": f"{hook} stop", "timeout": 30}]}],
        },
        "permissions": {"allow": ["Bash"]},
    }
    p = root / "settings.json"
    p.write_text(json.dumps(settings))
    return p


def parse_stream(lines: List[str]) -> Dict[str, Any]:
    """Collapse stream-json events into per-call usage, tool calls/results and the final result record."""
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
        "attempt_tool_ids": {},
    }))
    settings = write_settings(root)
    prompt = ecs.user_prompt(arm, prop)
    ep.messages = [{"role": "system", "content": ecs.SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDE_CODE_", "CLAUDECODE", "ANTHROPIC_"))}
    env.update(COLD_EP=str(root), COLD_ARM=arm)
    if client.effort:
        env["CLAUDE_CODE_EFFORT_LEVEL"] = client.effort
    try:
        p = subprocess.run(claude_cmd(client.model, prompt, settings), cwd=root / "work", env=env,
                           capture_output=True, text=True, timeout=1800, stdin=subprocess.DEVNULL)
        out_lines, stderr = p.stdout.splitlines(), p.stderr
    except subprocess.TimeoutExpired as e:
        out_lines = (e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")).splitlines()
        stderr = "episode timed out after 1800s"
    parsed = parse_stream(out_lines)
    st = json.loads((root / "state.json").read_text())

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
    if not res or res.get("is_error") or (ep.api_calls and not ep.prompt_tokens):
        err_text = (res.get("result") if res else "") or stderr[-500:]
        if not ep.attempts:
            ep.api_error = f"claude -p failed: {str(err_text)[:300]}"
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
