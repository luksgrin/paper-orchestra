# Copyright 2026 luksgrin
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Phase 0 spike: drive Claude Code (`claude -p`) headless. Standard library only.

    python spikes/agent_cli/claude_code.py            # PDF -> JSON check from PLAN.md
    python spikes/agent_cli/claude_code.py latency    # 3 x "reply with the word ok"
    python spikes/agent_cli/claude_code.py web        # one web-search call

See FINDINGS.md for what each flag does and why it is there.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time

CLAUDE = shutil.which("claude") or "claude"

# Used when the caller gives no system prompt. Replacing Claude Code's default
# system prompt cuts ~25k cached tokens per call; the agent still gets tool docs.
DEFAULT_SYSTEM = (
    "You answer exactly one request. Files you may need are in the current "
    "working directory; read them with the Read tool. Do not try to edit files "
    "or run commands. Return only the requested output."
)

# Inherited from a parent Claude Code session. Nested `claude -p` works with
# them set, but CLAUDE_CODE_MESSAGING_SOCKET makes the child attach to the
# parent's messaging socket, so the backend strips them all.
_STRIP_PREFIXES = ("CLAUDECODE", "CLAUDE_CODE_", "CLAUDE_PID", "CLAUDE_EFFORT")


def _env(workdir: str) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith(_STRIP_PREFIXES)}
    env["PWD"] = workdir
    return env


def build_cmd(
    system: str | None, web_search: bool, model: str | None, schema: dict | None
) -> list[str]:
    tools = ["Read"] + (["WebSearch"] if web_search else [])
    cmd = [
        CLAUDE,
        "-p",  # prompt comes from stdin
        "--output-format",
        "json",  # one JSON object on stdout
        "--no-session-persistence",  # no transcript on disk, cannot be resumed
        "--setting-sources",
        "",  # ignore user/project/local settings and CLAUDE.md/AGENTS.md
        "--strict-mcp-config",  # no MCP servers (incl. claude.ai connectors)
        "--disable-slash-commands",  # no skills/commands in the prompt
        "--tools",
        ",".join(tools),  # the ONLY built-in tools that exist this session
        "--permission-mode",
        "dontAsk",  # anything not pre-approved is denied, never prompts
        "--system-prompt",
        system or DEFAULT_SYSTEM,
    ]
    if web_search:
        # WebSearch is not auto-approved in dontAsk mode; Read is.
        cmd += ["--allowedTools", "WebSearch"]
    if model:
        cmd += ["--model", model]
    if schema is not None:
        cmd += ["--json-schema", json.dumps(schema)]
    return cmd


def run(
    prompt: str,
    files: list[str] | tuple = (),
    system: str | None = None,
    web_search: bool = False,
    timeout: int = 600,
    model: str | None = None,
    schema: dict | None = None,
    keep_dir: bool = False,
) -> dict:
    # Must not live under a Claude Code session scratchpad: Claude Code refuses
    # to load anything from such paths, which would hide config-loading bugs.
    workdir = os.path.realpath(tempfile.mkdtemp(prefix="po-claude-"))
    try:
        for f in files:
            shutil.copy(f, workdir)
        cmd = build_cmd(system, web_search, model, schema)
        t0 = time.monotonic()
        proc = subprocess.Popen(
            cmd,
            cwd=workdir,
            env=_env(workdir),
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        try:
            out, err = proc.communicate(prompt, timeout=timeout)
            rc, timed_out = proc.returncode, False
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            out, err = proc.communicate()
            rc, timed_out = proc.returncode, True
        seconds = time.monotonic() - t0

        result = {
            "text": None,
            "parsed": None,
            "raw": out,
            "stderr": err,
            "returncode": rc,
            "seconds": seconds,
            "timed_out": timed_out,
            "is_error": True,
            "error": None,
            "permission_denials": [],
        }
        if timed_out:
            result["error"] = "timeout"
            return result
        try:
            data = json.loads(out)
        except json.JSONDecodeError:
            result["error"] = f"non-JSON stdout (rc={rc}): {err.strip()[:500]}"
            return result
        result["is_error"] = bool(data.get("is_error")) or rc != 0
        result["permission_denials"] = data.get("permission_denials") or []
        if result["is_error"]:
            # e.g. api_error="no_credential", result="Not logged in · Please run /login"
            result["error"] = (
                data.get("api_error") or data.get("subtype") or data.get("result")
            )
        if schema is not None and data.get("structured_output") is not None:
            result["parsed"] = data["structured_output"]
            result["text"] = json.dumps(data["structured_output"])
        else:
            result["text"] = data.get("result")
        return result
    finally:
        if not keep_dir:
            shutil.rmtree(workdir, ignore_errors=True)


HERE = os.path.dirname(os.path.abspath(__file__))
PDF = os.path.join(HERE, "fixtures", "tiny.pdf")
PNG = os.path.join(
    HERE,
    "..",
    "..",
    "tests",
    "fixtures",
    "synthetic_paper",
    "raw_materials",
    "figures",
    "accuracy_vs_epochs.png",
)
CHECK_PROMPT = (
    "Read ./tiny.pdf and ./accuracy_vs_epochs.png. Reply with a JSON object with keys "
    '"codeword" (the secret codeword in the PDF), "accuracy" (the CIFAR-100 accuracy '
    'stated in the PDF, as a number), "legend" (list of legend labels in the PNG) and '
    '"best_at_300" (the legend label of the highest curve at epoch 300).'
)
CHECK_SCHEMA = {
    "type": "object",
    "properties": {
        "codeword": {"type": "string"},
        "accuracy": {"type": "number"},
        "legend": {"type": "array", "items": {"type": "string"}},
        "best_at_300": {"type": "string"},
    },
    "required": ["codeword", "accuracy", "legend", "best_at_300"],
}


def _summary(r: dict) -> dict:
    return {
        k: r[k]
        for k in (
            "text",
            "parsed",
            "returncode",
            "seconds",
            "is_error",
            "error",
            "permission_denials",
            "timed_out",
        )
    }


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    if mode == "latency":
        for _ in range(3):
            r = run("Reply with the word ok", timeout=120)
            print(f"{r['seconds']:.2f}s text={r['text']!r} rc={r['returncode']}")
    elif mode == "web":
        r = run(
            "Find one arXiv paper on knowledge distillation from 2026 with a web search. "
            "Reply with only its title and arXiv URL on one line.",
            web_search=True,
        )
        print(json.dumps(_summary(r), indent=2))
    elif mode == "timeout":
        print(json.dumps(_summary(run("Reply with the word ok", timeout=1)), indent=2))
    else:
        r = run(CHECK_PROMPT, files=[PDF, PNG], schema=CHECK_SCHEMA)
        print(json.dumps(_summary(r), indent=2))
        print(
            "parsed JSON:",
            r["parsed"] if r["parsed"] is not None else json.loads(r["text"]),
        )
