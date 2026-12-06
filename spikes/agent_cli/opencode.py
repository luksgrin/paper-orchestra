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

"""Phase 0 spike: drive opencode (`opencode run`) headless. Standard library only.

    python spikes/agent_cli/opencode.py            # PDF -> JSON check from PLAN.md
    python spikes/agent_cli/opencode.py latency    # 3 x "reply with the word ok"
    python spikes/agent_cli/opencode.py web        # one web-search call

See FINDINGS.md for what each setting does and why it is there.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

OPENCODE = shutil.which("opencode") or os.path.expanduser("~/.opencode/bin/opencode")
PDFTOPPM = shutil.which("pdftoppm")
AGENT = "po-oneshot"

DEFAULT_SYSTEM = (
    "You answer exactly one request. Files you may need are in the current "
    "working directory; read them with the read tool. Do not try to edit files "
    "or run commands. Return only the requested output."
)


def _config(system: str | None, web_search: bool) -> dict:
    # Rules are evaluated in order, last match wins. Project rules are appended
    # after opencode's built-in "allow everything" base policy, so deny-all
    # first, then re-allow the read-only tools. Denied tools disappear from the
    # model's tool list ("No tool named write is currently available").
    rules = [{"action": "*", "resource": "*", "effect": "deny"}]
    allowed = ["read", "glob", "grep"] + (
        ["websearch", "webfetch"] if web_search else []
    )
    rules += [{"action": a, "resource": "*", "effect": "allow"} for a in allowed]
    return {
        "$schema": "https://opencode.ai/config.json",
        "permissions": rules,
        "agents": {
            AGENT: {
                "description": "single read-only request",
                "mode": "primary",
                "system": system or DEFAULT_SYSTEM,
            }
        },
    }


def _env(workdir: str) -> dict:
    env = dict(os.environ)
    # opencode takes its project directory from $PWD, not from the process cwd.
    # Without this the inherited PWD wins and the agent runs (and writes!) in
    # the caller's directory.
    env["PWD"] = workdir
    env["OPENCODE_DISABLE_CLAUDE_CODE"] = "1"  # no ~/.claude skills / CLAUDE.md compat
    env["OPENCODE_DISABLE_AUTOUPDATE"] = "1"
    return env


def _pdf_pages_to_png(pdf: str, workdir: str) -> list[str]:
    """The configured default model (nvidia nemotron VL) rejects PDF input,
    so also render pages to PNG for models without native PDF support."""
    if not PDFTOPPM:
        return []
    stem = os.path.join(workdir, os.path.splitext(os.path.basename(pdf))[0] + "-page")
    subprocess.run([PDFTOPPM, "-png", "-r", "110", pdf, stem], check=True)
    return sorted(
        os.path.basename(p)
        for p in os.listdir(workdir)
        if p.startswith(os.path.basename(stem)) and p.endswith(".png")
    )


def _final_text(events: list[dict]) -> str:
    """Text parts of the last step (the one after the last tool call)."""
    steps, cur = [], []
    for ev in events:
        if ev.get("type") == "step_start":
            cur = []
            steps.append(cur)
        elif ev.get("type") == "text":
            cur.append(ev["part"].get("text", ""))
    for texts in reversed(steps):
        if texts:
            return "".join(texts)
    return ""


def parse_json_block(text: str):
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    body = m.group(1) if m else text
    start = min([i for i in (body.find("{"), body.find("[")) if i >= 0], default=0)
    return json.loads(body[start:])


def run(
    prompt: str,
    files: list[str] | tuple = (),
    system: str | None = None,
    web_search: bool = False,
    timeout: int = 600,
    model: str | None = None,
    pdf_as_png: bool = True,
    standalone: bool = True,
    keep_dir: bool = False,
) -> dict:
    workdir = os.path.realpath(tempfile.mkdtemp(prefix="po-opencode-"))
    try:
        notes = []
        for f in files:
            shutil.copy(f, workdir)
            if pdf_as_png and f.lower().endswith(".pdf"):
                pages = _pdf_pages_to_png(f, workdir)
                if pages:
                    notes.append(
                        f"{os.path.basename(f)} is also rendered page by page as: "
                        + ", ".join(pages)
                        + ". If you cannot read the PDF, read those images."
                    )
        if notes:
            prompt = prompt + "\n\n" + "\n".join(notes)
        with open(os.path.join(workdir, "opencode.json"), "w") as fh:
            json.dump(_config(system, web_search), fh)

        cmd = [OPENCODE, "run", "--format", "json", "--agent", AGENT]
        if standalone:
            # Private server that dies with this process. With the shared
            # background service, killing the client on timeout does NOT stop
            # the session: the server keeps generating.
            cmd.append("--standalone")
        if model:
            cmd += [
                "--model",
                model,
            ]  # provider/model, e.g. opencode/deepseek-v4.1-flash-free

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

        events, errors = [], []
        for line in out.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            ev = json.loads(line)
            events.append(ev)
            if ev.get("type") == "error":
                errors.append(ev.get("error"))
        denied = [
            ev["part"]
            for ev in events
            if ev.get("type") == "tool_use"
            and ev["part"].get("state", {}).get("status") == "error"
        ]
        text = _final_text(events)
        return {
            "text": text or None,
            "raw": out,
            "stderr": err,
            "returncode": rc,
            "seconds": seconds,
            "timed_out": timed_out,
            "is_error": timed_out or rc != 0 or bool(errors),
            "error": "timeout" if timed_out else (errors[0] if errors else None),
            "session_id": events[0].get("sessionID") if events else None,
            "failed_tool_calls": [
                (p.get("tool"), p["state"].get("error")) for p in denied
            ],
        }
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
    "Read ./tiny.pdf and ./accuracy_vs_epochs.png. Reply with only a JSON object with keys "
    '"codeword" (the secret codeword in the PDF), "accuracy" (the CIFAR-100 accuracy '
    'stated in the PDF, as a number), "legend" (list of legend labels in the PNG) and '
    '"best_at_300" (the legend label of the highest curve at epoch 300).'
)


def _summary(r: dict) -> dict:
    return {
        k: r[k]
        for k in (
            "text",
            "returncode",
            "seconds",
            "is_error",
            "error",
            "timed_out",
            "failed_tool_calls",
        )
    }


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    if mode == "latency":
        for standalone in (False, True):
            for _ in range(3):
                r = run("Reply with the word ok", timeout=120, standalone=standalone)
                print(
                    f"standalone={standalone} {r['seconds']:.2f}s text={r['text']!r} rc={r['returncode']}"
                )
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
        r = run(CHECK_PROMPT, files=[PDF, PNG])
        print(json.dumps(_summary(r), indent=2))
        print("parsed JSON:", parse_json_block(r["text"]))
