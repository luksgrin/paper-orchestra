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

"""Phase 0 spike: drive Codex (`codex exec`) headless. Standard library only.

    python spikes/agent_cli/codex.py            # PDF -> JSON check from PLAN.md
    python spikes/agent_cli/codex.py latency    # 3 x "reply with the word ok"
    python spikes/agent_cli/codex.py web        # one web-search call

UNVERIFIED: the Codex CLI is not installed on the machine this spike ran on
(`codex` resolves only to a cmux shim whose target is missing, and ~/.codex
does not exist), so nothing here has been executed against a real `codex`.
Every flag below comes from the official docs (learn.chatgpt.com /
developers.openai.com, "Non-interactive mode", "Command line options",
"Sample configuration"); see FINDINGS.md. Run this once Codex is installed
and logged in, and fix whatever the docs got wrong.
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

CODEX = shutil.which("codex") or "codex"
PDFTOPPM = shutil.which("pdftoppm")
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".gif", ".webp")

DEFAULT_SYSTEM = (
    "You answer exactly one request. Files you may need are in the current "
    "working directory. Do not modify any file. Return only the requested output."
)


def _toml_str(s: str) -> str:
    return json.dumps(s)  # a JSON string literal is a valid TOML basic string


def build_cmd(
    workdir: str,
    system: str | None,
    web_search: bool,
    model: str | None,
    schema_path: str | None,
    last_msg_path: str,
    images: list[str],
    ignore_user_config: bool,
) -> list[str]:
    cmd = [
        CODEX,
        "exec",
        "--json",  # JSONL events on stdout (progress otherwise goes to stderr)
        "--ephemeral",  # do not persist the session rollout
        "--skip-git-repo-check",  # temp dir is not a git repo
        "--sandbox",
        "read-only",  # default for exec; stated explicitly. Shell runs but cannot write.
        "--cd",
        workdir,
        "--output-last-message",
        last_msg_path,
        "-c",
        'approval_policy="never"',  # never wait for an approval in headless mode
        "-c",
        f"web_search={_toml_str('live' if web_search else 'disabled')}",
        "-c",
        f"developer_instructions={_toml_str(system or DEFAULT_SYSTEM)}",
        "-c",
        "project_doc_max_bytes=0",  # do not embed AGENTS.md (assumed from the key's description)
    ]
    if ignore_user_config:
        cmd.append(
            "--ignore-user-config"
        )  # skip $CODEX_HOME/config.toml; auth is separate
    if model:
        cmd += ["--model", model]
    if schema_path:
        cmd += ["--output-schema", schema_path]
    for img in images:
        cmd += ["--image", img]
    cmd.append("-")  # read the prompt from stdin
    return cmd


def run(
    prompt: str,
    files: list[str] | tuple = (),
    system: str | None = None,
    web_search: bool = False,
    timeout: int = 600,
    model: str | None = None,
    schema: dict | None = None,
    pdf_as_png: bool = True,
    ignore_user_config: bool = False,
    keep_dir: bool = False,
) -> dict:
    workdir = os.path.realpath(tempfile.mkdtemp(prefix="po-codex-"))
    # Keep our own control files outside the agent's working directory.
    ctl = os.path.realpath(tempfile.mkdtemp(prefix="po-codex-ctl-"))
    try:
        images = []
        for f in files:
            dst = os.path.join(workdir, os.path.basename(f))
            shutil.copy(f, dst)
            if f.lower().endswith(IMAGE_EXT):
                images.append(dst)  # attach images directly to the prompt
            elif pdf_as_png and f.lower().endswith(".pdf") and PDFTOPPM:
                # Codex has no PDF reader tool; it would have to shell out to
                # pdftotext inside the sandbox. Attach page renders instead.
                stem = os.path.join(
                    ctl, os.path.splitext(os.path.basename(f))[0] + "-page"
                )
                subprocess.run([PDFTOPPM, "-png", "-r", "110", f, stem], check=True)
                images += sorted(
                    os.path.join(ctl, p)
                    for p in os.listdir(ctl)
                    if p.startswith(os.path.basename(stem)) and p.endswith(".png")
                )
        schema_path = None
        if schema is not None:
            schema_path = os.path.join(ctl, "schema.json")
            with open(schema_path, "w") as fh:
                json.dump(schema, fh)
        last_msg_path = os.path.join(ctl, "last_message.txt")
        cmd = build_cmd(
            workdir,
            system,
            web_search,
            model,
            schema_path,
            last_msg_path,
            images,
            ignore_user_config,
        )

        env = dict(os.environ, PWD=workdir)
        t0 = time.monotonic()
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=workdir,
                env=env,
                text=True,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
        except FileNotFoundError as e:
            return {
                "text": None,
                "parsed": None,
                "raw": "",
                "stderr": str(e),
                "returncode": None,
                "seconds": 0.0,
                "timed_out": False,
                "is_error": True,
                "error": "codex executable not found",
            }
        try:
            out, err = proc.communicate(prompt, timeout=timeout)
            rc, timed_out = proc.returncode, False
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            out, err = proc.communicate()
            rc, timed_out = proc.returncode, True
        seconds = time.monotonic() - t0

        events, errors, last_agent_msg = [], [], None
        for line in out.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            events.append(ev)
            t = ev.get("type")
            if t == "error":
                errors.append(ev.get("message") or ev)
            elif t == "turn.failed":
                errors.append((ev.get("error") or {}).get("message") or ev)
            elif (
                t == "item.completed"
                and (ev.get("item") or {}).get("type") == "agent_message"
            ):
                last_agent_msg = ev["item"].get("text")
        text = None
        if os.path.exists(last_msg_path):
            with open(last_msg_path) as fh:
                text = fh.read()
        if not text:
            text = last_agent_msg
        parsed = None
        if schema is not None and text:
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                pass
        return {
            "text": text,
            "parsed": parsed,
            "raw": out,
            "stderr": err,
            "returncode": rc,
            "seconds": seconds,
            "timed_out": timed_out,
            "is_error": timed_out or rc != 0 or bool(errors),
            "error": "timeout"
            if timed_out
            else (
                errors[0]
                if errors
                else (err.strip()[-500:] or None)
                if rc != 0
                else None
            ),
        }
    finally:
        if not keep_dir:
            shutil.rmtree(workdir, ignore_errors=True)
            shutil.rmtree(ctl, ignore_errors=True)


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
    "Use ./tiny.pdf (its pages are also attached as images) and the attached "
    "accuracy_vs_epochs.png. Reply with a JSON object with keys "
    '"codeword" (the secret codeword in the PDF), "accuracy" (the CIFAR-100 accuracy '
    'stated in the PDF, as a number), "legend" (list of legend labels in the PNG) and '
    '"best_at_300" (the legend label of the highest curve at epoch 300).'
)
# OpenAI structured outputs need additionalProperties=false and every key required.
CHECK_SCHEMA = {
    "type": "object",
    "properties": {
        "codeword": {"type": "string"},
        "accuracy": {"type": "number"},
        "legend": {"type": "array", "items": {"type": "string"}},
        "best_at_300": {"type": "string"},
    },
    "required": ["codeword", "accuracy", "legend", "best_at_300"],
    "additionalProperties": False,
}


def _summary(r: dict) -> dict:
    return {
        k: r.get(k)
        for k in (
            "text",
            "parsed",
            "returncode",
            "seconds",
            "is_error",
            "error",
            "timed_out",
        )
    }


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    if mode == "latency":
        for _ in range(3):
            r = run("Reply with the word ok", timeout=120)
            print(
                f"{r['seconds']:.2f}s text={r['text']!r} rc={r['returncode']} err={r['error']}"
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
        r = run(CHECK_PROMPT, files=[PDF, PNG], schema=CHECK_SCHEMA)
        print(json.dumps(_summary(r), indent=2))
        if r["is_error"]:
            sys.exit(1)
        print(
            "parsed JSON:",
            r["parsed"] if r["parsed"] is not None else json.loads(r["text"]),
        )
