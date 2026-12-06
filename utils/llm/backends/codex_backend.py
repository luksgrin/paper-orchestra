# Copyright 2026 Google LLC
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

"""The ``codex`` backend: one ``codex exec`` per call. UNVERIFIED.

This backend has never been run against a real Codex CLI: it is built from
the official documentation only (learn.chatgpt.com "Non-interactive mode",
"Command line options" and "Sample configuration", read 2026-12-06; see
spikes/agent_cli/FINDINGS.md). Treat every flag below as an assumption.

Command (prompt on stdin via ``-``)::

    codex exec --json --ephemeral --skip-git-repo-check --sandbox read-only
      --cd <tmp> --output-last-message <ctl>/last_message.txt
      -c approval_policy="never" -c web_search="live"|"disabled"
      -c developer_instructions=<framing + system> -c project_doc_max_bytes=0
      [--model <model>] [--image=<png> ...] -

Notes:
  * Codex reads files through its shell tool, so the shell cannot be
    removed; ``--sandbox read-only`` is what prevents writes.
  * Images (including PDF pages rendered to PNG) are attached with
    ``--image``; the PDF's extracted text sits in the working directory.
  * ``project_doc_max_bytes=0`` is meant to stop AGENTS.md from being
    embedded (assumed from the key's documented meaning).
  * The final answer is read from the ``--output-last-message`` file, falling
    back to the last ``item.completed`` event of type ``agent_message``.

Temperature is not passed and is ignored.
"""

from __future__ import annotations

import json
import os
from typing import List, Optional

from utils.llm.backends.agent_cli import (
    _ANTHROPIC,
    _GEMINI,
    AUTH_PATTERN,
    USAGE_LIMIT_PATTERN,
    AgentCLIBackend,
    AgentCLIError,
    AgentCLIFatalError,
    CallContext,
    CallOutcome,
    Invocation,
    ProcessResult,
    matches,
)
from utils.llm.types import CAP_IMAGE_IN, CAP_PDF, CAP_WEB_SEARCH, UsageLimitError

LAST_MESSAGE_FILENAME = "last_message.txt"
MAX_SYSTEM_ARG_BYTES = 100_000


def toml_string(value: str) -> str:
    """A TOML basic string (a JSON string literal is one)."""
    return json.dumps(value)


def _events(stdout: str) -> List[dict]:
    events = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events


def classify_codex_failure(messages: List[str], stderr: str) -> Exception:
    """All assumed: the docs name the ``error`` and ``turn.failed`` events but
    not the wording of auth, model or usage-limit failures."""
    message = " | ".join([m for m in messages if m] + [stderr.strip()[-1000:]]).strip(
        " |"
    )
    if matches(USAGE_LIMIT_PATTERN, message):
        return UsageLimitError(f"codex usage limit: {message[:500]}")
    if matches(AUTH_PATTERN, message):
        return AgentCLIFatalError(
            f"codex is not logged in or its credentials were refused: {message[:500]}. "
            "Run `codex login`."
        )
    if matches(
        r"model[^.\n]{0,80}(not found|does not exist|not supported|unknown|invalid)|"
        r"unknown model|invalid model",
        message,
    ):
        return AgentCLIFatalError(f"codex rejected the model: {message[:500]}.")
    return AgentCLIError(f"codex call failed: {message[:1000] or 'no output'}")


class CodexBackend(AgentCLIBackend):
    name = "codex"
    # PDFs are rendered to page images + text, so "pdf" is supported.
    capabilities = {CAP_PDF, CAP_IMAGE_IN, CAP_WEB_SEARCH}
    binary_name = "codex"
    binary_env_var = "PAPER_ORCHESTRA_CODEX_BIN"
    native_pdf = False
    foreign_model_pattern = rf"^({_GEMINI}|{_ANTHROPIC})"
    verified = False

    def build_invocation(self, ctx: CallContext, binary: str) -> Invocation:
        system, stdin = ctx.system, ctx.prompt
        if len(system.encode("utf-8")) > MAX_SYSTEM_ARG_BYTES:
            stdin = (
                "<system_instructions>\n" + system + "\n</system_instructions>\n\n"
            ) + stdin
            system = ""
        argv = [
            binary,
            "exec",
            "--json",
            "--ephemeral",
            "--skip-git-repo-check",
            "--sandbox",
            "read-only",
            "--cd",
            ctx.workdir,
            "--output-last-message",
            os.path.join(ctx.ctldir, LAST_MESSAGE_FILENAME),
            "-c",
            'approval_policy="never"',
            "-c",
            "web_search=" + toml_string("live" if ctx.web_search else "disabled"),
            "-c",
            "project_doc_max_bytes=0",
        ]
        if system:
            argv += ["-c", "developer_instructions=" + toml_string(system)]
        if ctx.model:
            argv += ["--model", ctx.model]
        argv += [f"--image={path}" for path in ctx.image_paths]
        argv.append("-")
        return Invocation(argv=argv, env=self.build_env(ctx.workdir), stdin=stdin)

    def parse_output(self, result: ProcessResult, ctx: CallContext) -> CallOutcome:
        events = _events(result.stdout)
        messages: List[str] = []
        last_agent_message: Optional[str] = None
        thread_id = None
        for ev in events:
            kind = ev.get("type")
            if kind == "thread.started":
                thread_id = ev.get("thread_id")
            elif kind == "error":
                messages.append(str(ev.get("message") or ev))
            elif kind == "turn.failed":
                messages.append(str((ev.get("error") or {}).get("message") or ev))
            elif kind == "item.completed":
                item = ev.get("item") or {}
                if item.get("type") == "agent_message":
                    last_agent_message = item.get("text")
        ctx.session_id = thread_id
        if messages or result.returncode not in (0, None):
            raise classify_codex_failure(messages, result.stderr)
        text = None
        path = os.path.join(ctx.ctldir, LAST_MESSAGE_FILENAME)
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                text = fh.read()
        if not (text and text.strip()):
            text = last_agent_message
        return CallOutcome(text=text, session_id=thread_id)
