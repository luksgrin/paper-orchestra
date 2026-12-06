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

"""The ``opencode`` backend: one ``opencode run --standalone`` per call.

Command (prompt on stdin, verified with opencode v2.2.5; see
spikes/agent_cli/FINDINGS.md)::

    PWD=<tmp> OPENCODE_DISABLE_CLAUDE_CODE=1 OPENCODE_DISABLE_AUTOUPDATE=1 \\
      opencode run --standalone --format json --agent paper-orchestra
      [--model provider/model]

with ``<tmp>/opencode.json``::

    {"permissions": [deny *, allow read, glob, grep (+ websearch, webfetch)],
     "agents": {"paper-orchestra": {"mode": "primary", "system": ...}}}

Notes:
  * opencode takes its project directory from ``$PWD``, not the process cwd.
    With a stale ``PWD`` it runs (and writes) in the caller's directory.
  * The built-in base policy allows every tool, so the deny-all rule comes
    first; later rules win. Denied tools disappear from the model's tools.
  * ``--standalone`` runs a private server that dies with the process. With
    the shared background service, a killed call keeps generating.
  * There is no structured-output option; the request's parser does the work.
  * The configured default model may not read PDFs, so PDFs are also given
    as page images and extracted text (see ``AgentCLIBackend._render_pdf``).
  * opencode stores every session; ``after_call`` deletes the call's session.

Temperature is not passed (no CLI flag) and is ignored.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

from utils.llm.backends.agent_cli import (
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

AGENT_NAME = "paper-orchestra"
CONFIG_FILENAME = "opencode.json"
DELETE_SESSIONS_ENV_VAR = "PAPER_ORCHESTRA_OPENCODE_DELETE_SESSIONS"
SESSION_DELETE_TIMEOUT_SEC = 60

_FATAL_ERROR_TYPES = ("provider.no-route", "provider.not-found", "provider.auth")


def opencode_config(system: str, web_search: bool) -> dict:
    allowed = ["read", "glob", "grep"]
    if web_search:
        allowed += ["websearch", "webfetch"]
    rules = [{"action": "*", "resource": "*", "effect": "deny"}]
    rules += [{"action": a, "resource": "*", "effect": "allow"} for a in allowed]
    return {
        "$schema": "https://opencode.ai/config.json",
        "permissions": rules,
        "agents": {
            AGENT_NAME: {
                "description": "Answers one request from paper-orchestra (read-only).",
                "mode": "primary",
                "system": system,
            }
        },
    }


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


def final_text(events: List[dict]) -> Optional[str]:
    """The text parts of the last step that has any text."""
    steps: List[List[str]] = []
    current: Optional[List[str]] = None
    for ev in events:
        kind = ev.get("type")
        if kind == "step_start" or current is None:
            current = []
            steps.append(current)
        if kind == "text":
            current.append((ev.get("part") or {}).get("text", ""))
    for texts in reversed(steps):
        if any(t.strip() for t in texts):
            return "".join(texts)
    return None


def classify_opencode_failure(errors: List[dict], stderr: str) -> Exception:
    """Observed live: unknown model -> ``provider.no-route``; unknown agent
    -> ``Agent not found``. Assumed (never observed): auth and usage-limit
    failures arrive as ``error`` events whose message names them."""
    types_ = [str((e or {}).get("type", "")) for e in errors]
    message = " | ".join(
        [str((e or {}).get("message", e)) for e in errors] + [stderr.strip()[-1000:]]
    ).strip(" |")
    if matches(USAGE_LIMIT_PATTERN, message):
        return UsageLimitError(f"opencode usage limit: {message[:500]}")
    if any(t.startswith(_FATAL_ERROR_TYPES) for t in types_) or matches(
        r"model unavailable|agent not found|unknown model|model not found", message
    ):
        return AgentCLIFatalError(
            f"opencode rejected the request: {message[:500]}. Check the model name "
            "(provider/model, see `opencode models`) or use 'default'."
        )
    if matches(AUTH_PATTERN, message):
        return AgentCLIFatalError(
            f"opencode could not authenticate with its provider: {message[:500]}. "
            "Run `opencode auth login`."
        )
    return AgentCLIError(f"opencode call failed: {message[:1000] or 'no output'}")


class OpenCodeBackend(AgentCLIBackend):
    name = "opencode"
    # PDFs are rendered to page images + text, so "pdf" is supported.
    capabilities = {CAP_PDF, CAP_IMAGE_IN, CAP_WEB_SEARCH}
    binary_name = "opencode"
    binary_env_var = "PAPER_ORCHESTRA_OPENCODE_BIN"
    extra_binary_paths = ("~/.opencode/bin/opencode",)
    native_pdf = False

    def resolve_model(self, model: Optional[str]) -> Optional[str]:
        resolved = super().resolve_model(model)
        if resolved is not None and "/" not in resolved:
            raise AgentCLIFatalError(
                f"The 'opencode' backend was asked for model {model!r}, but opencode "
                "models are named provider/model (see `opencode models`). Set the "
                "models for the 'opencode' backend in your configuration (use "
                "'default' for opencode's configured default model)."
            )
        return resolved

    def clean_env(self, env: Dict[str, str]) -> Dict[str, str]:
        env = dict(env)
        env["OPENCODE_DISABLE_CLAUDE_CODE"] = "1"  # no ~/.claude skills/CLAUDE.md
        env["OPENCODE_DISABLE_AUTOUPDATE"] = "1"
        return env

    def prepare(self, ctx: CallContext) -> None:
        with open(os.path.join(ctx.workdir, CONFIG_FILENAME), "w") as fh:
            json.dump(opencode_config(ctx.system, ctx.web_search), fh, indent=1)

    def build_invocation(self, ctx: CallContext, binary: str) -> Invocation:
        argv = [
            binary,
            "run",
            "--standalone",
            "--format",
            "json",
            "--agent",
            AGENT_NAME,
        ]
        if ctx.model:
            argv += ["--model", ctx.model]
        return Invocation(argv=argv, env=self.build_env(ctx.workdir), stdin=ctx.prompt)

    def parse_output(self, result: ProcessResult, ctx: CallContext) -> CallOutcome:
        events = _events(result.stdout)
        errors = [e.get("error") or {} for e in events if e.get("type") == "error"]
        session_id = next((e["sessionID"] for e in events if e.get("sessionID")), None)
        ctx.session_id = session_id
        if errors or result.returncode not in (0, None):
            if not errors and not result.stderr.strip():
                raise AgentCLIError(
                    f"opencode exited with code {result.returncode} and no error message."
                )
            raise classify_opencode_failure(errors, result.stderr)
        denied = [
            str(part.get("tool"))
            for part in (
                e.get("part") or {} for e in events if e.get("type") == "tool_use"
            )
            if (part.get("state") or {}).get("status") == "error"
        ]
        if denied:
            print(
                f"Note: opencode tool calls failed or were denied: {', '.join(denied)}"
            )
        return CallOutcome(
            text=final_text(events), session_id=session_id, denied_tools=denied
        )

    def after_call(
        self, ctx: CallContext, outcome: Optional[CallOutcome], binary: str
    ) -> None:
        if os.environ.get(DELETE_SESSIONS_ENV_VAR, "1") == "0":
            return
        session_id = ctx.session_id
        if not session_id:
            return
        self.runner(
            [binary, "session", "delete", "--standalone", session_id],
            cwd=ctx.workdir,
            env=self.build_env(ctx.workdir),
            stdin="",
            timeout=SESSION_DELETE_TIMEOUT_SEC,
        )
