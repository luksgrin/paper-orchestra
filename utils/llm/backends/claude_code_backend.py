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

"""The ``claude-code`` backend: one ``claude -p`` session per call.

Command (prompt on stdin, cwd = a fresh temp dir, verified with Claude Code
2.1.337; see spikes/agent_cli/FINDINGS.md)::

    claude -p --output-format stream-json --verbose --no-session-persistence
      --setting-sources "" --strict-mcp-config --disable-slash-commands
      --tools Read[,WebSearch] --permission-mode dontAsk
      [--allowedTools WebSearch] --system-prompt <framing + system>
      [--model <model>]

Why each flag:
  * ``--setting-sources ""``: no user/project settings, hooks, CLAUDE.md or
    AGENTS.md. ``--strict-mcp-config`` and ``--disable-slash-commands``: no
    MCP servers, connectors or skills (with them, a trivial call cost ~175k
    cached input tokens on the spike machine; without, ~1.7k).
  * ``--tools Read``: the only tools that exist. ``Bash`` must never be
    listed: in ``dontAsk`` mode read-only shell commands are auto-approved.
    ``--permission-mode dontAsk`` denies anything not pre-approved instead of
    prompting; ``WebSearch`` needs ``--allowedTools`` to be usable.
  * ``--system-prompt`` replaces Claude Code's own system prompt.
  * stream-json (not json) because only the stream carries
    ``rate_limit_event`` records, used to recognise a usage limit.

Large text parts stay inline on stdin rather than being written to files for
the Read tool: the Read tool returns at most a bounded slice per call (long
files need several turns), while stdin has no size limit and costs one turn;
a 60 KB stdin prompt was verified in the spike.

Temperature is not supported by the CLI and is ignored.
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional

from utils.llm.backends.agent_cli import (
    _GEMINI,
    _OPENAI,
    AGENT_FRAMING,
    AUTH_PATTERN,
    USAGE_LIMIT_PATTERN,
    AgentCLIBackend,
    AgentCLIError,
    AgentCLIFatalError,
    AgentCLITruncatedError,
    CallContext,
    CallOutcome,
    Invocation,
    ProcessResult,
    matches,
)
from utils.llm.types import (
    CAP_IMAGE_IN,
    CAP_PDF,
    CAP_WEB_SEARCH,
    RequestRefusedError,
    UsageLimitError,
)

# Inherited from a parent Claude Code session (e.g. when the pipeline itself
# is started from Claude Code). Nested calls work with them, but the child
# attaches to the parent's messaging socket, so they are removed.
_STRIP_EXACT = {"CLAUDECODE", "CLAUDE_PID", "CLAUDE_EFFORT"}
_STRIP_PREFIX = "CLAUDE_CODE_"
# CLAUDE_CODE_* variables that configure auth or the provider: kept.
_KEEP_PREFIXES = (
    "CLAUDE_CODE_OAUTH_TOKEN",
    "CLAUDE_CODE_USE_",  # USE_BEDROCK / USE_VERTEX / USE_FOUNDRY
    "CLAUDE_CODE_SKIP_",  # SKIP_BEDROCK_AUTH / SKIP_VERTEX_AUTH ...
    "CLAUDE_CODE_MAX_OUTPUT_TOKENS",
    "CLAUDE_CODE_API_KEY_HELPER_TTL_MS",
    "CLAUDE_CODE_CLIENT_CERT",
    "CLAUDE_CODE_CLIENT_KEY",
)

# Linux limits one argv string to 128 KiB; larger system text goes on stdin.
MAX_SYSTEM_ARG_BYTES = 100_000

_AUTH_API_ERRORS = {
    "no_credential",
    "authentication_failed",
    "authentication_error",
    "invalid_api_key",
    "oauth_token_expired",
    "permission_error",
}
# A provider-side refusal of this particular request. Observed live:
# "API Error: Opus 5.5's safeguards flagged this message (...legal/aup).
# It looked like a request for Claude's internal reasoning. ... Details:
# `[reasoning_extraction]`".
REFUSAL_PATTERN = (
    r"safeguards flagged|safeguards-flagged|\[reasoning_extraction\]|"
    r"usage polic(y|ies)|acceptable use polic|anthropic\.com/legal/aup"
)

_MODEL_ERROR_PATTERN = (
    r"issue with the selected model|model[^.\n]{0,80}(not found|does not exist|"
    r"not available|not supported|invalid)|invalid model|unknown model|not_found_error"
)


def _strip_env(env: Dict[str, str]) -> Dict[str, str]:
    out = {}
    for key, value in env.items():
        if key in _STRIP_EXACT:
            continue
        if key.startswith(_STRIP_PREFIX) and not key.startswith(_KEEP_PREFIXES):
            continue
        out[key] = value
    return out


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


def classify_claude_failure(
    result_event: Optional[dict], rate_limit_events: List[dict], stderr: str
) -> Exception:
    """Maps a failed call to RequestRefusedError, UsageLimitError,
    AgentCLIFatalError or AgentCLIError.

    Observed live: a request flagged by the provider's safeguards gives a
    result text starting "API Error: <model>'s safeguards flagged this
    message"; it is a RequestRefusedError (not retried, does not stop the
    run: the prompt has to change).

    Observed live: not logged in gives ``is_error: true``,
    ``api_error: "no_credential"``, ``result: "Not logged in · Please run
    /login"``, exit code 1.

    Assumed (never observed): a usage-limit rejection has ``is_error: true``
    and at least one of: a ``rate_limit_event`` whose
    ``rate_limit_info.status`` is ``"rejected"``; ``api_error_status`` 429;
    an ``api_error`` naming a rate or usage limit; or a ``result`` text such
    as "usage limit reached" / "You've hit your limit · resets 3pm". An
    overload (529) is retryable, not a usage limit.
    """
    event = result_event or {}
    api_error = str(event.get("api_error") or "")
    status = event.get("api_error_status")
    message = " | ".join(
        str(x) for x in (event.get("result"), api_error, stderr.strip()[-1000:]) if x
    )
    if matches(REFUSAL_PATTERN, message):
        return RequestRefusedError(
            "claude-code: the model provider refused this request (its "
            "safeguards flagged the prompt). Retrying the same request cannot "
            "help; the prompt that produced it has to be reworded. Provider "
            f"message: {message[:1500]}"
        )
    rejected = any(
        str((ev.get("rate_limit_info") or {}).get("status", "")).lower() == "rejected"
        for ev in rate_limit_events
    )
    if (
        rejected
        or status == 429
        or matches(r"rate_limit|usage_limit|quota", api_error)
        or matches(USAGE_LIMIT_PATTERN, message)
    ):
        return UsageLimitError(f"claude-code usage limit: {message[:500]}")
    if (
        api_error in _AUTH_API_ERRORS
        or status in (401, 403)
        or matches(AUTH_PATTERN, message)
    ):
        return AgentCLIFatalError(
            f"claude-code is not logged in or its credentials were refused: "
            f"{message[:500]}. Run `claude` once interactively and log in."
        )
    if status == 404 or matches(_MODEL_ERROR_PATTERN, message):
        return AgentCLIFatalError(
            f"claude-code rejected the model: {message[:500]}. Set a model this "
            "account can use (e.g. 'sonnet', 'opus') or 'default'."
        )
    return AgentCLIError(f"claude-code call failed: {message[:1000] or 'no output'}")


class ClaudeCodeBackend(AgentCLIBackend):
    name = "claude-code"
    capabilities = {CAP_PDF, CAP_IMAGE_IN, CAP_WEB_SEARCH}
    binary_name = "claude"
    binary_env_var = "PAPER_ORCHESTRA_CLAUDE_BIN"
    native_pdf = True
    foreign_model_pattern = rf"^({_GEMINI}|{_OPENAI})"

    def clean_env(self, env: Dict[str, str]) -> Dict[str, str]:
        return _strip_env(env)

    def build_invocation(self, ctx: CallContext, binary: str) -> Invocation:
        system, stdin = ctx.system, ctx.prompt
        if len(system.encode("utf-8")) > MAX_SYSTEM_ARG_BYTES:
            stdin = (
                "<system_instructions>\n" + system + "\n</system_instructions>\n\n"
            ) + stdin
            system = AGENT_FRAMING
        tools = ["Read"] + (["WebSearch"] if ctx.web_search else [])
        argv = [
            binary,
            "-p",
            "--output-format",
            "stream-json",
            "--verbose",
            "--no-session-persistence",
            "--setting-sources",
            "",
            "--strict-mcp-config",
            "--disable-slash-commands",
            "--tools",
            ",".join(tools),
            "--permission-mode",
            "dontAsk",
        ]
        if ctx.web_search:
            argv += ["--allowedTools", "WebSearch"]
        argv += ["--system-prompt", system]
        if ctx.model:
            argv += ["--model", ctx.model]
        return Invocation(argv=argv, env=self.build_env(ctx.workdir), stdin=stdin)

    def parse_output(self, result: ProcessResult, ctx: CallContext) -> CallOutcome:
        events = _events(result.stdout)
        results = [e for e in events if e.get("type") == "result"]
        rate_limits = [e for e in events if e.get("type") == "rate_limit_event"]
        final = results[-1] if results else None
        if final is None:
            if result.returncode not in (0, None) or result.stderr.strip():
                raise classify_claude_failure(None, rate_limits, result.stderr)
            raise AgentCLIError(
                f"claude-code produced no result event (exit code {result.returncode})."
            )
        if final.get("is_error") or result.returncode not in (0, None):
            raise classify_claude_failure(final, rate_limits, result.stderr)
        if final.get("stop_reason") == "max_tokens":
            # Never observed in the cached runs (the longest answer, a full
            # 69 KB paper, ended normally), but a cut-off paper must not be
            # mistaken for a complete one.
            raise AgentCLITruncatedError(
                "claude-code stopped at the output-token limit; the answer is cut "
                "off. Raise CLAUDE_CODE_MAX_OUTPUT_TOKENS or shorten the request."
            )
        denied = [
            d.get("tool_name", "?") for d in (final.get("permission_denials") or [])
        ]
        if denied:
            print(f"Note: claude-code denied tool calls: {', '.join(denied)}")
        text = final.get("result")
        if final.get("structured_output") is not None and not text:
            text = json.dumps(final["structured_output"])
        return CallOutcome(
            text=text, session_id=final.get("session_id"), denied_tools=denied
        )
