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

"""The agent-CLI backends (claude-code, opencode, codex) with a fake process
runner: exact command lines, environment, working-directory contents,
output parsing and error classification. No CLI is started."""

import json
import os
import stat
import sys
import threading
import time
from unittest import mock

import pytest

from tests.agent_cli_helpers import (
    FakeRunner,
    claude_result,
    codex_text,
    fixture_text,
    opencode_text,
)
from tests.conftest import FIGURE_PNG
from utils import llm
from utils.llm import LLMRequest, Part
from utils.llm.backends import agent_cli
from utils.llm.backends.agent_cli import (
    AGENT_FRAMING,
    AgentCLIError,
    AgentCLIFatalError,
    AgentCLINotFoundError,
    ProcessResult,
    run_process,
)
from utils.llm.backends.claude_code_backend import ClaudeCodeBackend
from utils.llm.backends.codex_backend import CodexBackend
from utils.llm.backends.opencode_backend import OpenCodeBackend

PDF_PATH = os.path.join(
    os.path.dirname(__file__), "..", "spikes", "agent_cli", "fixtures", "tiny.pdf"
)
PNG_BYTES = open(FIGURE_PNG, "rb").read()


@pytest.fixture(autouse=True)
def _agent_env(monkeypatch):
    for var in (
        agent_cli.TIMEOUT_ENV_VAR,
        agent_cli.KEEP_WORKDIR_ENV_VAR,
        agent_cli.MAX_ATTEMPTS_ENV_VAR,
    ):
        monkeypatch.delenv(var, raising=False)
    llm.set_max_concurrency(None)
    yield
    llm.set_max_concurrency(None)


@pytest.fixture
def bindir(tmp_path):
    """Executables named like the CLIs (never run: the runner is fake)."""
    d = tmp_path / "bin"
    d.mkdir()
    for name in ("claude", "opencode", "codex"):
        p = d / name
        p.write_text("#!/bin/sh\nexit 99\n")
        p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return d


def make(cls, bindir, responses, **kwargs):
    runner = FakeRunner(responses)
    backend = cls(runner=runner, binary=str(bindir / cls.binary_name), **kwargs)
    return backend, runner


def text_request(text="Say hi.", **kwargs):
    return LLMRequest(parts=[Part.text_part(text)], **kwargs)


def ident(**kwargs):
    return text_request(parser=llm.identity_parse, **kwargs)


# --- claude-code: command line, env, prompt ----------------------------------------


CLAUDE_BASE_ARGV = [
    "-p",
    "--output-format",
    "stream-json",
    "--verbose",
    "--no-session-persistence",
    "--setting-sources",
    "",
    "--strict-mcp-config",
    "--disable-slash-commands",
]


def test_claude_exact_argv_default_model(bindir):
    backend, runner = make(ClaudeCodeBackend, bindir, [claude_result("hi")])
    out = backend.generate(ident(), "default")
    assert out == {"raw_response": "hi", "parsed_response": "hi"}
    (run,) = runner.runs
    assert run.argv == [str(bindir / "claude")] + CLAUDE_BASE_ARGV + [
        "--tools",
        "Read",
        "--permission-mode",
        "dontAsk",
        "--system-prompt",
        AGENT_FRAMING,
    ]
    assert run.stdin == "Say hi."
    assert run.timeout == agent_cli.DEFAULT_TIMEOUT_SEC


def test_claude_web_search_model_and_system(bindir):
    backend, runner = make(ClaudeCodeBackend, bindir, [claude_result("hi")])
    backend.generate(ident(system="Be a reviewer.", web_search=True), "opus")
    argv = runner.runs[0].argv
    assert argv[len(CLAUDE_BASE_ARGV) + 1 :] == [
        "--tools",
        "Read,WebSearch",
        "--permission-mode",
        "dontAsk",
        "--allowedTools",
        "WebSearch",
        "--system-prompt",
        AGENT_FRAMING + "\n\nBe a reviewer.",
        "--model",
        "opus",
    ]
    assert "Bash" not in " ".join(argv)


def test_claude_env_pwd_and_stripped_session_vars(bindir, monkeypatch):
    for var in (
        "CLAUDECODE",
        "CLAUDE_CODE_ENTRYPOINT",
        "CLAUDE_CODE_SESSION_ID",
        "CLAUDE_CODE_MESSAGING_SOCKET",
        "CLAUDE_PID",
        "CLAUDE_EFFORT",
    ):
        monkeypatch.setenv(var, "1")
    monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "1")  # provider config: kept
    monkeypatch.setenv("PWD", "/somewhere/else")
    backend, runner = make(ClaudeCodeBackend, bindir, [claude_result("hi")])
    backend.generate(ident(), "default")
    run = runner.runs[0]
    assert run.env["PWD"] == run.cwd
    assert not any(k == "CLAUDECODE" or k.startswith("CLAUDE_PID") for k in run.env)
    assert not [k for k in run.env if k.startswith("CLAUDE_CODE_") and "USE_" not in k]
    assert run.env["CLAUDE_CODE_USE_BEDROCK"] == "1"
    assert "CLAUDE_EFFORT" not in run.env


def test_claude_files_materialized_and_referenced_in_order(bindir, tmp_path):
    jpeg = b"\xff\xd8\xff\xe0" + b"0" * 20
    req = LLMRequest(
        parts=[
            Part.pdf(PDF_PATH),
            Part.text_part("Compare the paper with the figures."),
            Part.image(FIGURE_PNG),
            Part.image(data=jpeg, mime_type="image/jpeg"),
            Part.pdf(data=b"%PDF-1.4 inline"),
        ],
        parser=llm.identity_parse,
    )
    backend, runner = make(ClaudeCodeBackend, bindir, [claude_result("ok")])
    backend.generate(req, "default")
    run = runner.runs[0]
    assert sorted(run.files) == [
        "01_tiny.pdf",
        "02_accuracy_vs_epochs.png",
        "03_image.jpg",
        "04_pdf.pdf",
    ]
    assert run.files["01_tiny.pdf"] == open(PDF_PATH, "rb").read()
    assert run.files["02_accuracy_vs_epochs.png"] == PNG_BYTES
    assert run.files["03_image.jpg"] == jpeg
    pieces = run.stdin.split("\n\n")
    assert pieces[0].startswith("[Attached PDF: ./01_tiny.pdf")
    assert pieces[1] == "Compare the paper with the figures."
    assert pieces[2].startswith("[Attached image: ./02_accuracy_vs_epochs.png")
    assert pieces[3].startswith("[Attached image: ./03_image.jpg")
    assert pieces[4].startswith("[Attached PDF: ./04_pdf.pdf")
    # The working directory is a fresh temp dir and is removed afterwards.
    assert not os.path.exists(run.cwd)
    assert not os.path.realpath(run.cwd).startswith(
        os.path.realpath(os.path.join(os.path.dirname(__file__), ".."))
    )


def test_image_without_known_extension_gets_one(bindir, tmp_path):
    odd = tmp_path / "figure.bmpx"
    odd.write_bytes(PNG_BYTES)
    backend, runner = make(ClaudeCodeBackend, bindir, [claude_result("ok")])
    backend.generate(
        LLMRequest(parts=[Part.image(str(odd))], parser=llm.identity_parse), "default"
    )
    assert list(runner.runs[0].files) == ["01_figure.png"]


def test_keep_workdir_env(bindir, monkeypatch):
    monkeypatch.setenv(agent_cli.KEEP_WORKDIR_ENV_VAR, "1")
    backend, runner = make(ClaudeCodeBackend, bindir, [claude_result("ok")])
    backend.generate(ident(), "default")
    assert os.path.isdir(runner.runs[0].cwd)


def test_very_large_system_text_moves_to_stdin(bindir):
    big = "x" * 200_000
    backend, runner = make(ClaudeCodeBackend, bindir, [claude_result("ok")])
    backend.generate(ident(system=big), "default")
    run = runner.runs[0]
    assert run.argv[run.argv.index("--system-prompt") + 1] == AGENT_FRAMING
    assert run.stdin.startswith("<system_instructions>\n" + AGENT_FRAMING)
    assert big in run.stdin and run.stdin.endswith("Say hi.")


# --- claude-code: parsing real outputs ---------------------------------------------------


def test_claude_real_outputs_success(bindir):
    backend, _ = make(
        ClaudeCodeBackend,
        bindir,
        [
            fixture_text("claude_text_ok.jsonl"),
            fixture_text("claude_web_search.jsonl"),
            fixture_text("claude_denied_tools.jsonl"),
        ],
    )
    assert backend.generate(ident(), "default")["raw_response"] == "ok"
    web = backend.generate(ident(web_search=True), "default")["raw_response"]
    assert "https://arxiv.org/abs/2601.15657" in web
    denied = backend.generate(ident(), "default")["raw_response"]
    assert "permission to write files was denied" in denied


def test_claude_json_parsing_uses_default_parser(bindir):
    backend, _ = make(
        ClaudeCodeBackend, bindir, [claude_result('Here:\n```json\n{"a": 1}\n```')]
    )
    out = backend.generate(text_request(), "default")
    assert out["parsed_response"] == {"a": 1}


def test_claude_not_logged_in_is_fatal_and_not_retried(bindir):
    result = ProcessResult(1, fixture_text("claude_not_logged_in.jsonl"), "")
    backend, runner = make(ClaudeCodeBackend, bindir, [result, result, result])
    with pytest.raises(AgentCLIFatalError, match="not logged in"):
        backend.generate(ident(), "default")
    assert len(runner.runs) == 1


def test_claude_unknown_model_is_fatal(bindir):
    result = ProcessResult(
        1,
        fixture_text("claude_unknown_model.jsonl"),
        '[claude-code:unrecognized_model] {"model":"nosuch-model-xyz"}',
    )
    backend, runner = make(ClaudeCodeBackend, bindir, [result])
    with pytest.raises(AgentCLIFatalError, match="rejected the model"):
        backend.generate(ident(), "nosuch-model-xyz")
    assert len(runner.runs) == 1


def test_claude_safeguards_refusal_is_not_retried_and_does_not_stop_the_run(
    bindir, sleeps
):
    # The result text is the exact message seen live from claude-code (the
    # surrounding event shape is assumed, as for the other fixtures).
    refused = ProcessResult(1, fixture_text("claude_safeguards_refusal.jsonl"), "")
    backend, runner = make(ClaudeCodeBackend, bindir, [refused, claude_result("fine")])
    llm.register_backend("claude-test", backend)
    try:
        with pytest.raises(llm.RequestRefusedError) as info:
            llm.generate(ident(), "opus", backend="claude-test")
        assert len(runner.runs) == 1  # not retried
        assert sleeps == []
        message = str(info.value)
        assert "prompt that produced it has to be reworded" in message
        assert "[reasoning_extraction]" in message
        # Not a run stop: the next (different) call goes through.
        assert llm.stop_error() is None
        out = llm.generate(
            LLMRequest(parts=[Part.text_part("other")], parser=llm.identity_parse),
            "opus",
            backend="claude-test",
        )
        assert out["raw_response"] == "fine"
    finally:
        llm.unregister_backend("claude-test")


# The usage-limit shapes below are ASSUMED (never observed live); each is one
# of the signals the classifier accepts.
USAGE_LIMIT_OUTPUTS = [
    json.dumps(
        {
            "type": "rate_limit_event",
            "rate_limit_info": {"status": "rejected", "rateLimitType": "five_hour"},
        }
    )
    + "\n"
    + claude_result("Claude AI usage limit reached|1796670000", is_error=True),
    claude_result("API Error: 429 rate limited", is_error=True, api_error_status=429),
    claude_result("You've hit your limit · resets 3pm (Europe/Madrid)", is_error=True),
]


@pytest.mark.parametrize("stdout", USAGE_LIMIT_OUTPUTS)
def test_claude_usage_limit_not_retried_and_stops_later_calls(bindir, stdout):
    backend, runner = make(
        ClaudeCodeBackend, bindir, [ProcessResult(1, stdout, "")] * 3
    )
    llm.register_backend("claude-test", backend)
    try:
        with pytest.raises(llm.UsageLimitError):
            llm.generate(ident(), "default", backend="claude-test")
        assert len(runner.runs) == 1
        assert llm.usage_limit_error() is not None
        with pytest.raises(llm.UsageLimitError):  # fails fast, no new run
            llm.generate(ident(), "default", backend="claude-test")
        assert len(runner.runs) == 1
    finally:
        llm.unregister_backend("claude-test")


def test_claude_allowed_rate_limit_event_is_not_an_error(bindir):
    stdout = (
        json.dumps(
            {"type": "rate_limit_event", "rate_limit_info": {"status": "allowed"}}
        )
        + "\n"
        + claude_result("fine")
    )
    backend, _ = make(ClaudeCodeBackend, bindir, [stdout])
    assert backend.generate(ident(), "default")["raw_response"] == "fine"


def test_claude_garbage_and_transient_errors_are_retried(bindir, sleeps):
    backend, runner = make(
        ClaudeCodeBackend,
        bindir,
        [
            "this is not json at all",
            ProcessResult(
                1, claude_result("API Error: 529 Overloaded", is_error=True), ""
            ),
            claude_result("finally"),
        ],
    )
    assert backend.generate(ident(), "default")["raw_response"] == "finally"
    assert len(runner.runs) == 3
    assert sleeps == [5]  # shared backoff: none after the first failure


def test_claude_retries_are_capped(bindir, sleeps):
    backend, runner = make(ClaudeCodeBackend, bindir, ["garbage"] * 10)
    with pytest.raises(AgentCLIError, match="no result event"):
        backend.generate(ident(), "default")
    assert len(runner.runs) == agent_cli.DEFAULT_MAX_ATTEMPTS


def test_timeout_is_retried_then_raised(bindir, monkeypatch):
    monkeypatch.setenv(agent_cli.TIMEOUT_ENV_VAR, "7")
    timed_out = ProcessResult(-9, "", "", timed_out=True)
    backend, runner = make(
        ClaudeCodeBackend, bindir, [timed_out, timed_out], max_attempts=2
    )
    with pytest.raises(AgentCLIError, match="timed out after 7s"):
        backend.generate(ident(), "default")
    assert [r.timeout for r in runner.runs] == [7.0, 7.0]


def test_timeout_is_retried_only_once(bindir, sleeps):
    timed_out = ProcessResult(-9, "", "", timed_out=True)
    backend, runner = make(
        ClaudeCodeBackend, bindir, [timed_out] * 5 + [claude_result("late")]
    )
    with pytest.raises(AgentCLIError, match="timed out"):
        backend.generate(ident(max_retries=5), "default")
    assert len(runner.runs) == 2


def test_timeout_then_success(bindir, sleeps):
    timed_out = ProcessResult(-9, "", "", timed_out=True)
    backend, runner = make(
        ClaudeCodeBackend, bindir, [timed_out, claude_result("done")]
    )
    assert backend.generate(ident(), "default")["raw_response"] == "done"


def test_run_process_kills_process_group_on_timeout(tmp_path):
    marker = tmp_path / "child_survived"
    grandchild = tmp_path / "grandchild.py"
    grandchild.write_text(f"import time\ntime.sleep(2)\nopen({str(marker)!r}, 'w')\n")
    parent = tmp_path / "parent.py"
    parent.write_text(
        "import subprocess, sys, time\n"
        f"subprocess.Popen([sys.executable, {str(grandchild)!r}])\n"
        "time.sleep(30)\n"
    )
    started = time.monotonic()
    result = run_process(
        [sys.executable, str(parent)],
        cwd=str(tmp_path),
        env=dict(os.environ),
        stdin="",
        timeout=0.5,
    )
    assert result.timed_out and time.monotonic() - started < 10
    time.sleep(2.5)
    assert not marker.exists()  # the grandchild was killed with the group


def test_run_process_passes_stdin_and_cwd(tmp_path):
    result = run_process(
        [
            sys.executable,
            "-c",
            "import os,sys; print(os.getcwd()); print(sys.stdin.read())",
        ],
        cwd=str(tmp_path),
        env=dict(os.environ),
        stdin="x" * 200_000,
        timeout=30,
    )
    lines = result.stdout.splitlines()
    assert os.path.realpath(lines[0]) == os.path.realpath(str(tmp_path))
    assert len(lines[1]) == 200_000


# --- parse repair ---------------------------------------------------------------------------


def test_parse_failure_gets_one_repair_call(bindir):
    backend, runner = make(
        ClaudeCodeBackend,
        bindir,
        [claude_result("Sure! The answer is a=1."), claude_result('{"a": 1}')],
    )
    out = backend.generate(text_request(), "default")
    assert out == {"raw_response": '{"a": 1}', "parsed_response": {"a": 1}}
    first, second = runner.runs
    assert second.stdin.startswith(first.stdin)
    assert "--- FORMAT CORRECTION ---" in second.stdin
    assert "the parser returned None" in second.stdin
    assert "Sure! The answer is a=1." in second.stdin


def test_parser_exception_text_is_sent_back(bindir):
    def strict(text):
        return json.loads(text)

    backend, runner = make(
        ClaudeCodeBackend, bindir, [claude_result("{bad"), claude_result("[1]")]
    )
    out = backend.generate(text_request(parser=strict), "default")
    assert out["parsed_response"] == [1]
    assert "JSONDecodeError" in runner.runs[1].stdin


def test_failed_repair_counts_as_a_failed_attempt(bindir, sleeps):
    backend, runner = make(
        ClaudeCodeBackend,
        bindir,
        [claude_result("no"), claude_result("still no"), claude_result('{"ok": 1}')],
    )
    out = backend.generate(text_request(), "default")
    assert out["parsed_response"] == {"ok": 1}
    assert len(runner.runs) == 3
    assert "FORMAT CORRECTION" not in runner.runs[2].stdin  # a fresh attempt


def test_none_parse_allowed_when_check_disabled(bindir):
    backend, runner = make(ClaudeCodeBackend, bindir, [claude_result("plain")])
    out = backend.generate(
        text_request(check_parsed_response_not_none=False), "default"
    )
    assert out == {"raw_response": "plain", "parsed_response": None}
    assert len(runner.runs) == 1


def test_parser_and_return_shape_match_fake_api_backend(bindir, fake):
    """The same raw text gives the same result through both backends."""
    raw = 'x ```json\n{"k": [1, 2]}\n``` y'
    fake([raw])
    api_out = llm.generate(text_request(), "m")
    backend, _ = make(ClaudeCodeBackend, bindir, [claude_result(raw)])
    assert backend.generate(text_request(), "default") == api_out


# --- binary, models, capabilities ----------------------------------------------------------


def test_missing_binary_names_the_cli(monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.delenv("PAPER_ORCHESTRA_CLAUDE_BIN", raising=False)
    runner = FakeRunner([])
    backend = ClaudeCodeBackend(runner=runner)
    with pytest.raises(AgentCLINotFoundError, match="`claude` CLI"):
        backend.generate(ident(), "default")
    assert runner.runs == []
    monkeypatch.setattr(OpenCodeBackend, "extra_binary_paths", ())
    with pytest.raises(AgentCLINotFoundError, match="`opencode` CLI"):
        OpenCodeBackend(runner=runner).generate(ident(), "default")


def test_binary_env_override(bindir, monkeypatch):
    monkeypatch.setenv("PAPER_ORCHESTRA_CODEX_BIN", str(bindir / "codex"))
    monkeypatch.setenv("PATH", "/nonexistent")
    assert CodexBackend().find_binary() == str(bindir / "codex")


def test_exit_127_means_cli_missing(bindir):
    backend, runner = make(
        CodexBackend,
        bindir,
        [ProcessResult(127, "", "Error: codex not found in PATH")] * 3,
    )
    with pytest.raises(AgentCLINotFoundError, match="codex not found"):
        backend.generate(ident(), "default")
    assert len(runner.runs) == 1


def test_importing_backends_needs_no_cli(monkeypatch):
    monkeypatch.setenv("PATH", "/nonexistent")
    for name in ("claude-code", "opencode", "codex"):
        llm.registry._instances.pop(name, None)
        backend = llm.get_backend(name)
        assert backend.name == name


@pytest.mark.parametrize(
    "cls, model",
    [
        (ClaudeCodeBackend, "gemini-3.1-pro-preview"),
        (ClaudeCodeBackend, "gpt-5"),
        (ClaudeCodeBackend, "o3-mini"),
        (CodexBackend, "claude-sonnet-5-5"),
        (CodexBackend, "gemini-3-flash-preview"),
        (CodexBackend, "sonnet"),
        (OpenCodeBackend, "gemini-3.1-pro-preview"),
        (OpenCodeBackend, "sonnet"),
    ],
)
def test_foreign_model_names_fail_fast(bindir, cls, model):
    backend, runner = make(cls, bindir, [])
    with pytest.raises(AgentCLIFatalError, match="configuration"):
        backend.generate(ident(), model)
    assert runner.runs == []


@pytest.mark.parametrize(
    "cls, model, flag",
    [
        (ClaudeCodeBackend, "sonnet", "sonnet"),
        (ClaudeCodeBackend, "opus", "opus"),
        (ClaudeCodeBackend, "haiku", "haiku"),
        (ClaudeCodeBackend, "fable", "fable"),
        (ClaudeCodeBackend, "claude-sonnet-5-5", "claude-sonnet-5-5"),
        (ClaudeCodeBackend, "claude-opus-5-5", "claude-opus-5-5"),
        (ClaudeCodeBackend, "", None),
        (ClaudeCodeBackend, "default", None),
        (OpenCodeBackend, "anthropic/claude-sonnet-5-5", "anthropic/claude-sonnet-5-5"),
        (OpenCodeBackend, "default", None),
        (CodexBackend, "gpt-5.5-codex", "gpt-5.5-codex"),
        (CodexBackend, "", None),
    ],
)
def test_model_passthrough_and_default(bindir, cls, model, flag):
    answer = {
        ClaudeCodeBackend: claude_result("ok"),
        OpenCodeBackend: opencode_text("ok"),
        CodexBackend: codex_text("ok"),
    }[cls]
    backend, runner = make(cls, bindir, lambda run: answer)
    backend.generate(ident(), model)
    argv = runner.main_runs[0].argv
    if flag is None:
        assert "--model" not in argv
    else:
        assert argv[argv.index("--model") + 1] == flag


def test_capabilities():
    assert ClaudeCodeBackend.capabilities == {"pdf", "image_in", "web_search"}
    assert OpenCodeBackend.capabilities == {"pdf", "image_in", "web_search"}
    assert CodexBackend.capabilities == {"pdf", "image_in", "web_search"}
    with pytest.raises(llm.CapabilityError):
        ClaudeCodeBackend().generate_image(llm.ImageRequest(prompt="x"), "default")


def test_generate_through_registry_and_cache(bindir, monkeypatch, tmp_path):
    monkeypatch.setenv(llm.CACHE_DIR_ENV_VAR, str(tmp_path / "cache"))
    backend, runner = make(ClaudeCodeBackend, bindir, [claude_result('{"a": 2}')])
    llm.register_backend("claude-code", backend)
    try:
        req = text_request()
        assert llm.generate(req, "default", backend="claude-code")[
            "parsed_response"
        ] == {"a": 2}
        llm.cache.start_session()
        assert llm.generate(req, "default", backend="claude-code")[
            "parsed_response"
        ] == {"a": 2}
        assert len(runner.runs) == 1  # replayed from the call cache
    finally:
        from utils.llm import registry

        registry.register_backend("claude-code", registry._claude_code_factory)


# --- concurrency ------------------------------------------------------------------------------


def _parallel_generate(calls):
    """Runs (backend name, model) calls through llm.generate in threads."""
    errors = []

    def call(name):
        try:
            llm.generate(ident(), "default", backend=name)
        except Exception as e:  # pragma: no cover - surfaced below
            errors.append(e)

    threads = [threading.Thread(target=call, args=(name,)) for name in calls]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors


@pytest.fixture
def registered(bindir):
    """Registers fake-runner backends under their real names; restores after."""
    from utils.llm import registry

    def install(runner):
        for cls in (ClaudeCodeBackend, OpenCodeBackend):
            backend = cls(runner=runner, binary=str(bindir / cls.binary_name))
            llm.register_backend(cls.name, backend)

    yield install
    registry.register_backend("claude-code", registry._claude_code_factory)
    registry.register_backend("opencode", registry._opencode_factory)


def test_agent_backends_declare_their_concurrency_cap():
    for cls in (ClaudeCodeBackend, OpenCodeBackend, CodexBackend):
        assert cls.default_max_concurrency == 2
        assert cls.requires_model is False


def test_default_cap_is_two_per_agent_backend(registered):
    runner = FakeRunner(lambda run: claude_result("ok"), delay=0.2)
    registered(runner)
    _parallel_generate(["claude-code"] * 6)
    assert runner.max_active == 2


def test_each_agent_backend_has_its_own_cap(registered):
    def answer(run):
        if run.argv[1:3] == ["session", "delete"]:
            return ""
        return claude_result("ok") if "claude" in run.argv[0] else opencode_text("ok")

    runner = FakeRunner(answer, delay=0.3)
    registered(runner)
    with mock.patch.dict(os.environ, {"PAPER_ORCHESTRA_OPENCODE_DELETE_SESSIONS": "0"}):
        _parallel_generate(["claude-code", "opencode"] * 3)
    assert runner.max_active == 4


@pytest.mark.parametrize("limit", [1, 3])
def test_config_max_concurrency_replaces_the_backend_cap(registered, limit):
    runner = FakeRunner(lambda run: claude_result("ok"), delay=0.2)
    registered(runner)
    llm.set_max_concurrency(limit)
    _parallel_generate(["claude-code"] * 6)
    assert runner.max_active == limit


# --- fatal errors stop the run ----------------------------------------------------------------


@pytest.mark.parametrize(
    "case",
    ["not_logged_in", "unknown_model", "foreign_model", "missing_binary"],
)
def test_fatal_errors_stop_later_calls(registered, bindir, monkeypatch, case):
    runs = {
        "not_logged_in": ProcessResult(
            1, fixture_text("claude_not_logged_in.jsonl"), ""
        ),
        "unknown_model": ProcessResult(
            1, fixture_text("claude_unknown_model.jsonl"), ""
        ),
    }
    runner = FakeRunner(lambda run: runs.get(case, claude_result("ok")))
    registered(runner)
    model = {"foreign_model": "gemini-3.1-pro-preview", "unknown_model": "nosuch"}.get(
        case, "default"
    )
    if case == "missing_binary":
        backend = ClaudeCodeBackend(runner=runner, binary=str(bindir / "nothing"))
        llm.register_backend("claude-code", backend)
        monkeypatch.setenv("PATH", str(bindir / "empty"))
    with pytest.raises(llm.FatalBackendError):
        llm.generate(ident(), model, backend="claude-code")
    assert isinstance(llm.stop_error(), llm.FatalBackendError)
    assert llm.usage_limit_error() is None
    calls = len(runner.runs)
    with pytest.raises(llm.FatalBackendError, match="stopped earlier"):
        llm.generate(ident(), "default", backend="claude-code")
    assert len(runner.runs) == calls  # no new CLI run


# --- opencode ------------------------------------------------------------------------------------


def test_opencode_argv_env_and_config(bindir, monkeypatch):
    monkeypatch.setenv("PWD", "/the/repo")
    backend, runner = make(OpenCodeBackend, bindir, lambda run: opencode_text("hi"))
    out = backend.generate(ident(system="Sys text."), "default")
    assert out["raw_response"] == "hi"
    run = runner.main_runs[0]
    assert run.argv == [
        str(bindir / "opencode"),
        "run",
        "--standalone",
        "--format",
        "json",
        "--agent",
        "paper-orchestra",
    ]
    assert run.stdin == "Say hi."
    assert run.env["PWD"] == run.cwd
    assert run.env["OPENCODE_DISABLE_CLAUDE_CODE"] == "1"
    config = json.loads(run.files["opencode.json"])
    assert config["permissions"] == [
        {"action": "*", "resource": "*", "effect": "deny"},
        {"action": "read", "resource": "*", "effect": "allow"},
        {"action": "glob", "resource": "*", "effect": "allow"},
        {"action": "grep", "resource": "*", "effect": "allow"},
    ]
    agent = config["agents"]["paper-orchestra"]
    assert agent["system"] == AGENT_FRAMING + "\n\nSys text."
    assert agent["mode"] == "primary"


def test_opencode_web_search_config(bindir):
    backend, runner = make(OpenCodeBackend, bindir, lambda run: opencode_text("hi"))
    backend.generate(ident(web_search=True), "default")
    rules = json.loads(runner.main_runs[0].files["opencode.json"])["permissions"]
    assert {"action": "websearch", "resource": "*", "effect": "allow"} in rules
    assert {"action": "webfetch", "resource": "*", "effect": "allow"} in rules
    assert rules[0] == {"action": "*", "resource": "*", "effect": "deny"}


def test_opencode_pdf_rendered_to_pages_and_text(bindir):
    backend, runner = make(OpenCodeBackend, bindir, lambda run: opencode_text("ok"))
    req = LLMRequest(
        parts=[Part.pdf(PDF_PATH), Part.text_part("What is the codeword?")],
        parser=llm.identity_parse,
    )
    backend.generate(req, "default")
    run = runner.main_runs[0]
    assert set(run.files) == {
        "01_tiny.pdf",
        "01_tiny_page01.png",
        "01_tiny.txt",
        "opencode.json",
    }
    assert run.files["01_tiny_page01.png"].startswith(b"\x89PNG")
    assert b"PERIWINKLE-42" in run.files["01_tiny.txt"]
    assert "./01_tiny_page01.png" in run.stdin and "./01_tiny.txt" in run.stdin
    assert run.stdin.endswith("What is the codeword?")


def test_opencode_deletes_its_session(bindir):
    backend, runner = make(
        OpenCodeBackend, bindir, lambda run: opencode_text("hi", session="ses_abc")
    )
    backend.generate(ident(), "default")
    main, cleanup = runner.runs
    assert cleanup.argv == [
        str(bindir / "opencode"),
        "session",
        "delete",
        "--standalone",
        "ses_abc",
    ]
    assert cleanup.cwd == main.cwd and cleanup.env["PWD"] == main.cwd


def test_opencode_session_cleanup_can_be_disabled(bindir, monkeypatch):
    monkeypatch.setenv("PAPER_ORCHESTRA_OPENCODE_DELETE_SESSIONS", "0")
    backend, runner = make(OpenCodeBackend, bindir, lambda run: opencode_text("hi"))
    backend.generate(ident(), "default")
    assert len(runner.runs) == 1


def test_opencode_real_outputs(bindir):
    outputs = iter(
        [
            fixture_text("opencode_pdf_png.jsonl"),
            fixture_text("opencode_web_search.jsonl"),
            fixture_text("opencode_denied_tools.jsonl"),
        ]
    )
    backend, _ = make(
        OpenCodeBackend,
        bindir,
        lambda run: "" if run.argv[1:3] == ["session", "delete"] else next(outputs),
    )
    pdf_png = backend.generate(ident(), "default")["raw_response"]
    assert pdf_png.startswith("**PDF (./tiny.pdf):**")
    assert "WarmStart-KD (ours)" in pdf_png
    web = backend.generate(ident(web_search=True), "default")["raw_response"]
    assert web.endswith("https://arxiv.org/abs/2605.13143")
    denied = backend.generate(ident(), "default")["raw_response"]
    assert denied.startswith("I don't have write or shell-execution tools")


@pytest.mark.parametrize(
    "fixture, match",
    [
        ("opencode_unknown_model.jsonl", "Model unavailable"),
        ("opencode_agent_not_found.jsonl", "Agent not found"),
    ],
)
def test_opencode_fatal_errors(bindir, fixture, match):
    result = ProcessResult(1, fixture_text(fixture), "")
    backend, runner = make(OpenCodeBackend, bindir, lambda run: result)
    with pytest.raises(AgentCLIFatalError, match=match):
        backend.generate(ident(), "nvidia/nosuch")
    assert len(runner.main_runs) == 1


def test_opencode_usage_limit_assumed_shape(bindir):
    stdout = json.dumps(
        {
            "type": "error",
            "sessionID": "ses_x",
            "error": {"type": "provider.api", "message": "429 Too Many Requests"},
        }
    )
    backend, runner = make(
        OpenCodeBackend, bindir, lambda run: ProcessResult(1, stdout, "")
    )
    with pytest.raises(llm.UsageLimitError):
        backend.generate(ident(), "default")
    assert len(runner.main_runs) == 1


def test_opencode_unclassified_error_is_retried(bindir, sleeps):
    stdout = json.dumps(
        {"type": "error", "error": {"type": "unknown", "message": "boom"}}
    )
    answers = iter([ProcessResult(1, stdout, ""), opencode_text("ok")])
    backend, runner = make(
        OpenCodeBackend,
        bindir,
        lambda run: "" if run.argv[1:3] == ["session", "delete"] else next(answers),
    )
    assert backend.generate(ident(), "default")["raw_response"] == "ok"
    assert len(runner.main_runs) == 2


# --- codex (unverified CLI; the command line follows the docs) -----------------------------------


def _codex_answer(text):
    def respond(run):
        path = run.argv[run.argv.index("--output-last-message") + 1]
        with open(path, "w") as fh:
            fh.write(text)
        return codex_text("event text (ignored when the file exists)")

    return respond


def test_codex_argv_and_files(bindir):
    backend, runner = make(CodexBackend, bindir, _codex_answer("hi"))
    req = LLMRequest(
        parts=[Part.text_part("Look."), Part.image(FIGURE_PNG), Part.pdf(PDF_PATH)],
        system="Sys.",
        web_search=True,
        parser=llm.identity_parse,
    )
    out = backend.generate(req, "gpt-5.5")
    assert out["raw_response"] == "hi"
    run = runner.runs[0]
    last = run.argv[run.argv.index("--output-last-message") + 1]
    assert not last.startswith(run.cwd)  # control files stay outside the workdir
    assert run.argv == [
        str(bindir / "codex"),
        "exec",
        "--json",
        "--ephemeral",
        "--skip-git-repo-check",
        "--sandbox",
        "read-only",
        "--cd",
        run.cwd,
        "--output-last-message",
        last,
        "-c",
        'approval_policy="never"',
        "-c",
        'web_search="live"',
        "-c",
        "project_doc_max_bytes=0",
        "-c",
        "developer_instructions=" + json.dumps(AGENT_FRAMING + "\n\nSys."),
        "--model",
        "gpt-5.5",
        f"--image={run.cwd}/01_accuracy_vs_epochs.png",
        f"--image={run.cwd}/02_tiny_page01.png",
        "-",
    ]
    assert set(run.files) == {
        "01_accuracy_vs_epochs.png",
        "02_tiny.pdf",
        "02_tiny_page01.png",
        "02_tiny.txt",
    }
    assert run.env["PWD"] == run.cwd


def test_codex_web_search_disabled_by_default(bindir):
    backend, runner = make(CodexBackend, bindir, _codex_answer("hi"))
    backend.generate(ident(), "default")
    assert 'web_search="disabled"' in runner.runs[0].argv


def test_codex_falls_back_to_agent_message_event(bindir):
    backend, _ = make(CodexBackend, bindir, lambda run: codex_text("from events"))
    assert backend.generate(ident(), "default")["raw_response"] == "from events"


@pytest.mark.parametrize(
    "event, error",
    [
        (
            {
                "type": "turn.failed",
                "error": {"message": "You've hit your usage limit."},
            },
            llm.UsageLimitError,
        ),
        (
            {"type": "error", "message": "401 Unauthorized: please login"},
            AgentCLIFatalError,
        ),
        ({"type": "error", "message": "stream disconnected"}, AgentCLIError),
    ],
)
def test_codex_error_classification(bindir, event, error, sleeps):
    stdout = json.dumps({"type": "thread.started", "thread_id": "t"}) + "\n"
    stdout += json.dumps(event) + "\n"
    backend, _ = make(CodexBackend, bindir, lambda run: ProcessResult(1, stdout, ""))
    with pytest.raises(error):
        backend.generate(ident(), "default")
