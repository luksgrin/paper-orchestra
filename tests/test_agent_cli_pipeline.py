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

"""The whole pipeline (no plotting) through the real agent-CLI backend
classes, with a fake process runner standing in for the CLIs.

The models come from a paper-orchestra.toml, so the real role resolution
runs. The checks prove the wiring of every stage: file parts are written
into the CLI's working directory and named in the prompt, literature
discovery (the "fast" role) turns on web search and nothing else does,
system prompts reach the CLI, each role's model reaches the command line,
and the answers go through each call site's parser. The canned answers are
the ones tests/test_pipeline.py uses with the FakeBackend.

Also covered: ``paper-orchestra init --backend <agent CLI>`` -> the written
file -> the CLI's pre-run checks -> the backend, and a fatal backend error
stopping the run with a resume command.
"""

import json
import os
import sys
import threading
from collections import Counter

import pytest

from tests.agent_cli_helpers import (
    FakeRunner,
    claude_result,
    codex_text,
    fixture_text,
    opencode_text,
)
from tests.conftest import RAW_MATERIALS, TEMPLATE_DIR
from tests.test_pipeline import (  # noqa: F401  (env and fake_latex are fixtures)
    ANSWERS,
    _base_dir,
    _state,
    _write,
    classify,
    env,
    fake_latex,
)
from utils import llm
from utils.config import activate, load_config
from utils.llm import registry
from utils.llm.backends.agent_cli import AGENT_FRAMING, ProcessResult
from utils.llm.backends.claude_code_backend import ClaudeCodeBackend
from utils.llm.backends.codex_backend import CodexBackend
from utils.llm.backends.opencode_backend import OpenCodeBackend

BACKEND_CLASSES = {
    "claude-code": ClaudeCodeBackend,
    "opencode": OpenCodeBackend,
    "codex": CodexBackend,
}
FACTORIES = {
    "claude-code": registry._claude_code_factory,
    "opencode": registry._opencode_factory,
    "codex": registry._codex_factory,
}
REFLECTION_LABELS = ("review", "meta_review", "refine", "format_review")

_current = threading.local()


class _Recording:
    """Mixin: remembers which request each CLI run serves."""

    def run_once(self, request, model, binary, repair=None):
        _current.request = request
        return super().run_once(request, model, binary, repair=repair)


def _answer(backend_name, text, run):
    """The CLI's stdout for answer ``text`` (codex also writes its file)."""
    if backend_name == "claude-code":
        return claude_result(text)
    if backend_name == "opencode":
        return opencode_text(text)
    path = run.argv[run.argv.index("--output-last-message") + 1]
    with open(path, "w") as fh:
        fh.write(text)
    return codex_text("(see the last-message file)")


def _is_cleanup(run):
    return run.argv[1:3] == ["session", "delete"]


@pytest.fixture
def agent_cli(monkeypatch, tmp_path, env):
    """install(backend_name, responder=None) -> list of (label, request, run)."""
    installed = []

    def install(name, responder=None):
        fake_bin = tmp_path / "bin" / BACKEND_CLASSES[name].binary_name
        fake_bin.parent.mkdir(exist_ok=True)
        fake_bin.write_text("#!/bin/sh\nexit 99\n")
        fake_bin.chmod(0o755)
        seen = []

        def respond(run):
            if _is_cleanup(run):
                return ""
            request = _current.request
            label = classify(request)
            seen.append((label, request, run))
            if responder is not None:
                return responder(label, run)
            return _answer(name, ANSWERS[label], run)

        cls = type(
            f"Recording{BACKEND_CLASSES[name].__name__}",
            (_Recording, BACKEND_CLASSES[name]),
            {},
        )
        llm.register_backend(
            name, cls(runner=FakeRunner(respond), binary=str(fake_bin))
        )
        installed.append(name)
        return seen

    yield install
    for name in installed:
        registry.register_backend(name, FACTORIES[name])


def _activate_toml(tmp_path, text):
    path = tmp_path / "paper-orchestra.toml"
    path.write_text(text)
    activate(load_config(str(path)))
    return str(path)


CONFIG = """
backend = "claude-code"

[models]
writer = "default"
reflection = "sonnet"
plotting = "default"
fast = "default"
judge = "default"
"""


def test_pipeline_runs_every_stage_through_claude_code(tmp_path, agent_cli, fake_latex):
    seen = agent_cli("claude-code")
    _activate_toml(tmp_path, CONFIG)
    base = _base_dir(tmp_path)
    assert _write(base, use_plotting=False)

    state = _state(base)
    assert state["status"] == "done"
    assert all(s["status"] == "done" for s in state["stages"].values())
    assert state["stages"]["outline"]["inputs"]["backend"] == "claude-code"
    assert state["models"]["fast"] == {"model": "", "backend": "claude-code"}
    assert os.path.exists(os.path.join(base, "final_paper.pdf"))

    labels = Counter(label for label, _, _ in seen)
    assert set(labels) == {
        "outline",
        "discovery",
        "lit_writer",
        "section",
        "review",
        "meta_review",
        "refine",
        "format_review",
    }

    for label, request, run in seen:
        argv = run.argv
        tools = argv[argv.index("--tools") + 1]
        # Web search exactly for the discovery calls.
        if label == "discovery":
            assert tools == "Read,WebSearch" and "--allowedTools" in argv
        else:
            assert tools == "Read" and "--allowedTools" not in argv
        # Every file part was written into the working directory and named
        # in the prompt; nothing else is in there.
        file_parts = [p for p in request.parts if p.is_file]
        assert len(run.files) == len(file_parts), label
        for name in run.files:
            assert f"./{name}" in run.stdin
        for part, name in zip(file_parts, sorted(run.files), strict=True):
            assert run.files[name] == part.read_bytes()
        # The system text reaches --system-prompt after the agent framing.
        system = argv[argv.index("--system-prompt") + 1]
        assert system.startswith(AGENT_FRAMING)
        if request.system:
            assert system.endswith(request.system)
        # Roles: reflection is "sonnet"; writer and fast use the CLI default.
        model = argv[argv.index("--model") + 1] if "--model" in argv else None
        assert model == ("sonnet" if label in REFLECTION_LABELS else None), label
        assert run.env["PWD"] == run.cwd

    refine_runs = [run for label, _, run in seen if label == "refine"]
    assert any(name.endswith(".pdf") for run in refine_runs for name in run.files)
    section_runs = [run for label, _, run in seen if label == "section"]
    assert any(name.endswith(".png") for run in section_runs for name in run.files)
    # Parsers ran on the CLI text: the discovered citation made it through
    # discovery, verification and the writer into outline.json.
    outline = json.load(open(os.path.join(base, "outline.json")))
    assert outline["intro_related_work_plan"]["introduction_strategy"][
        "citation_candidates"
    ] == ["Touvron2021TrainingDataefficient"]


def test_gemini_model_names_stop_the_run_before_any_cli_call(
    tmp_path, agent_cli, fake_latex
):
    seen = agent_cli("claude-code")
    _activate_toml(
        tmp_path,
        'backend = "claude-code"\n[models]\nwriter = "gemini-3.1-pro-preview"\n',
    )
    base = _base_dir(tmp_path)
    assert _write(base, use_plotting=False) is False
    state = _state(base)
    assert state["status"] == "interrupted"
    assert state["stages"]["outline"]["status"] == "interrupted"
    assert state["stages"]["outline"]["attempts"] == 1  # not retried
    assert state["stop"]["reason"] == "fatal"
    assert "gemini-3.1-pro-preview" in state["stop"]["message"]
    assert seen == []


def test_not_logged_in_stops_the_run_and_resume_finishes(
    tmp_path, agent_cli, fake_latex
):
    logged_out = ProcessResult(1, fixture_text("claude_not_logged_in.jsonl"), "")
    first = agent_cli("claude-code", responder=lambda label, run: logged_out)
    _activate_toml(tmp_path, CONFIG)
    base = _base_dir(tmp_path)
    assert _write(base, use_plotting=False) is False
    state = _state(base)
    assert state["stop"]["reason"] == "fatal"
    assert "not logged in" in state["stop"]["message"]
    assert len(first) == 1  # one CLI run, then everything stopped

    second = agent_cli("claude-code")
    assert _write(base, use_plotting=False)
    assert _state(base)["status"] == "done"
    assert _state(base)["stop"] is None
    assert second


# --- init -> config file -> CLI checks -> backend -------------------------------------------


def _cli(monkeypatch, capsys, argv):
    import paper_writing_cli

    monkeypatch.setattr(sys, "argv", ["paper_writing_cli.py", *argv])
    code = 0
    try:
        paper_writing_cli.main()
    except SystemExit as e:
        code = e.code
    return code, capsys.readouterr()


@pytest.mark.parametrize("backend", ["claude-code", "opencode", "codex"])
def test_init_template_runs_through_the_cli(
    tmp_path, agent_cli, fake_latex, monkeypatch, capsys, backend
):
    import paper_writing_cli

    config = tmp_path / "paper-orchestra.toml"
    assert (
        paper_writing_cli.init_main(["--backend", backend, "--output", str(config)])
        == 0
    )
    seen = agent_cli(backend)
    base = str(tmp_path / "out")
    code, out = _cli(
        monkeypatch,
        capsys,
        [
            "--raw_materials_dir",
            RAW_MATERIALS,
            "--latex_template_dir",
            TEMPLATE_DIR,
            "--output_dir",
            base,
            "--config",
            str(config),
            "--research_cutoff",
            "2024-11",
        ],
    )
    assert code == 0, out.err
    assert f"[{backend}]" in out.out  # the role table printed by the CLI
    assert os.path.exists(os.path.join(base, "final_paper.pdf"))

    expected = {
        "claude-code": {"writer": "opus", "reflection": "opus", "fast": "haiku"},
        "opencode": {"writer": None, "reflection": None, "fast": None},
        "codex": {"writer": None, "reflection": None, "fast": None},
    }[backend]
    role_of = {
        "outline": "writer",
        "lit_writer": "writer",
        "section": "writer",
        "discovery": "fast",
        **{label: "reflection" for label in REFLECTION_LABELS},
    }
    for label, _, run in seen:
        argv = run.argv
        model = argv[argv.index("--model") + 1] if "--model" in argv else None
        assert model == expected[role_of[label]], (label, argv)


def test_cli_fatal_error_exits_with_fix_and_resume_command(
    tmp_path, agent_cli, fake_latex, monkeypatch, capsys
):
    logged_out = ProcessResult(1, fixture_text("claude_not_logged_in.jsonl"), "")
    agent_cli("claude-code", responder=lambda label, run: logged_out)
    config = tmp_path / "paper-orchestra.toml"
    config.write_text(CONFIG)
    base = str(tmp_path / "out")
    argv = [
        "--raw_materials_dir",
        RAW_MATERIALS,
        "--latex_template_dir",
        TEMPLATE_DIR,
        "--output_dir",
        base,
        "--config",
        str(config),
    ]
    code, out = _cli(monkeypatch, capsys, argv)
    assert code == 4
    assert "retrying cannot fix" in out.err
    assert "Not logged in" in out.err
    assert "--output_dir " + base in out.err
