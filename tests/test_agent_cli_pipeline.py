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

"""The whole pipeline (no plotting) through the real ClaudeCodeBackend class,
with a fake process runner standing in for the `claude` CLI.

It proves the wiring of every stage: file parts are written into the CLI's
working directory and named in the prompt, the literature discovery step
turns on web search (and only it), system prompts reach --system-prompt,
and the answers go through each call site's parser. The canned answers are
the ones tests/test_pipeline.py uses with the FakeBackend.
"""

import os
import threading
from collections import Counter

import pytest

from tests.agent_cli_helpers import FakeRunner, claude_result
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
from utils.llm import registry
from utils.llm.backends import agent_cli
from utils.llm.backends.agent_cli import AGENT_FRAMING
from utils.llm.backends.claude_code_backend import ClaudeCodeBackend

_current = threading.local()


class RecordingClaudeCode(ClaudeCodeBackend):
    """The real backend; it only remembers which request each run serves."""

    def run_once(self, request, model, binary, repair=None):
        _current.request = request
        return super().run_once(request, model, binary, repair=repair)


@pytest.fixture
def claude_cli(monkeypatch, tmp_path, env):
    import methods.agents.literature_review_agent as lit
    import methods.pipeline as pipeline

    # Discovery has a hard-coded Gemini model name; with an agent backend the
    # model must come from configuration (see the report). "default" = the
    # CLI's own default model.
    monkeypatch.setattr(lit, "DISCOVERY_MODEL_NAME", "default")
    monkeypatch.setattr(pipeline, "DISCOVERY_MODEL_NAME", "default")
    agent_cli.reset_call_slots()

    fake_bin = tmp_path / "bin" / "claude"
    fake_bin.parent.mkdir()
    fake_bin.write_text("#!/bin/sh\nexit 99\n")
    fake_bin.chmod(0o755)

    seen = []

    def respond(run):
        request = _current.request
        label = classify(request)
        seen.append((label, request, run))
        return claude_result(ANSWERS[label])

    runner = FakeRunner(respond)
    backend = RecordingClaudeCode(runner=runner, binary=str(fake_bin))
    llm.register_backend("claude-code", backend)
    monkeypatch.setenv(llm.BACKEND_ENV_VAR, "claude-code")
    yield seen
    registry.register_backend("claude-code", registry._claude_code_factory)


def test_pipeline_runs_every_stage_through_claude_code(
    tmp_path, claude_cli, fake_latex
):
    base = _base_dir(tmp_path)
    assert _write(
        base,
        use_plotting=False,
        writer_model_name="default",
        reflection_model_name="sonnet",
    )

    state = _state(base)
    assert state["status"] == "done"
    assert all(s["status"] == "done" for s in state["stages"].values())
    assert state["stages"]["outline"]["inputs"]["backend"] == "claude-code"
    assert os.path.exists(os.path.join(base, "final_paper.pdf"))

    labels = Counter(label for label, _, _ in claude_cli)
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

    for label, request, run in claude_cli:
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
        # Model handling: writer calls use the CLI default, refinement "sonnet".
        model = argv[argv.index("--model") + 1] if "--model" in argv else None
        if label in ("review", "meta_review", "refine", "format_review"):
            assert model == "sonnet", label
        else:
            assert model is None, label
        assert run.env["PWD"] == run.cwd

    refine_runs = [run for label, _, run in claude_cli if label == "refine"]
    assert any(name.endswith(".pdf") for run in refine_runs for name in run.files)
    section_runs = [run for label, _, run in claude_cli if label == "section"]
    assert any(name.endswith(".png") for run in section_runs for name in run.files)
    # Parsers ran on the CLI text: the outline's discovered citation made it
    # through discovery, verification and the writer into outline.json.
    import json

    outline = json.load(open(os.path.join(base, "outline.json")))
    assert outline["intro_related_work_plan"]["introduction_strategy"][
        "citation_candidates"
    ] == ["Touvron2021TrainingDataefficient"]


def test_pipeline_with_gemini_model_names_fails_fast(tmp_path, claude_cli, fake_latex):
    """Today's default model names are rejected before any CLI run."""
    base = _base_dir(tmp_path)
    assert not _write(base, use_plotting=False)
    assert claude_cli == []
