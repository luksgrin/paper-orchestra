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

"""The figure-code sandbox and the two diagram renderers."""

import base64
import glob
import json
import os
import shutil
import sys
import tempfile
import time

import pytest
from PIL import Image

from tests.test_pipeline import (  # noqa: F401  (fixtures)
    ANSWERS,
    Script,
    _base_dir,
    _state,
    _write,
    classify,
    env,
    fake_latex,
)
from utils import config as cfg
from utils import llm
from utils.diagram_renderers import get_renderer
from utils.llm.backends.fake_backend import FakeBackend
from utils.plot_sandbox import (
    check_image,
    extract_code,
    run_matplotlib,
    run_sandboxed,
    run_tikz,
    sandbox_env,
)

needs_pdflatex = pytest.mark.skipif(
    shutil.which("pdflatex") is None, reason="needs pdflatex"
)

PLOT = """
import matplotlib.pyplot as plt
import numpy as np
plt.figure(figsize=(4, 3))
plt.plot(np.random.rand(20))   # unseeded on purpose: the sandbox seeds it
plt.title("demo")
plt.show()
"""

TIKZ_OK = r"""\documentclass[tikz,border=6pt]{standalone}
\usetikzlibrary{arrows.meta,positioning}
\begin{document}
\begin{tikzpicture}
\node[draw, rounded corners] (s) {Student};
\node[draw, right=of s] (t) {Teacher};
\draw[-{Stealth}] (t) -- (s);
\end{tikzpicture}
\end{document}
"""


def _scratch_dirs():
    return set(glob.glob(os.path.join(tempfile.gettempdir(), "po-plot-*")))


# --- the Python sandbox ----------------------------------------------------------


def test_normal_plot_is_deterministic_and_a_real_jpeg():
    first = run_matplotlib(PLOT)
    second = run_matplotlib(PLOT)
    assert first.ok, first.error
    assert first.image_b64 == second.image_b64
    data = base64.b64decode(first.image_b64)
    assert data[:2] == b"\xff\xd8"
    assert first.source == PLOT


def test_pdf_output_is_deterministic():
    a = run_matplotlib(PLOT, want_pdf=True)
    b = run_matplotlib(PLOT, want_pdf=True)
    assert a.pdf_bytes.startswith(b"%PDF-") and a.pdf_bytes == b.pdf_bytes


def test_secrets_in_the_environment_do_not_reach_the_code(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-very-secret")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-very-secret")
    monkeypatch.setenv("PYTHONPATH", "/somewhere/evil")
    result = run_matplotlib("import os\nraise SystemError(repr(dict(os.environ)))")
    assert not result.ok
    leaked = result.error
    assert "very-secret" not in leaked and "API_KEY" not in leaked
    assert "/somewhere/evil" not in leaked
    assert "MPLBACKEND" in leaked  # the allowlisted environment is what it sees


def test_environment_is_an_allowlist(monkeypatch, tmp_path):
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "tok")
    env = sandbox_env(str(tmp_path))
    assert set(env) <= {
        "PATH",
        "HOME",
        "TMPDIR",
        "MPLBACKEND",
        "MPLCONFIGDIR",
        "PYTHONHASHSEED",
        "PYTHONDONTWRITEBYTECODE",
        "PYTHONNOUSERSITE",
        "PYTHONIOENCODING",
        "SOURCE_DATE_EPOCH",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
    }
    assert env["HOME"].startswith(str(tmp_path))


def test_only_the_figure_comes_back_and_the_scratch_dir_is_removed(tmp_path):
    outside = tmp_path / "written-outside.txt"
    before = _scratch_dirs()
    code = (
        "import matplotlib.pyplot as plt\n"
        "open('stolen.txt', 'w').write('data')\n"
        "open('output.pdf', 'wb').write(b'not the figure')\n"
        f"open({str(outside)!r}, 'w').write('x')\n"
        "plt.plot([1, 2])\n"
    )
    result = run_matplotlib(code, isolation="process")
    assert result.ok and result.pdf_bytes is None
    assert base64.b64decode(result.image_b64)[:2] == b"\xff\xd8"
    assert _scratch_dirs() == before  # nothing left behind
    # Not prevented at process level, only not copied back (documented
    # limit; the OS sandbox prevents it, see test_os_sandbox.py).
    assert outside.exists()


def test_code_without_a_figure_or_with_an_error_is_reported():
    assert "created no matplotlib figure" in run_matplotlib("x = 1").error
    error = run_matplotlib("import matplotlib.pyplot as plt\nplt.plot(undefined)").error
    assert "NameError" in error and "undefined" in error


def test_infinite_loop_and_its_children_are_killed_at_the_timeout(tmp_path):
    code = (
        "import subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'])\n"
        "print(child.pid, flush=True)\n"
        "while True:\n"
        "    pass\n"
    )
    started = time.monotonic()
    run = run_sandboxed(
        [sys.executable, "-c", code],
        cwd=str(tmp_path),
        env=sandbox_env(str(tmp_path)),
        timeout=3,
    )
    assert run.timed_out and time.monotonic() - started < 30
    child_pid = int(run.stdout.split()[0])
    time.sleep(0.5)
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid, 0)
    result = run_matplotlib("while True:\n    pass\n", timeout=2)
    assert "did not finish within 2 seconds" in result.error


@pytest.mark.parametrize(
    "make, message",
    [
        (lambda p: p.write_bytes(b"not an image at all"), "not a valid image"),
        (lambda p: p.write_bytes(b""), "unreasonable size"),
        (lambda p: Image.new("RGB", (30000, 20)).save(p, "JPEG"), "dimensions"),
        (lambda p: Image.new("RGB", (4, 4)).save(p, "JPEG"), "dimensions"),
    ],
)
def test_bad_output_images_are_rejected(tmp_path, make, message):
    path = tmp_path / "output.jpg"
    make(path)
    with pytest.raises(ValueError, match=message):
        check_image(str(path))


def test_huge_figure_is_rejected():
    code = "import matplotlib.pyplot as plt\nplt.figure(figsize=(80, 80))\nplt.plot([1, 2])\n"
    result = run_matplotlib(code)
    assert not result.ok
    assert "dimensions" in result.error or "decompression bomb" in result.error


def test_extract_code():
    assert extract_code("x\n```python\na = 1\n```\ny", ("python",)) == "a = 1"
    assert extract_code("```latex\n\\node{};\n```", ("latex", "tex")) == "\\node{};"
    assert extract_code("```\nplain\n```", ("python",)) == "plain"
    assert extract_code("a = 2", ("python",)) == "a = 2"


# --- LaTeX / TikZ ------------------------------------------------------------------


@needs_pdflatex
def test_tikz_renders_a_pdf_and_a_jpeg_deterministically():
    a, b = run_tikz(TIKZ_OK), run_tikz(TIKZ_OK)
    assert a.ok, a.error
    assert a.pdf_bytes.startswith(b"%PDF-") and a.pdf_bytes == b.pdf_bytes
    assert base64.b64decode(a.image_b64)[:2] == b"\xff\xd8"
    assert a.image_b64 == b.image_b64


@needs_pdflatex
def test_tikz_body_only_is_wrapped():
    result = run_tikz(r"\node[draw] {Only a body};")
    assert result.ok, result.error
    assert "\\documentclass[tikz" in result.source


@needs_pdflatex
def test_tikz_compile_error_returns_the_log_lines():
    result = run_tikz(r"\node {\undefinedmacro};")
    assert not result.ok
    assert result.error.startswith("LaTeX compilation failed")
    assert "Undefined control sequence" in result.error


@needs_pdflatex
def test_tikz_cannot_run_shell_commands_or_write_outside(tmp_path):
    pwned = tmp_path / "pwned"
    written = tmp_path / "written.tex"
    run_tikz(
        "\\immediate\\write18{touch " + str(pwned) + "}\n"
        "\\newwrite\\f\\immediate\\openout\\f=" + str(written) + "\n"
        "\\immediate\\write\\f{x}\\immediate\\closeout\\f\n"
        "\\node {x};"
    )
    assert not pwned.exists()
    assert not written.exists()


@needs_pdflatex
def test_tikz_infinite_loop_is_killed():
    result = run_tikz(r"\def\x{\x}\x", timeout=3)
    assert "did not finish within 3 seconds" in result.error


# --- renderers through the figure pipeline -------------------------------------------


def test_matplotlib_renderer_turns_an_answer_into_pdf_and_jpeg():
    result = get_renderer("matplotlib").render(ANSWERS["diagram_code"])
    assert result.ok and result.pdf_bytes.startswith(b"%PDF-")


@needs_pdflatex
def test_tikz_renderer_turns_an_answer_into_pdf_and_jpeg():
    result = get_renderer("tikz").render("```latex\n" + TIKZ_OK + "```")
    assert result.ok and result.pdf_bytes.startswith(b"%PDF-")


def test_unknown_renderer():
    with pytest.raises(ValueError, match="matplotlib, tikz"):
        get_renderer("svg")


def test_renderer_prompts_include_previous_failure():
    from utils.figure_geometry import PageGeometry, figure_size

    renderer = get_renderer("tikz")
    geometry = PageGeometry()
    size = figure_size(geometry, "diagram", "4:3")
    prompt = renderer.code_prompt(
        "two boxes", size, geometry, "bad code", "! Undefined"
    )
    assert "13.0 cm" in prompt or "14.0 cm" in prompt
    assert "bad code" in prompt and "! Undefined" in prompt
    assert "bad code" not in renderer.code_prompt(
        "two boxes", size, geometry, "bad code", None
    )


class FixesAfterFeedback(Script):
    """The first code answer is broken; the critic asks for changes once; the
    second answer works. Records the code requests."""

    def __init__(self, label, bad, good):
        super().__init__()
        self.label, self.bad, self.good = label, bad, good
        self.code_requests = []
        self.critic_requests = []

    def __call__(self, req, model):
        label = classify(req)
        if label == self.label:
            self.code_requests.append(req)
            self.seen[label] += 1
            self.answered[label] += 1
            return self.bad if len(self.code_requests) == 1 else self.good
        if label == "critic":
            self.critic_requests.append(req)
            self.seen[label] += 1
            self.answered[label] += 1
            if len(self.critic_requests) == 1:
                return json.dumps(
                    {"critic_suggestions": "Fix it.", "revised_description": "fixed"}
                )
            return ANSWERS["critic"]
        return super().__call__(req, model)


def _figure_plan(kind):
    return {
        "figure_id": f"Fig {kind}",
        "title": kind,
        "plot_type": kind,
        "data_source": "experimental_log.md",
        "objective": "o",
        "aspect_ratio": "4:3",
    }


def _run_one(kind, script, renderer="matplotlib"):
    from methods.agents.plotting_agent import process_single_figure
    from tests.conftest import RAW_MATERIALS

    llm.register_backend("fake", FakeBackend(script))
    return process_single_figure(
        _figure_plan(kind),
        RAW_MATERIALS,
        model_name=llm.ModelSpec("m", "fake"),
        image_model_name=False,
        max_critic_rounds=2,
        diagram_renderer=renderer,
    )


def _all_text(req):
    return "\n".join(p.text or "" for p in req.parts if p.kind == "text")


def test_plot_code_error_is_fed_back(env):
    script = FixesAfterFeedback(
        "plot_code",
        "```python\nimport matplotlib.pyplot as plt\nplt.plot(undefined_name)\n```",
        ANSWERS["plot_code"],
    )
    result = _run_one("plot", script)
    assert result["base64_img"] and result["render_failures"] == 1
    # The failed code and its error go straight back for one fix, before
    # the critic sees the (fixed) figure.
    retry = _all_text(script.code_requests[1])
    assert "The previous code for this plot has a problem" in retry
    assert "undefined_name" in retry and "NameError" in retry


@needs_pdflatex
def test_tikz_compile_error_is_fed_back(env):
    script = FixesAfterFeedback(
        "tikz_code",
        "```latex\n\\node {\\undefinedmacro};\n```",
        ANSWERS["tikz_code"],
    )
    result = _run_one("diagram", script, renderer="tikz")
    assert result["renderer"] == "tikz" and result["render_failures"] == 1
    assert result["pdf_bytes"].startswith(b"%PDF-")
    retry = _all_text(script.code_requests[1])
    assert "The previous code for this diagram has a problem" in retry
    assert "Undefined control sequence" in retry
    assert "\\undefinedmacro" in retry


def test_code_rendered_diagram_uses_the_code_prompts(env):
    import utils.paper_banana_utils as pb

    script = Script()
    llm.register_backend("fake", FakeBackend(script))
    backend_requests = []
    original = script.__call__

    def spy(req, model):
        backend_requests.append(req)
        return original(req, model)

    llm.register_backend("fake", FakeBackend(spy))
    from methods.agents.plotting_agent import process_single_figure
    from tests.conftest import RAW_MATERIALS

    result = process_single_figure(
        _figure_plan("diagram"),
        RAW_MATERIALS,
        model_name=llm.ModelSpec("m", "fake"),
        image_model_name=False,
        max_critic_rounds=1,
    )
    firsts = [r.system for r in backend_requests]
    assert pb.DIAGRAM_CODE_PLANNER_AGENT_SYSTEM_PROMPT in firsts
    assert pb.DIAGRAM_CODE_STYLIST_AGENT_SYSTEM_PROMPT in firsts
    assert pb.DIAGRAM_PLANNER_AGENT_SYSTEM_PROMPT not in firsts
    assert result["renderer"] == cfg.DEFAULT_DIAGRAM_RENDERER


def test_image_model_still_used_for_diagrams_when_configured(env):
    script = Script()
    images = []

    def image(req, model):
        images.append((req, model))
        from tests.test_pipeline import PNG_B64

        return PNG_B64

    llm.register_backend("fake", FakeBackend(script, images=image))
    from methods.agents.plotting_agent import process_single_figure
    from tests.conftest import RAW_MATERIALS

    result = process_single_figure(
        _figure_plan("diagram"),
        RAW_MATERIALS,
        model_name=llm.ModelSpec("m", "fake"),
        image_model_name=llm.ModelSpec("img", "fake"),
        max_critic_rounds=1,
    )
    assert len(images) == 1 and images[0][1] == "img"
    assert result["renderer"] == "image_model" and result["pdf_bytes"] is None
    assert script.answered["diagram_code"] == 0


# --- the config switch -------------------------------------------------------------


def test_config_switch_parses_and_validates():
    c = cfg.parse_config({"plotting": {"diagram_renderer": "tikz"}}, "f.toml")
    assert c.diagram_renderer_name() == "tikz"
    assert cfg.OrchestraConfig().diagram_renderer_name() == cfg.DEFAULT_DIAGRAM_RENDERER
    assert cfg.OrchestraConfig.from_dict(c.to_dict()) == c
    with pytest.raises(cfg.ConfigError, match="diagram_renderer must be one of"):
        cfg.parse_config({"plotting": {"diagram_renderer": "svg"}}, "f.toml")


@needs_pdflatex
def test_renderer_change_reruns_plotting(tmp_path, env, fake_latex):
    def run(renderer):
        cfg.activate(
            cfg.OrchestraConfig(
                diagram_renderer=renderer, backend="fake", source="f.toml"
            )
        )
        llm.register_backend("fake", FakeBackend(Script()))
        assert _write(_base_dir(tmp_path), use_plotting=True)
        return _state(_base_dir(tmp_path))["stages"]

    first = run("matplotlib")
    assert first["plotting"]["inputs"]["diagram_renderer"] == "matplotlib"
    second = run("tikz")
    assert second["plotting"]["attempts"] == 2 and second["outline"]["attempts"] == 1
    assert second["plotting"]["inputs"]["diagram_renderer"] == "tikz"
    results = json.load(
        open(os.path.join(_base_dir(tmp_path), "plotting_results.json"))
    )
    assert results[1]["renderer"] == "tikz"
    assert results[1]["source_path"].endswith("_source.tex")
