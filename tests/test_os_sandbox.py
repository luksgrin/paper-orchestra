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

"""The OS-level sandbox around figure code, the isolation setting, the TikZ
preflight and vector plot output."""

import os
import shutil
import sys
import time

import pytest

from tests.test_pipeline import (  # noqa: F401  (fixtures)
    Script,
    _base_dir,
    _state,
    _write,
    env,
    fake_latex,
)
from utils import config as cfg
from utils import llm, os_sandbox, plot_sandbox
from utils.llm.backends.fake_backend import FakeBackend
from utils.plot_sandbox import run_matplotlib, run_sandboxed, run_tikz, sandbox_env

needs_pdflatex = pytest.mark.skipif(
    shutil.which("pdflatex") is None, reason="needs pdflatex"
)
needs_macos_sandbox = pytest.mark.skipif(
    os_sandbox.detect_os_sandbox()[0] != "sandbox-exec",
    reason="needs a working sandbox-exec (macOS)",
)
needs_bwrap = pytest.mark.skipif(
    os_sandbox.detect_os_sandbox()[0] != "bwrap", reason="needs a working bwrap (Linux)"
)
OS_KIND = os_sandbox.detect_os_sandbox()[0]
needs_os_sandbox = pytest.mark.skipif(OS_KIND is None, reason="no OS sandbox here")

PLOT = (
    "import matplotlib.pyplot as plt\nimport numpy as np\n"
    "plt.plot(np.random.rand(10), label='x')\nplt.xlabel('epoch')\nplt.legend()\n"
)
TIKZ = r"\node[draw] (a) {Student}; \node[draw, right=of a] (b) {Teacher}; \draw[-{Stealth}] (b) -- (a);"


@pytest.fixture(autouse=True)
def _fresh_detection(monkeypatch):
    monkeypatch.setattr(os_sandbox, "_warned", False)
    plot_sandbox._preflight_cache.clear()
    yield
    plot_sandbox._preflight_cache.clear()


# --- profile and command line ----------------------------------------------------


def test_macos_profile_rules(tmp_path):
    scratch = str(tmp_path / "scratch")
    os.makedirs(scratch)
    py = "/opt/python3.11"
    tex = "/usr/local/texlive"
    profile = os_sandbox.macos_profile(scratch, [py, tex], exec_paths=[py, tex])
    real = os.path.realpath(scratch)
    assert profile.startswith("(version 1)\n(deny default)\n")
    assert "network" not in profile  # nothing allows the network
    assert "mach-lookup" not in profile
    assert f'(allow file-write* (subpath "{real}") (literal "/dev/null"))' in profile
    assert f'(subpath "{py}")' in profile and f'(subpath "{tex}")' in profile
    assert (
        '(allow process-exec (subpath "/opt/python3.11") (subpath "/usr/local/texlive"))'
        in profile
    )
    home = os.path.expanduser("~")
    reads = [
        line for line in profile.splitlines() if line.startswith("(allow file-read* ")
    ][0]
    assert f'(subpath "{home}")' not in reads
    # The home directory is only stat-able as an ancestor of allowed paths.
    meta = [line for line in profile.splitlines() if "file-read-metadata" in line][0]
    assert "(subpath" not in meta


def test_bwrap_command_line(tmp_path):
    scratch = str(tmp_path / "scratch")
    os.makedirs(scratch)
    home = os.path.expanduser("~")
    py = os.path.join(home, ".local/share/uv/python/cpython")
    argv = os_sandbox.bwrap_prefix(
        scratch, [py, "/usr/local/texlive"], bwrap="/usr/bin/bwrap"
    )
    real = os.path.realpath(scratch)
    assert argv[:3] == ["/usr/bin/bwrap", "--unshare-all", "--die-with-parent"]
    assert "--share-net" not in argv
    assert ["--ro-bind-try", "/usr", "/usr"] == argv[
        argv.index("/usr") - 1 : argv.index("/usr") + 2
    ]
    # The home directory is an empty tmpfs; the Python installation inside
    # it is bound read-only after it, and the scratch dir is the only rw bind.
    assert argv.index("--tmpfs", argv.index("/tmp")) < argv.index(py)
    assert ["--tmpfs", home] == argv[argv.index(home) - 1 : argv.index(home) + 1]
    assert ["--ro-bind", py, py] == argv[argv.index(py) - 1 : argv.index(py) + 2]
    assert argv.count("--bind") == 1
    assert argv[-4:] == ["--bind", real, real, "--chdir"] or argv[-5:-1] == [
        "--bind",
        real,
        real,
        "--chdir",
    ]
    assert argv[-1] == real


def test_wrap_process_is_unchanged(tmp_path):
    assert os_sandbox.wrap(["/bin/true"], "process", str(tmp_path), []) == ["/bin/true"]


# --- selection ----------------------------------------------------------------------


def test_isolation_levels(monkeypatch, capsys):
    assert os_sandbox.resolve_isolation("process") == "process"
    monkeypatch.setattr(
        os_sandbox, "detect_os_sandbox", lambda: (None, "no sandbox here")
    )
    with pytest.raises(os_sandbox.SandboxUnavailableError, match="no sandbox here"):
        os_sandbox.resolve_isolation("os")
    assert os_sandbox.resolve_isolation("auto") == "process"
    assert os_sandbox.resolve_isolation(None) == "process"
    out = capsys.readouterr().out
    assert out.count("reduced isolation") == 1  # warned once
    monkeypatch.setattr(os_sandbox, "detect_os_sandbox", lambda: ("bwrap", "ok"))
    assert os_sandbox.resolve_isolation("auto") == "bwrap"
    assert os_sandbox.resolve_isolation("os") == "bwrap"
    with pytest.raises(ValueError):
        os_sandbox.resolve_isolation("container")


def test_sandbox_config_setting():
    c = cfg.parse_config({"plotting": {"sandbox": "os"}}, "f.toml")
    assert c.sandbox_level() == "os"
    assert cfg.OrchestraConfig().sandbox_level() == "auto"
    assert cfg.OrchestraConfig.from_dict(c.to_dict()) == c
    with pytest.raises(cfg.ConfigError, match="sandbox must be one of"):
        cfg.parse_config({"plotting": {"sandbox": "docker"}}, "f.toml")


def test_required_os_sandbox_fails_the_run_early(
    tmp_path, env, fake_latex, monkeypatch
):
    monkeypatch.setattr(os_sandbox, "detect_os_sandbox", lambda: (None, "nothing here"))
    cfg.activate(cfg.OrchestraConfig(sandbox="os", diagram_renderer="matplotlib"))
    script = Script()
    llm.register_backend("fake", FakeBackend(script))
    base = _base_dir(tmp_path)
    assert _write(base, use_plotting=True) is False
    assert "nothing here" in _state(base)["error"]
    assert sum(script.seen.values()) == 0  # before any model call


def test_sandbox_level_is_not_in_the_plotting_hash(tmp_path, env, fake_latex):
    def run(level):
        cfg.activate(
            cfg.OrchestraConfig(
                sandbox=level, diagram_renderer="matplotlib", source="f.toml"
            )
        )
        llm.register_backend("fake", FakeBackend(Script()))
        assert _write(_base_dir(tmp_path), use_plotting=True)
        return _state(_base_dir(tmp_path))["stages"]["plotting"]

    first = run("process")
    assert first["figure_code_isolation"] == ["process"]
    second = run("auto")
    assert second["attempts"] == 1  # not rerun
    assert "sandbox" not in second["inputs"]


# --- TikZ preflight -------------------------------------------------------------------


def test_tikz_preflight_names_what_is_missing(monkeypatch):
    monkeypatch.setattr(plot_sandbox, "find_pdflatex", lambda: None)
    problem = plot_sandbox.tikz_preflight("process")
    assert "pdflatex was not found" in problem


def test_preflight_failure_stops_the_run_with_the_alternative(
    tmp_path, env, fake_latex, monkeypatch
):
    monkeypatch.setattr(plot_sandbox, "find_pdflatex", lambda: None)
    cfg.activate(cfg.OrchestraConfig())  # default renderer: tikz
    script = Script()
    llm.register_backend("fake", FakeBackend(script))
    base = _base_dir(tmp_path)
    assert _write(base, use_plotting=True) is False
    error = _state(base)["error"]
    assert "TikZ" in error and "pdflatex was not found" in error
    assert 'diagram_renderer = "matplotlib"' in error
    assert sum(script.seen.values()) == 0


def test_preflight_not_needed_with_matplotlib_or_without_plotting(
    tmp_path, env, fake_latex, monkeypatch
):
    from methods.pipeline import PaperConfig, plotting_preflight

    monkeypatch.setattr(plot_sandbox, "find_pdflatex", lambda: None)
    cfg.activate(cfg.OrchestraConfig())
    assert plotting_preflight(PaperConfig("b", "t", use_plotting=False)) is None
    mpl = PaperConfig(
        "b",
        "t",
        use_plotting=True,
        image_model_name=False,
        diagram_renderer="matplotlib",
    )
    assert plotting_preflight(mpl) is None
    image = PaperConfig(
        "b", "t", use_plotting=True, image_model_name="img", diagram_renderer="tikz"
    )
    assert plotting_preflight(image) is None


@needs_pdflatex
def test_tikz_preflight_passes_here_and_is_cached(monkeypatch):
    assert plot_sandbox.tikz_preflight() is None
    calls = []
    monkeypatch.setattr(plot_sandbox, "run_tikz", lambda *a, **k: calls.append(1))
    assert plot_sandbox.tikz_preflight() is None
    assert calls == []


# --- vector plots -----------------------------------------------------------------------


def test_plot_pdf_embeds_truetype_fonts_and_is_deterministic():
    import pymupdf

    a = run_matplotlib(PLOT, want_pdf=True)
    b = run_matplotlib(PLOT, want_pdf=True)
    assert a.ok, a.error
    assert a.pdf_bytes == b.pdf_bytes  # byte-identical across runs
    with pymupdf.open(stream=a.pdf_bytes, filetype="pdf") as doc:
        fonts = doc[0].get_fonts()
    assert fonts
    for xref, ext, ftype, *_ in fonts:
        # Embedded TrueType (as a CID Type0 font), not Type 3.
        assert ftype in ("TrueType", "Type0") and ext == "ttf", (ftype, ext)


# --- the macOS sandbox, for real ------------------------------------------------------------


def _probe(code, isolation="os"):
    return run_matplotlib(
        code + "\nimport matplotlib.pyplot as plt\nplt.plot([1])\n", isolation=isolation
    )


@needs_os_sandbox
def test_network_is_blocked():
    result = _probe(
        "import socket\nsocket.create_connection(('1.1.1.1', 80), timeout=5)"
    )
    assert not result.ok
    assert (
        "PermissionError" in result.error or "Operation not permitted" in result.error
    )


@needs_os_sandbox
def test_reads_outside_the_allowed_paths_fail(tmp_path):
    fake_home = tmp_path / "home"
    (fake_home / ".ssh").mkdir(parents=True)
    (fake_home / ".ssh" / "id_ed25519").write_text("PRIVATE KEY")
    (fake_home / "project").mkdir()
    (fake_home / "project" / ".env").write_text("OPENAI_API_KEY=sk-x")
    (fake_home / "notes.txt").write_text("secret notes")
    for path in [
        fake_home / ".ssh" / "id_ed25519",
        fake_home / "project" / ".env",
        fake_home / "notes.txt",
    ]:
        result = _probe(f"print(open({str(path)!r}).read())")
        assert not result.ok and "Operation not permitted" in result.error, path
        assert "PRIVATE KEY" not in result.error and "sk-x" not in result.error
    # The real home directory: neither listable nor its key directory.
    home = os.path.expanduser("~")
    for target in (home, os.path.join(home, ".ssh"), os.path.join(home, ".config")):
        result = _probe(f"import os\nprint(os.listdir({target!r}))")
        assert not result.ok, target
        assert (
            "Operation not permitted" in result.error or "No such file" in result.error
        )


@needs_os_sandbox
def test_repository_env_file_is_unreadable():
    from tests.conftest import REPO_ROOT

    target = os.path.join(REPO_ROOT, ".env")
    result = _probe(f"print(open({target!r}).read())")
    assert not result.ok
    assert "Operation not permitted" in result.error or "No such file" in result.error


@needs_os_sandbox
def test_writes_outside_the_scratch_dir_fail(tmp_path):
    outside = tmp_path / "written-outside.txt"
    result = _probe(f"open({str(outside)!r}, 'w').write('x')")
    assert not result.ok and "Operation not permitted" in result.error
    assert not outside.exists()  # prevented, not merely not copied back


@needs_os_sandbox
def test_normal_plot_renders_byte_identical_to_the_unsandboxed_output():
    sandboxed = run_matplotlib(PLOT, want_pdf=True, isolation="os")
    plain = run_matplotlib(PLOT, want_pdf=True, isolation="process")
    assert sandboxed.ok, sandboxed.error
    assert sandboxed.isolation == OS_KIND and plain.isolation == "process"
    assert sandboxed.image_b64 == plain.image_b64
    assert sandboxed.pdf_bytes == plain.pdf_bytes


@needs_os_sandbox
@needs_pdflatex
def test_tikz_renders_byte_identical_to_the_unsandboxed_output():
    sandboxed = run_tikz(TIKZ, isolation="os")
    plain = run_tikz(TIKZ, isolation="process")
    assert sandboxed.ok, sandboxed.error
    assert sandboxed.isolation == OS_KIND
    assert sandboxed.pdf_bytes == plain.pdf_bytes
    assert sandboxed.image_b64 == plain.image_b64


@needs_os_sandbox
def test_timeout_kills_the_process_group_through_the_wrapper(tmp_path):
    scratch = os.path.realpath(str(tmp_path))
    code = (
        "import subprocess, sys\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'])\n"
        "print(child.pid, flush=True)\n"
        "while True:\n"
        "    pass\n"
    )
    started = time.monotonic()
    run = run_sandboxed(
        [sys.executable, "-c", code],
        cwd=scratch,
        env=sandbox_env(scratch),
        timeout=3,
        isolation=OS_KIND,
    )
    assert run.timed_out and run.isolation == OS_KIND
    assert time.monotonic() - started < 30
    child = int(run.stdout.split()[0])
    time.sleep(0.5)
    with pytest.raises(ProcessLookupError):
        os.kill(child, 0)


@needs_bwrap
def test_bwrap_live_smoke():  # pragma: no cover - Linux with bwrap only
    result = run_matplotlib(PLOT, isolation="os")
    assert result.ok and result.isolation == "bwrap"
