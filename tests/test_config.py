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

"""paper-orchestra.toml: parsing, precedence, init, per-role routing, image
opt-in, stage invalidation, the concurrency cap and the OpenAI PDF fallback."""

import base64
import json
import os
import re
import sys
import threading
import time
import tomllib
from collections import Counter
from pathlib import Path

import shutil

import pytest

from tests.conftest import REPO_ROOT, openai_response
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
from utils.config_templates import SUGGESTIONS, TEMPLATE_BACKENDS, render_template
from utils.llm import LLMRequest, ModelSpec, Part
from utils.llm.backends.fake_backend import FakeBackend


def _write_toml(path, text):
    Path(path).write_text(text)
    return str(path)


# --- parsing and validation -------------------------------------------------------


def test_full_schema_parses(tmp_path):
    path = _write_toml(
        tmp_path / "paper-orchestra.toml",
        """
backend = "claude-code"
max_concurrency = 2
[models]
writer = "opus"
reflection = "default"
fast = { backend = "gemini", model = "gemini-flash-x" }
[image]
backend = "gemini"
model = "img"
[plotting]
reference_dir = "refs"
""",
    )
    c = cfg.load_config(path)
    assert c.backend == "claude-code" and c.max_concurrency == 2
    assert c.role("writer") == "opus" and c.role("writer").backend == "claude-code"
    assert c.role("reflection") == "" and c.role("reflection").backend == "claude-code"
    assert c.role("fast") == "gemini-flash-x" and c.role("fast").backend == "gemini"
    # Unset roles keep the default model name, with the file's backend.
    assert c.role("plotting") == cfg.DEFAULT_MODELS["plotting"]
    assert c.image_spec() == "img" and c.image_spec().backend == "gemini"
    assert c.reference_dir == str(tmp_path / "refs")  # relative to the file
    assert c.source == str(tmp_path / "paper-orchestra.toml")
    assert cfg.OrchestraConfig.from_dict(c.to_dict()) == c


@pytest.mark.parametrize(
    "text, message",
    [
        ('bakend = "gemini"', "unknown key"),
        ("[models]\nwriterr = 'x'", "unknown role 'writerr'"),
        ("[models]\nwriter = 3", "must be a string"),
        ("[models]\nwriter = { backend = 'gemini' }", "needs a model"),
        ("[models]\nwriter = { model = 'x', temp = 1 }", "unknown key"),
        ("max_concurrency = 0", "at least 1"),
        ("max_concurrency = true", "at least 1"),
        ('backend = ""', "non-empty"),
        ("[image]\nbackend = 'gemini'", "needs a model"),
        ("[plotting]\ndir = 'x'", "unknown key"),
        ("models = 'x'", "must be a table"),
        ("backend = ", "not valid TOML"),
    ],
)
def test_validation_errors(tmp_path, text, message):
    path = _write_toml(tmp_path / "c.toml", text)
    with pytest.raises(cfg.ConfigError, match=message):
        cfg.load_config(path)


def test_missing_explicit_config_is_an_error(tmp_path):
    with pytest.raises(cfg.ConfigError, match="does not exist"):
        cfg.load_config(str(tmp_path / "nope.toml"))


def test_lookup_order(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert cfg.load_config().source == "defaults"
    _write_toml(tmp_path / cfg.CONFIG_FILENAME, '[models]\nwriter = "cwd-model"')
    assert cfg.load_config().role("writer") == "cwd-model"
    other = _write_toml(tmp_path / "other.toml", '[models]\nwriter = "explicit"')
    assert cfg.load_config(other).role("writer") == "explicit"
    # Without an activated config, default lookups read ./paper-orchestra.toml.
    monkeypatch.delenv(cfg.CONFIG_ENV_VAR)
    assert cfg.role_model("writer") == "cwd-model"


def test_defaults_reproduce_original_behavior(monkeypatch):
    c = cfg.OrchestraConfig()
    assert {r: str(c.role(r)) for r in cfg.ROLES} == cfg.DEFAULT_MODELS
    assert all(c.role(r).backend is None for r in cfg.ROLES)  # heuristic decides
    assert c.image_spec() is None  # image generation is never on by default
    assert c.resolved()["roles"]["writer"]["backend"] == "gemini"
    assert c.resolved()["image"] is None


# --- precedence ------------------------------------------------------------------


def test_flags_override_the_file(tmp_path):
    path = _write_toml(
        tmp_path / "c.toml",
        """
backend = "openai"
[models]
writer = "file-writer"
fast = { backend = "gemini", model = "file-fast" }
""",
    )
    c = cfg.apply_overrides(
        cfg.load_config(path),
        models={"writer": "flag-writer", "fast": "flag-fast", "plotting": None},
    )
    assert c.role("writer") == "flag-writer" and c.role("writer").backend == "openai"
    # A model flag changes the model, not the role's configured backend.
    assert c.role("fast") == "flag-fast" and c.role("fast").backend == "gemini"
    # --backend replaces every role's backend.
    c = cfg.apply_overrides(c, backend="fake")
    assert {c.role(r).backend for r in cfg.ROLES} == {"fake"}


def test_backend_precedence_with_environment(monkeypatch):
    monkeypatch.setenv(llm.BACKEND_ENV_VAR, "openai")
    defaults = cfg.OrchestraConfig()
    # No backend in the config: the environment variable decides.
    assert defaults.resolved()["roles"]["writer"]["backend"] == "openai"
    # A backend in the config wins over the environment.
    c = cfg.parse_config({"backend": "gemini"})
    assert c.resolved()["roles"]["writer"]["backend"] == "gemini"


# --- image generation opt-in --------------------------------------------------------


def test_image_opt_in_rules(monkeypatch):
    # Built-in defaults (no file): off, whatever the backend.
    assert cfg.OrchestraConfig().image_spec() is None
    assert cfg.OrchestraConfig(backend="gemini").image_spec() is None
    assert cfg.OrchestraConfig(backend="openai").image_spec() is None
    monkeypatch.setenv(llm.BACKEND_ENV_VAR, "gemini")
    assert cfg.OrchestraConfig().image_spec() is None
    monkeypatch.delenv(llm.BACKEND_ENV_VAR)
    # An [image] section turns it on.
    on = cfg.parse_config({"image": {"backend": "gemini", "model": "img"}}, "f.toml")
    assert on.image_spec() == "img" and on.image_spec().backend == "gemini"
    # A config file without [image]: off.
    assert cfg.parse_config({"models": {"writer": "x"}}, "f.toml").image_spec() is None
    # --image_model_name turns it on.
    on = cfg.apply_overrides(cfg.parse_config({}, "f.toml"), image_model="flag-img")
    assert on.image_spec() == "flag-img"


needs_pdflatex = pytest.mark.skipif(
    shutil.which("pdflatex") is None, reason="needs pdflatex"
)


@pytest.mark.parametrize(
    "renderer",
    [
        pytest.param(None, marks=needs_pdflatex, id="default-tikz"),
        pytest.param("matplotlib", id="matplotlib"),
    ],
)
def test_diagram_drawn_from_code_without_image_generation(
    tmp_path, env, fake_latex, capsys, renderer
):
    cfg.activate(
        cfg.OrchestraConfig(backend="fake", source="f.toml", diagram_renderer=renderer)
    )
    expected = renderer or cfg.DEFAULT_DIAGRAM_RENDERER
    assert cfg.DEFAULT_DIAGRAM_RENDERER == "tikz"
    script = Script()
    backend = FakeBackend(script, images=lambda r, m: pytest.fail("no images"))
    llm.register_backend("fake", backend)
    base = _base_dir(tmp_path)
    assert _write(base, use_plotting=True)
    out = capsys.readouterr().out
    assert f"Diagram drawn from code ({expected})" in out
    assert not [c for c in backend.calls if c.kind == "image"]
    label = "tikz_code" if expected == "tikz" else "diagram_code"
    assert script.answered[label] == 1
    results = json.load(open(os.path.join(base, "plotting_results.json")))
    assert [r["figure_id"] for r in results] == ["Fig Acc", "Fig Method"]
    method = results[1]
    assert method["renderer"] == expected
    assert method["image_path"] == "figures/fig_method.pdf"
    assert method["preview_path"] == "figures/fig_method.jpg"
    ext = ".tex" if expected == "tikz" else ".py"
    assert method["source_path"] == f"figures/fig_method_source{ext}"
    # Plots are vector PDFs with a JPEG preview too.
    assert results[0]["image_path"] == "figures/fig_acc.pdf"
    assert results[0]["preview_path"] == "figures/fig_acc.jpg"
    figures = os.path.join(base, "latex_writeup", "figures")
    info = json.load(open(os.path.join(figures, "info.json")))
    assert [f["name"] for f in info] == ["fig_acc.pdf", "fig_method.pdf"]
    assert os.path.exists(os.path.join(figures, "fig_acc.jpg"))  # preview
    stage = _state(base)["stages"]["plotting"]
    assert stage["figure_code_isolation"] and set(stage["figure_code_isolation"]) <= {
        "sandbox-exec",
        "bwrap",
        "process",
    }
    assert open(os.path.join(figures, "fig_method.pdf"), "rb").read(5) == b"%PDF-"
    assert os.path.exists(os.path.join(figures, "fig_method.jpg"))  # preview
    assert os.path.exists(os.path.join(base, "final_paper.pdf"))
    assert _state(base)["models"].get("image") is None
    # The section writer saw both figures (the diagram through its preview).
    section = [r for r in backend.requests if classify(r) == "section"][0]
    assert [p.path.rsplit("/", 1)[-1] for p in section.parts if p.kind == "image"] == [
        "fig_acc.jpg",
        "fig_method.jpg",
    ]


# --- per-role routing ----------------------------------------------------------------

ROLE_OF_LABEL = {
    "outline": "writer",
    "lit_writer": "writer",
    "section": "writer",
    "review": "reflection",
    "meta_review": "reflection",
    "refine": "reflection",
    "format_review": "reflection",
    "discovery": "fast",
    "plan": "plotting",
    "style": "plotting",
    "plot_code": "plotting",
    "critic": "plotting",
    "caption": "plotting",
}


def test_every_role_reaches_its_backend(tmp_path, env, fake_latex):
    script = Script()
    backends = {
        role: FakeBackend(script, images=lambda r, m: ANSWERS_IMAGE, name=f"be-{role}")
        for role in ["writer", "reflection", "plotting", "fast", "image"]
    }
    for role, backend in backends.items():
        llm.register_backend(f"be-{role}", backend)
    try:
        cfg.activate(
            cfg.OrchestraConfig(
                backend="be-writer",
                models={
                    "writer": cfg.Setting("m-writer"),
                    "reflection": cfg.Setting("m-reflection", "be-reflection"),
                    "plotting": cfg.Setting("m-plotting", "be-plotting"),
                    "fast": cfg.Setting("", "be-fast"),  # backend default model
                },
                image=cfg.Setting("m-image", "be-image"),
                image_explicit=True,
                source="f.toml",
            )
        )
        base = _base_dir(tmp_path)
        assert _write(base, use_plotting=True)
    finally:
        for role in backends:
            llm.unregister_backend(f"be-{role}")

    for role, backend in backends.items():
        assert backend.calls, role
        for call in backend.calls:
            if call.kind == "image":
                assert role == "image" and call.model == "m-image"
                continue
            assert ROLE_OF_LABEL[classify(call.request)] == role
            assert call.model == ("" if role == "fast" else f"m-{role}")
    state = _state(base)
    assert state["models"]["fast"] == {"model": "", "backend": "be-fast"}
    assert state["models"]["image"] == {"model": "m-image", "backend": "be-image"}
    assert state["stages"]["literature"]["inputs"]["discovery_backend"] == "be-fast"
    assert state["stages"]["plotting"]["inputs"]["image_backend"] == "be-image"


ANSWERS_IMAGE = __import__("tests.test_pipeline", fromlist=["PNG_B64"]).PNG_B64


def test_helpers_outside_the_pipeline_use_their_roles(fake, tmp_path):
    from autoraters.lit_review_quality import rate_single_paper
    from utils.content_parsing_utils import extract_paper_title_from_citation

    backend = fake(['{"overall_quality_score": 1}', "A Title"])
    cfg.activate(
        cfg.OrchestraConfig(
            models={"judge": cfg.Setting("judge-m"), "fast": cfg.Setting("fast-m")}
        )
    )
    pdf = tmp_path / "p.pdf"
    pdf.write_bytes(b"%PDF")
    rate_single_paper(str(pdf))
    extract_paper_title_from_citation("[1] A. Author. A Title. 2020.")
    assert [c.model for c in backend.calls] == ["judge-m", "fast-m"]


# --- no hard-coded model names ------------------------------------------------------

ALLOWED = {
    "utils/config.py",  # the built-in defaults
    "utils/config_templates.py",  # init templates
}
SCANNED_DIRS = ["methods", "utils", "autoraters"]
MODEL_LITERAL = re.compile(r"""["'](gemini-[\w.-]+|gpt-[\w.-]+)["']""")


def test_no_literal_model_names_outside_defaults_and_templates():
    offenders = []
    files = [Path(REPO_ROOT, "paper_writing_cli.py")]
    for d in SCANNED_DIRS:
        files += Path(REPO_ROOT, d).rglob("*.py")
    for path in files:
        rel = path.relative_to(REPO_ROOT).as_posix()
        if rel in ALLOWED or rel.startswith("utils/llm/backends/"):
            continue
        for n, line in enumerate(path.read_text().splitlines(), 1):
            if MODEL_LITERAL.search(line):
                offenders.append(f"{rel}:{n}: {line.strip()}")
    assert offenders == []


# --- init ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", TEMPLATE_BACKENDS)
def test_init_template_parses_and_round_trips(backend):
    text = render_template(backend)
    c = cfg.parse_config(tomllib.loads(text), f"{backend}.toml")
    assert c.backend == backend
    for role, suggestion in SUGGESTIONS[backend].items():
        expected = "" if suggestion in (None, "default") else suggestion
        assert str(c.role(role)) == expected
    assert cfg.OrchestraConfig.from_dict(c.to_dict()) == c
    assert "SUGGESTIONS" in text and "your plan and budget" in text
    # Image generation is only on in the gemini template.
    assert (c.image_spec() is not None) == (backend == "gemini")


def test_init_command(tmp_path, monkeypatch, capsys):
    import paper_writing_cli

    out = tmp_path / "po.toml"

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["paper-orchestra", "init", *args])
        with pytest.raises(SystemExit) as e:
            paper_writing_cli.main()
        return e.value.code

    assert run("--backend", "claude-code", "--output", str(out)) == 0
    assert cfg.load_config(str(out)).role("writer") == "opus"
    assert run("--backend", "gemini", "--output", str(out)) == 1
    assert "already exists" in capsys.readouterr().err
    assert run("--backend", "gemini", "--output", str(out), "--force") == 0
    assert cfg.load_config(str(out)).backend == "gemini"
    # The default output is ./paper-orchestra.toml.
    monkeypatch.chdir(tmp_path)
    assert run() == 0
    assert (tmp_path / "paper-orchestra.toml").exists()


# --- config changes on resume ----------------------------------------------------------


def _run_with(tmp_path, config, use_plotting=False):
    cfg.activate(config)
    llm.register_backend(
        "fake", FakeBackend(Script(), images=lambda r, m: ANSWERS_IMAGE)
    )
    assert _write(_base_dir(tmp_path), use_plotting)
    return _state(_base_dir(tmp_path))["stages"]


def _attempts(stages):
    return {name: s["attempts"] for name, s in stages.items()}


def test_config_change_reruns_affected_stages(tmp_path, env, fake_latex):
    image = cfg.Setting("img-model", "fake")
    base_config = cfg.OrchestraConfig(image=image, image_explicit=True, source="f.toml")
    first = _run_with(tmp_path, base_config, use_plotting=True)
    assert set(_attempts(first).values()) == {1}

    # Same config: nothing reruns.
    assert _attempts(_run_with(tmp_path, base_config, True)) == _attempts(first)

    # A new fast model: literature reruns (and everything after it).
    changed = cfg.OrchestraConfig(
        models={"fast": cfg.Setting("other-fast")},
        image=image,
        image_explicit=True,
        source="f.toml",
    )
    stages = _attempts(_run_with(tmp_path, changed, True))
    assert stages["outline"] == 1 and stages["literature"] == 2
    assert stages["section_writing"] == 2

    # A new image model: plotting reruns, literature does not.
    changed2 = cfg.OrchestraConfig(
        models={"fast": cfg.Setting("other-fast")},
        image=cfg.Setting("img-2", "fake"),
        image_explicit=True,
        source="f.toml",
    )
    stages = _attempts(_run_with(tmp_path, changed2, True))
    assert stages["literature"] == 2 and stages["plotting"] == 2
    assert stages["outline"] == 1
    assert _state(_base_dir(tmp_path))["llm_config"]["image"]["model"] == "img-2"


def test_cli_resume_reuses_recorded_config(
    tmp_path, env, fake_latex, monkeypatch, capsys
):
    from tests.test_pipeline import _cli

    conf = _write_toml(tmp_path / "c.toml", '[models]\nwriter = "my-writer"')
    base = str(tmp_path / "cli_out")
    first = Script()
    llm.register_backend("fake", FakeBackend(first))
    code, _ = _cli(monkeypatch, capsys, base, "--config", conf)
    assert code == 0
    assert _state(base)["models"]["writer"]["model"] == "my-writer"

    # Resumed without --config (and no ./paper-orchestra.toml): the recorded
    # configuration is reused, so nothing reruns.
    monkeypatch.chdir(tmp_path)
    second = Script()
    llm.register_backend("fake", FakeBackend(second))
    code, out = _cli(monkeypatch, capsys, base)
    assert code == 0 and "recorded for this run" in out.out
    assert sum(second.seen.values()) == 0

    # A model flag overrides it: the writer stages rerun with the new model.
    third = Script()
    backend = FakeBackend(third)
    llm.register_backend("fake", backend)
    code, _ = _cli(monkeypatch, capsys, base, "--writer_model_name", "flag-writer")
    assert code == 0
    assert third.answered["outline"] == 1
    assert {c.model for c in backend.calls if classify(c.request) == "outline"} == {
        "flag-writer"
    }


def test_cli_rejects_missing_model_for_api_backend(tmp_path, env, monkeypatch, capsys):
    import paper_writing_cli

    from tests.conftest import RAW_MATERIALS, TEMPLATE_DIR

    conf = _write_toml(tmp_path / "c.toml", 'backend = "gemini"\n[models]\nwriter = ""')
    argv = ["paper-orchestra", "--raw_materials_dir", RAW_MATERIALS]
    argv += ["--latex_template_dir", TEMPLATE_DIR, "--output_dir", str(tmp_path / "o")]
    monkeypatch.setattr(sys, "argv", argv + ["--config", conf])
    with pytest.raises(SystemExit) as e:
        paper_writing_cli.main()
    assert e.value.code == 2
    assert "no model is set for the writer role" in capsys.readouterr().err


def test_cli_reports_invalid_config(tmp_path, env, monkeypatch, capsys):
    from tests.test_pipeline import _cli

    conf = _write_toml(tmp_path / "c.toml", "[models]\nauthor = 'x'")
    code, out = _cli(monkeypatch, capsys, str(tmp_path / "o"), "--config", conf)
    assert code == 2 and "unknown role 'author'" in out.err


# --- empty models -----------------------------------------------------------------------


def test_empty_model_rejected_by_api_backends_accepted_by_fake(fake, openai_client):
    with pytest.raises(ValueError, match="needs an explicit model name"):
        llm.generate(LLMRequest(parts=[Part.text_part("x")]), ModelSpec("", "openai"))
    openai_client.chat.completions.create.assert_not_called()
    backend = fake(["ok"])
    llm.generate(
        LLMRequest(parts=[Part.text_part("x")], parser=llm.identity_parse),
        ModelSpec("", "fake"),
    )
    assert backend.calls[0].model == ""


def test_model_spec_pickles_and_acts_as_str():
    import pickle

    spec = ModelSpec("opus", "claude-code")
    copy = pickle.loads(pickle.dumps(spec))
    assert copy == "opus" and copy.backend == "claude-code"
    assert "op" in spec and f"{spec}" == "opus" and json.dumps(spec) == '"opus"'


# --- concurrency cap --------------------------------------------------------------------


def _peak_concurrency(n_threads=8):
    lock = threading.Lock()
    state = {"now": 0, "peak": 0}

    def respond(req, model):
        with lock:
            state["now"] += 1
            state["peak"] = max(state["peak"], state["now"])
        time.sleep(0.05)
        with lock:
            state["now"] -= 1
        return "ok"

    backend = FakeBackend(respond, name="slow")
    # FakeBackend serializes its script under a lock; call the responder
    # outside it so concurrency is real.
    backend.generate = lambda req, model: {
        "raw_response": respond(req, model),
        "parsed_response": "ok",
    }
    llm.register_backend("slow", backend)
    threads = [
        threading.Thread(
            target=llm.generate,
            args=(LLMRequest(parts=[Part.text_part(f"q{i}")]), ModelSpec("m", "slow")),
        )
        for i in range(n_threads)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    llm.unregister_backend("slow")
    return state["peak"]


def test_concurrency_cap_is_honored():
    llm.set_max_concurrency(2)
    try:
        assert _peak_concurrency() == 2
    finally:
        llm.set_max_concurrency(None)
    assert _peak_concurrency() > 2  # unlimited by default


def test_backend_default_concurrency(monkeypatch):
    monkeypatch.setattr(FakeBackend, "default_max_concurrency", 3, raising=False)
    monkeypatch.setattr("utils.llm.api._backend_semaphores", {})
    assert _peak_concurrency() == 3


def test_pipeline_applies_configured_concurrency(tmp_path, env, fake_latex):
    _run_with(
        tmp_path,
        cfg.OrchestraConfig(max_concurrency=1, source="f.toml"),
    )
    assert llm.max_concurrency() == 1


# --- OpenAI PDF fallback ----------------------------------------------------------------


def test_openai_sends_pdf_as_delimited_text(openai_client, tmp_path):
    import pymupdf

    pdf = tmp_path / "draft.pdf"
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "WarmStart-KD distills a teacher. " * 10)
    doc.save(str(pdf))
    openai_client.chat.completions.create.return_value = openai_response('{"a": 1}')

    llm.generate(
        LLMRequest(
            parts=[Part.pdf(str(pdf)), Part.text_part("Refine it.")], system="sys"
        ),
        "gpt-5",
    )
    llm.generate(LLMRequest(parts=[Part.pdf(data=pdf.read_bytes())]), "gpt-5")
    first, second = [
        c.kwargs["messages"]
        for c in openai_client.chat.completions.create.call_args_list
    ]
    content = first[1]["content"]
    assert first[0] == {"role": "system", "content": "sys"}
    assert content[0]["type"] == "text"
    text = content[0]["text"]
    assert text.startswith(
        "--- BEGIN PDF draft.pdf (text extracted from the PDF) ---\n"
    )
    assert "WarmStart-KD distills a teacher." in text
    assert text.endswith("--- END PDF draft.pdf ---")
    assert content[1] == {"type": "text", "text": "Refine it."}
    assert "WarmStart-KD" in second[0]["content"][0]["text"]
    assert "<pdf bytes>" in second[0]["content"][0]["text"]


def test_refinement_runs_on_the_openai_backend(openai_client, tmp_path, monkeypatch):
    """The refinement call (PDF + text) now reaches OpenAI instead of failing."""
    import methods.agents.content_refinement_agent as cra

    monkeypatch.setattr(cra, "load_paper", lambda *a, **k: "text")
    pdf = tmp_path / "d.pdf"
    pdf.write_bytes(b"%PDF")
    monkeypatch.setattr(
        "utils.pdf_utils.load_paper", lambda path, min_size=100: "EXTRACTED DRAFT"
    )
    llm.generate(LLMRequest(parts=[Part.pdf(str(pdf)), Part.text_part("go")]), "gpt-5")
    sent = openai_client.chat.completions.create.call_args.kwargs["messages"][0]
    assert "EXTRACTED DRAFT" in sent["content"][0]["text"]


# --- image generation: every entry point is opt-in --------------------------------


@needs_pdflatex
def test_defaults_draw_diagrams_from_code(tmp_path, env, fake_latex):
    """No config file and the default (Gemini-heuristic) setup: no image model
    is used implicitly; the diagram is drawn from code instead."""
    cfg.activate(cfg.OrchestraConfig())  # the built-in defaults
    backend = FakeBackend(Script(), images=lambda r, m: pytest.fail("no images"))
    llm.register_backend("fake", backend)  # env routes every role to it
    base = _base_dir(tmp_path)
    assert _write(base, use_plotting=True)
    assert not [c for c in backend.calls if c.kind == "image"]
    inputs = _state(base)["stages"]["plotting"]["inputs"]
    assert inputs["image_model"] is None
    assert inputs["diagram_renderer"] == cfg.DEFAULT_DIAGRAM_RENDERER


def test_library_callers_default_to_no_images(monkeypatch):
    import inspect

    from methods.agents import plotting_agent
    from methods.paper_writer_with_plotting import run_batch_writeup, write_single_paper
    from methods.pipeline import PaperConfig, resolve_models

    cfg.activate(cfg.OrchestraConfig())
    for fn in (write_single_paper, run_batch_writeup):
        assert inspect.signature(fn).parameters["image_model_name"].default is None
    assert plotting_agent.PlottingAgent().image_model_name is False
    assert plotting_agent.resolve_image_model(None) is False
    resolved = resolve_models(
        PaperConfig("b", "t", use_plotting=True), cfg.OrchestraConfig()
    )
    assert resolved.image_model_name is False


def test_explicit_image_model_argument_turns_images_on():
    from methods.agents import plotting_agent
    from methods.pipeline import PaperConfig, resolve_models

    cfg.activate(cfg.OrchestraConfig())
    agent = plotting_agent.PlottingAgent(image_model_name="my-image-model")
    assert agent.image_model_name == "my-image-model"
    resolved = resolve_models(
        PaperConfig("b", "t", use_plotting=True, image_model_name="my-image-model"),
        cfg.OrchestraConfig(),
    )
    assert resolved.image_model_name == "my-image-model"
    # The [image] backend, when configured, applies to an explicit model name.
    configured = cfg.OrchestraConfig(image=cfg.Setting("other", "gemini"))
    resolved = resolve_models(
        PaperConfig("b", "t", use_plotting=True, image_model_name="mine"), configured
    )
    assert resolved.image_model_name == "mine"
    assert resolved.image_model_name.backend == "gemini"


def test_paper_banana_default_does_not_generate_images(fake):
    from utils.paper_banana_utils import generate_figure_visuals

    backend = fake(
        [ANSWERS["diagram_code"]],
        images=["SHOULD-NOT-BE-USED"],
    )
    cfg.activate(cfg.OrchestraConfig(diagram_renderer="matplotlib"))
    image = generate_figure_visuals("diagram", "boxes and arrows")
    assert image and base64.b64decode(image)[:2] == b"\xff\xd8"  # JPEG
    assert [c.kind for c in backend.calls] == ["text"]


def test_resume_of_a_run_with_implicit_images_turns_them_off(
    tmp_path, env, fake_latex, capsys
):
    """A run recorded with an image model, resumed without image generation
    configured (as a run started under the old implicit default would be):
    no new images, a notice, and the plotting stage reruns."""
    images = cfg.OrchestraConfig(
        image=cfg.Setting("img-model", "fake"), source="f.toml"
    )
    stages = _run_with(tmp_path, images, use_plotting=True)
    assert stages["plotting"]["attempts"] == 1

    # No image model configured (the renderer is set only so that this test
    # does not need pdflatex).
    cfg.activate(cfg.OrchestraConfig(diagram_renderer="matplotlib"))
    backend = FakeBackend(Script(), images=lambda r, m: pytest.fail("no images"))
    llm.register_backend("fake", backend)
    base = _base_dir(tmp_path)
    capsys.readouterr()
    assert _write(base, use_plotting=True)
    out = capsys.readouterr().out
    assert "NOTICE: this run used image generation (img-model)" in out
    assert "drawn from code (matplotlib)" in out
    assert not [c for c in backend.calls if c.kind == "image"]
    state = _state(base)
    assert state["stages"]["plotting"]["attempts"] == 2
    assert state["stages"]["outline"]["attempts"] == 1
    assert "image" not in state["models"]
    results = json.load(open(os.path.join(base, "plotting_results.json")))
    assert [r["renderer"] for r in results] == ["matplotlib", "matplotlib"]


def test_recorded_default_config_has_no_image_model():
    """The CLI reuses a recorded default configuration on resume; that
    configuration carries no image model, so images stay off."""
    recorded = cfg.OrchestraConfig().to_dict()
    assert recorded["image"] is None
    resumed = cfg.OrchestraConfig.from_dict(recorded)
    assert resumed.image_spec() is None
