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

"""Resumable runs: the stage manifest, call-cache replay, restarts and the
usage-limit stop, exercised end to end with the fake backend.

Most tests replace LaTeX compilation with a deterministic stand-in so they
run anywhere; the tests marked ``needs_pdflatex`` use the real toolchain.
"""

import base64
import hashlib
import json
import os
import shutil
import sys
import time
from collections import Counter

import pytest

from tests.conftest import RAW_MATERIALS, TEMPLATE_DIR
from utils import llm
from utils.llm.backends.fake_backend import FakeBackend

needs_pdflatex = pytest.mark.skipif(
    shutil.which("pdflatex") is None or shutil.which("bibtex") is None,
    reason="needs pdflatex and bibtex",
)

PAPER_TEX = r"""\documentclass{article}
\begin{document}
WarmStart-KD draft %s \cite{Touvron2021TrainingDataefficient}.
\bibliographystyle{plain}
\bibliography{references}
\end{document}
"""

REVIEW = (
    "THOUGHT: ok\nREVIEW JSON:\n```json\n"
    '{"Summary": "s", "Originality": 3, "Quality": 3, "Clarity": 3, '
    '"Significance": 3, "Soundness": 3, "Presentation": 3, "Contribution": 3, '
    '"Overall": 5, "Confidence": 4, "Decision": "Accept"}\n```'
)

OUTLINE = {
    "intro_related_work_plan": {
        "introduction_strategy": {
            "search_directions": ["distillation for small vision transformers"],
            "problem_gap_hypothesis": "gap",
        },
        "related_work_strategy": {
            "subsections": [
                {
                    "subsection_title": "KD",
                    "limitation_search_queries": ["teacher-free KD"],
                }
            ]
        },
    },
    "section_plan": [],
    "plotting_plan": [
        {
            "figure_id": "Fig Acc",
            "title": "Accuracy",
            "plot_type": "plot",
            "data_source": "experimental_log.md",
            "objective": "compare",
            "aspect_ratio": "4:3",
        },
        {
            "figure_id": "Fig Method",
            "title": "Method",
            "plot_type": "diagram",
            "data_source": "idea.md",
            "objective": "explain",
            "aspect_ratio": "16:9",
        },
    ],
}

PNG_B64 = base64.b64encode(
    open(os.path.join(RAW_MATERIALS, "figures", "accuracy_vs_epochs.png"), "rb").read()
).decode()


class Crash(BaseException):
    """Stands in for the process being killed (agents only catch Exception)."""


def classify(req) -> str:
    import utils.paper_banana_utils as pb
    from methods.prompts.section_writing_agent import section_writing_agent_prompt

    first = req.parts[0].text or "" if req.parts[0].kind == "text" else ""
    system = req.system or ""
    if req.web_search:
        return "discovery"
    if system.startswith("You are a senior AI researcher drafting a paper"):
        return "outline"
    if first == "Generate the LaTeX for Introduction and Related Work sections.":
        return "lit_writer"
    if system.startswith(section_writing_agent_prompt[:200]):
        return "section"
    if "You are a reviewer" in system:
        return "review"
    if "area chair" in system:
        return "meta_review"
    if req.parts[0].kind == "pdf":
        return "refine"
    if system.startswith("Role: Layout reviewer"):
        return "format_review"
    if system.startswith("Role: LaTeX formatting expert"):
        return "format_fix"
    if system.startswith("Role: LaTeX expert"):
        return "latex_repair"
    plot_labels = {
        pb.PLOT_PLANNER_AGENT_SYSTEM_PROMPT: "plan",
        pb.DIAGRAM_PLANNER_AGENT_SYSTEM_PROMPT: "plan",
        pb.PLOT_STYLIST_AGENT_SYSTEM_PROMPT: "style",
        pb.DIAGRAM_STYLIST_AGENT_SYSTEM_PROMPT: "style",
        pb.PLOT_VISUALIZER_AGENT_SYSTEM_PROMPT: "plot_code",
        pb.PLOT_CRITIC_AGENT_SYSTEM_PROMPT: "critic",
        pb.DIAGRAM_CRITIC_AGENT_SYSTEM_PROMPT: "critic",
        pb.DIAGRAM_CODE_PLANNER_AGENT_SYSTEM_PROMPT: "plan",
        pb.DIAGRAM_CODE_STYLIST_AGENT_SYSTEM_PROMPT: "style",
    }
    from utils.diagram_renderers import get_renderer

    plot_labels[get_renderer("matplotlib").system_prompt] = "diagram_code"
    plot_labels[get_renderer("tikz").system_prompt] = "tikz_code"
    # Figure prompts send their role prompt as the system text.
    for key in (first, system):
        if key in plot_labels:
            return plot_labels[key]
    if "Please provide the final caption" in first:
        return "caption"
    raise AssertionError(f"unclassified request: {first[:100]!r}")


ANSWERS = {
    "outline": "```json\n" + json.dumps(OUTLINE) + "\n```",
    "discovery": '```json\n{"section_name": "s", "candidates": [{"title": '
    '"Training data-efficient image transformers", "year": 2021, "reason": "r"}]}\n```',
    "lit_writer": "```latex\n\\section{Introduction} Intro.\n```",
    "section": "```latex\n" + PAPER_TEX % "v0" + "```",
    "review": REVIEW,
    "meta_review": REVIEW,
    "refine": '```json\n{"plan": "x"}\n```\n```latex\n' + PAPER_TEX % "refined" + "```",
    "format_review": '```json\n{"figure_and_tables": {}, "other_issues": []}\n```',
    "plan": "planned description",
    "style": "styled description",
    "plot_code": "```python\nimport matplotlib.pyplot as plt\nplt.plot([1, 2, 3], [3, 1, 2])\n```",
    "critic": '{"critic_suggestions": "No changes needed.", '
    '"revised_description": "No changes needed."}',
    "caption": "A caption.",
    "diagram_code": "```python\nimport matplotlib.pyplot as plt\n"
    "fig, ax = plt.subplots(figsize=(6, 3))\n"
    "ax.add_patch(plt.Rectangle((0.1, 0.3), 0.3, 0.4, fill=False))\n"
    "ax.text(0.25, 0.5, 'Student', ha='center')\nax.axis('off')\n```",
    "tikz_code": "```latex\n\\documentclass[tikz,border=6pt]{standalone}\n"
    "\\begin{document}\\begin{tikzpicture}\\node[draw] {Student};"
    "\\end{tikzpicture}\\end{document}\n```",
}


class Script:
    """Answers every pipeline request; optionally fails one chosen call."""

    def __init__(self, fail_on=None, nth=1, error=None):
        self.fail_on, self.nth = fail_on, nth
        self.error = error if error is not None else Crash("simulated kill")
        self.seen = Counter()
        self.answered = Counter()
        self.failed = False

    def __call__(self, req, model):
        label = classify(req)
        self.seen[label] += 1
        if not self.failed and label == self.fail_on and self.seen[label] == self.nth:
            self.failed = True
            return self.error  # FakeBackend raises it
        self.answered[label] += 1
        return ANSWERS[label]


def _fake_compile(cwd, pdf_file, texfile_name="template", timeout=30):
    tex = open(os.path.join(cwd, f"{texfile_name}.tex"), "rb").read()
    with open(pdf_file, "wb") as f:
        f.write(b"%PDF-1.4 fake " + hashlib.sha256(tex).hexdigest().encode())


def _fake_grid(pdf_path, output_dir, scale=2.0):
    os.makedirs(output_dir, exist_ok=True)
    dst = os.path.join(output_dir, "grid_1.png")
    with open(dst, "wb") as f:
        f.write(base64.b64decode(PNG_B64) + open(pdf_path, "rb").read())
    return [dst]


@pytest.fixture
def env(monkeypatch, tmp_path):
    """Common patches: no sleeping, Semantic Scholar stubbed, cache on."""
    import methods.agents.literature_review_agent as lit
    from utils.scholar_utils import S2Lookup
    import utils.paper_banana_utils as pb

    monkeypatch.setattr(time, "sleep", lambda s: None)
    s2_calls = []

    def s2(title, year, cutoff):
        s2_calls.append(title)
        return {
            "title": title,
            "year": 2021,
            "abstract": "An abstract.",
            "authors": [{"name": "Hugo Touvron"}],
            "venue": "ICML",
            "citationCount": 100,
            "publicationDate": "2021-05-01",
            "journal": None,
        }

    from tests.conftest import install_sources

    install_sources(monkeypatch, lambda *a: S2Lookup(s2(*a), "found"))
    monkeypatch.setattr(pb, "PB_DIR", str(tmp_path / "no_paperbanana"))
    monkeypatch.setenv(llm.CACHE_DIR_ENV_VAR, str(tmp_path / "out" / ".llm_cache"))
    monkeypatch.setenv(llm.BACKEND_ENV_VAR, "fake")
    # Diagrams are drawn by the fake backend's image generation.
    from utils.config import OrchestraConfig, Setting, activate

    activate(OrchestraConfig(image=Setting("img-model", "fake"), image_explicit=True))
    yield {"s2_calls": s2_calls}
    llm.unregister_backend("fake")


@pytest.fixture
def fake_latex(monkeypatch):
    import methods.agents.content_refinement_agent as cra

    monkeypatch.setattr(cra, "compile_latex", _fake_compile)
    monkeypatch.setattr(cra, "pdf_to_grid_images", _fake_grid)
    monkeypatch.setattr(
        cra,
        "load_paper",
        lambda pdf_path, **kw: "TEXT " + open(pdf_path, "rb").read().decode(),
    )


def _install(script):
    backend = FakeBackend(script, images=lambda req, model: PNG_B64)
    llm.register_backend("fake", backend)
    return backend


def _base_dir(tmp_path):
    base = tmp_path / "out"
    if not (base / "raw_materials").exists():
        shutil.copytree(RAW_MATERIALS, base / "raw_materials")
    return str(base)


def _write(base_dir, use_plotting, **overrides):
    if use_plotting:
        from methods.paper_writer_with_plotting import write_single_paper
    else:
        from methods.paper_writer import write_single_paper
    kwargs = dict(
        base_dir=base_dir,
        latex_template_dir=TEMPLATE_DIR,
        idea_filename="idea_sparse.md",
        research_cutoff="2024-11",
    )
    kwargs.update(overrides)
    return write_single_paper(**kwargs)


def _state(base_dir):
    return json.load(open(os.path.join(base_dir, "run_state.json")))


def _snapshot_done_outputs(base_dir):
    snap = {}
    for stage in _state(base_dir)["stages"].values():
        if stage.get("status") == "done":
            for rel in stage["outputs"]:
                p = os.path.join(base_dir, rel)
                snap[rel] = (os.stat(p).st_mtime_ns, open(p, "rb").read())
    return snap


def _reference_counts(tmp_path_factory, use_plotting, monkeypatch):
    """Calls an uninterrupted run makes, per request label."""
    ref_dir = tmp_path_factory.mktemp("ref")
    shutil.copytree(RAW_MATERIALS, ref_dir / "raw_materials")
    monkeypatch.setenv(llm.CACHE_DIR_ENV_VAR, str(ref_dir / ".llm_cache"))
    script = Script()
    _install(script)
    assert _write(str(ref_dir), use_plotting)
    return script.answered


@pytest.fixture
def reference(tmp_path_factory, monkeypatch, env, fake_latex):
    cache = {}

    def get(use_plotting):
        if use_plotting not in cache:
            saved = os.environ[llm.CACHE_DIR_ENV_VAR]
            cache[use_plotting] = _reference_counts(
                tmp_path_factory, use_plotting, monkeypatch
            )
            monkeypatch.setenv(llm.CACHE_DIR_ENV_VAR, saved)
        return cache[use_plotting]

    return get


# --- an uninterrupted run ------------------------------------------------------


def test_full_run_writes_manifest(tmp_path, env, fake_latex):
    script = Script()
    _install(script)
    base = _base_dir(tmp_path)
    assert _write(base, use_plotting=False)

    state = _state(base)
    assert state["status"] == "done"
    assert list(state["stages"]) == [
        "outline",
        "literature",
        "section_writing",
        "refinement",
        "compile",
    ]
    for name, stage in state["stages"].items():
        assert stage["status"] == "done", name
        assert len(stage["input_hash"]) == 64
        assert stage["outputs"] and all(stage["outputs"].values())
    assert state["stages"]["outline"]["inputs"]["model"] == "gemini-3.1-pro-preview"
    assert state["stages"]["outline"]["inputs"]["backend"] == "fake"
    assert os.path.exists(os.path.join(base, "final_paper.pdf"))
    assert json.load(open(os.path.join(base, "outline.json")))[
        "intro_related_work_plan"
    ]["introduction_strategy"]["citation_candidates"] == [
        "Touvron2021TrainingDataefficient"
    ]
    assert os.path.exists(os.path.join(base, "time_breakdown.json"))
    # The review ensemble sends identical requests: all of them reached the
    # model (no collapsing): 2 peer reviews (initial draft and the one
    # default refinement iteration) x (3 + 1 meta).
    assert script.answered["review"] == 6 and script.answered["meta_review"] == 2

    # Running again changes nothing and calls nothing.
    llm.unregister_backend("fake")
    again = Script()
    _install(again)
    before = _snapshot_done_outputs(base)
    assert _write(base, use_plotting=False)
    assert sum(again.seen.values()) == 0
    assert _snapshot_done_outputs(base) == before


# --- interrupt at each stage boundary, then resume -------------------------------

CRASH_POINTS = [
    # (use_plotting, label of the call that "kills" the run, nth such call)
    (False, "outline", 1),
    (False, "discovery", 1),  # outline done
    (False, "lit_writer", 1),  # inside literature, after discovery
    (False, "section", 1),  # literature done
    (False, "review", 1),  # section writing done
    (False, "review", 4),  # inside refinement: rewrite done, reviewing it
    (False, "format_review", 1),  # end of refinement
    (True, "plan", 1),  # plotting starts (literature runs alongside)
    (True, "critic", 2),  # inside plotting
    (True, "section", 1),  # literature and plotting done
]


@pytest.mark.parametrize("use_plotting, label, nth", CRASH_POINTS)
def test_resume_after_crash_repeats_no_model_call(
    tmp_path, env, fake_latex, reference, use_plotting, label, nth
):
    ref = reference(use_plotting)
    base = _base_dir(tmp_path)

    first = Script(fail_on=label, nth=nth)
    _install(first)
    with pytest.raises(Crash):
        _write(base, use_plotting)
    done_before = _snapshot_done_outputs(base)
    assert "compile" not in [
        n for n, s in _state(base)["stages"].items() if s["status"] == "done"
    ]

    second = Script()
    _install(second)
    assert _write(base, use_plotting)
    assert first.answered + second.answered == ref, (first.answered, second.answered)
    # Nothing answered in the first run was asked again.
    assert sum(second.answered.values()) == sum(ref.values()) - sum(
        first.answered.values()
    )
    # Completed stages were not rewritten.
    after = _snapshot_done_outputs(base)
    for rel, snap in done_before.items():
        assert after[rel] == snap, rel
    assert os.path.exists(os.path.join(base, "final_paper.pdf"))


def test_resume_after_crash_in_compile(
    tmp_path, env, fake_latex, reference, monkeypatch
):
    import methods.pipeline as pipeline

    ref = reference(False)
    base = _base_dir(tmp_path)
    original = pipeline.PaperPipeline.run_compile

    def crash(self):
        raise Crash("killed while copying")

    monkeypatch.setattr(pipeline.PaperPipeline, "run_compile", crash)
    first = Script()
    _install(first)
    with pytest.raises(Crash):
        _write(base, False)
    assert _state(base)["stages"]["compile"]["status"] == "interrupted"
    assert first.answered == ref

    monkeypatch.setattr(pipeline.PaperPipeline, "run_compile", original)
    before = _snapshot_done_outputs(base)
    second = Script()
    _install(second)
    assert _write(base, False)
    assert sum(second.seen.values()) == 0
    after = _snapshot_done_outputs(base)
    assert all(after[rel] == snap for rel, snap in before.items())


# --- invalidation ------------------------------------------------------------------


def _complete_run(tmp_path, use_plotting=False):
    base = _base_dir(tmp_path)
    _install(Script())
    assert _write(base, use_plotting)
    return base


def test_model_change_reruns_only_affected_stages(tmp_path, env, fake_latex):
    base = _complete_run(tmp_path)
    before = _snapshot_done_outputs(base)
    second = Script()
    backend = _install(second)
    assert _write(base, False, reflection_model_name="another-model")
    # Only refinement (and compile after it) ran; every call is new because
    # the model is part of the cache key.
    assert set(second.answered) == {"review", "meta_review", "refine", "format_review"}
    assert {c.model for c in backend.calls} == {"another-model"}
    after = _snapshot_done_outputs(base)
    assert after["outline_v0.json"] == before["outline_v0.json"]
    assert (
        after["latex_writeup/raw_draft_paper.tex"]
        == before["latex_writeup/raw_draft_paper.tex"]
    )
    assert _state(base)["stages"]["refinement"]["inputs"]["model"] == "another-model"


def test_prompt_change_reruns_stage_and_later_ones(
    tmp_path, env, fake_latex, monkeypatch
):
    import methods.agents.section_writing_agent as swa
    import methods.pipeline as pipeline

    base = _complete_run(tmp_path)
    # Simulate editing the section-writing prompt: its source text feeds the
    # stage hash, and the new text changes the request (so the cache misses).
    prompt_file = tmp_path / "section_prompt.py"
    prompt_file.write_text("edited prompt")
    monkeypatch.setitem(
        pipeline.STAGE_SOURCES,
        "section_writing",
        pipeline.STAGE_SOURCES["section_writing"] + [str(prompt_file)],
    )
    monkeypatch.setattr(
        swa,
        "section_writing_agent_prompt",
        swa.section_writing_agent_prompt + " Be brief.",
    )
    second = Script()
    _install(second)
    assert _write(base, False)
    assert second.answered["outline"] == 0 and second.answered["discovery"] == 0
    assert second.answered["section"] == 1  # new prompt: a real call
    # Later stages reran, but their requests did not change: cache hits.
    assert second.answered["review"] == 0
    stages = _state(base)["stages"]
    assert stages["section_writing"]["attempts"] == 2
    assert stages["outline"]["attempts"] == 1


def test_input_file_change_reruns_everything(tmp_path, env, fake_latex):
    base = _complete_run(tmp_path)
    with open(os.path.join(base, "raw_materials", "idea_sparse.md"), "a") as f:
        f.write("\nOne more idea.\n")
    second = Script()
    _install(second)
    assert _write(base, False)
    assert second.answered["outline"] == 1
    assert all(s["attempts"] == 2 for s in _state(base)["stages"].values())


def test_edited_output_is_detected(tmp_path, env, fake_latex):
    base = _complete_run(tmp_path)
    with open(os.path.join(base, "latex_writeup", "raw_draft_paper.tex"), "a") as f:
        f.write("% hand edit\n")
    _install(Script())
    assert _write(base, False)
    stages = _state(base)["stages"]
    assert stages["literature"]["attempts"] == 1
    assert stages["section_writing"]["attempts"] == 2


def test_output_dir_without_manifest_starts_fresh(tmp_path, env, fake_latex):
    base = _base_dir(tmp_path)
    os.makedirs(os.path.join(base, "latex_writeup"))
    stale = os.path.join(base, "latex_writeup", "stale.txt")
    open(stale, "w").write("old run")
    _install(Script())
    assert _write(base, False)
    assert not os.path.exists(stale)


# --- per-stage retries -------------------------------------------------------------


def test_failed_stage_is_retried_alone(tmp_path, env, fake_latex, monkeypatch):
    import methods.pipeline as pipeline

    calls = {"n": 0}
    original = pipeline.PaperPipeline.run_section_writing

    def flaky(self):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("transient")
        return original(self)

    monkeypatch.setattr(pipeline.PaperPipeline, "run_section_writing", flaky)
    script = Script()
    _install(script)
    base = _base_dir(tmp_path)
    assert _write(base, False)
    stages = _state(base)["stages"]
    assert stages["section_writing"]["attempts"] == 2
    assert stages["outline"]["attempts"] == 1
    assert script.answered["outline"] == 1


def test_stage_failing_every_attempt_fails_the_run(
    tmp_path, env, fake_latex, monkeypatch
):
    import methods.pipeline as pipeline

    def broken(self):
        raise RuntimeError("always")

    monkeypatch.setattr(pipeline.PaperPipeline, "run_section_writing", broken)
    _install(Script())
    base = _base_dir(tmp_path)
    assert _write(base, False) is False
    state = _state(base)
    assert state["status"] == "failed"
    assert state["stages"]["section_writing"]["status"] == "failed"
    assert state["stages"]["section_writing"]["attempts"] == pipeline.MAX_STAGE_ATTEMPTS
    assert "refinement" not in state["stages"]


# --- usage limits --------------------------------------------------------------------


@pytest.mark.parametrize("label", ["discovery", "review", "plan"])
def test_usage_limit_interrupts_the_stage(tmp_path, env, fake_latex, reference, label):
    use_plotting = label == "plan"
    ref = reference(use_plotting)
    base = _base_dir(tmp_path)
    first = Script(fail_on=label, error=llm.UsageLimitError("5-hour limit reached"))
    backend = _install(first)
    assert _write(base, use_plotting) is False
    state = _state(base)
    assert state["status"] == "interrupted"
    stage = {"discovery": "literature", "review": "refinement", "plan": "plotting"}[
        label
    ]
    assert state["stages"][stage]["status"] == "interrupted"
    assert state["stages"][stage]["attempts"] == 1  # not retried
    assert "Usage limit" in state["stages"][stage]["error"]
    # After the limit, no further call reached the backend.
    assert len(backend.calls) == sum(first.seen.values())
    assert sum(first.seen.values()) == sum(first.answered.values()) + 1

    second = Script()
    _install(second)
    assert _write(base, use_plotting)
    assert first.answered + second.answered == ref


# --- the CLI -------------------------------------------------------------------------


def _cli(monkeypatch, capsys, base, *extra):
    import paper_writing_cli

    argv = [
        "paper_writing_cli.py",
        "--raw_materials_dir",
        RAW_MATERIALS,
        "--latex_template_dir",
        TEMPLATE_DIR,
        "--output_dir",
        base,
        "--backend",
        "fake",
        *extra,
    ]
    monkeypatch.setattr(sys, "argv", argv)
    code = 0
    try:
        paper_writing_cli.main()
    except SystemExit as e:
        code = e.code
    return code, capsys.readouterr()


def test_cli_usage_limit_exits_with_resume_command(
    tmp_path, env, fake_latex, reference, monkeypatch, capsys
):
    ref = reference(False)
    base = str(tmp_path / "cli_out")
    first = Script(fail_on="refine", error=llm.UsageLimitError("quota"))
    _install(first)
    code, out = _cli(monkeypatch, capsys, base, "--research_cutoff", "2024-11")
    assert code == 3
    assert "usage limit" in out.err
    assert "--output_dir " + base in out.err
    assert "--research_cutoff 2024-11" in out.err
    assert os.environ[llm.CACHE_DIR_ENV_VAR] == os.path.join(base, ".llm_cache")

    second = Script()
    _install(second)
    code, out = _cli(monkeypatch, capsys, base, "--research_cutoff", "2024-11")
    assert code == 0
    assert "Resuming the run" in out.out
    assert first.answered + second.answered == ref
    assert os.path.exists(os.path.join(base, "final_paper.pdf"))


def test_cli_resume_keeps_raw_materials_and_cutoff(
    tmp_path, env, fake_latex, monkeypatch, capsys
):
    base = str(tmp_path / "cli_out")
    _install(Script())
    assert _cli(monkeypatch, capsys, base)[0] == 0
    copied = os.path.join(base, "raw_materials", "idea_sparse.md")
    mtime = os.stat(copied).st_mtime_ns
    cutoff = _state(base)["config"]["research_cutoff"]

    second = Script()
    _install(second)
    assert _cli(monkeypatch, capsys, base)[0] == 0
    assert os.stat(copied).st_mtime_ns == mtime
    assert _state(base)["config"]["research_cutoff"] == cutoff
    assert sum(second.seen.values()) == 0


def test_cli_restart_clears_state_and_cache(
    tmp_path, env, fake_latex, reference, monkeypatch, capsys
):
    ref = reference(False)
    base = str(tmp_path / "cli_out")
    _install(Script())
    assert _cli(monkeypatch, capsys, base, "--research_cutoff", "2024-11")[0] == 0

    second = Script()
    _install(second)
    assert (
        _cli(monkeypatch, capsys, base, "--research_cutoff", "2024-11", "--restart")[0]
        == 0
    )
    assert second.answered == ref  # everything asked again
    assert all(s["attempts"] == 1 for s in _state(base)["stages"].values())


def test_cli_restart_from_stage(tmp_path, env, fake_latex, monkeypatch, capsys):
    base = str(tmp_path / "cli_out")
    first = Script()
    _install(first)
    assert _cli(monkeypatch, capsys, base, "--research_cutoff", "2024-11")[0] == 0
    before = _snapshot_done_outputs(base)

    second = Script()
    _install(second)
    code, _ = _cli(
        monkeypatch,
        capsys,
        base,
        "--research_cutoff",
        "2024-11",
        "--restart-from",
        "refinement",
    )
    assert code == 0
    # Only refinement's calls were made again, with fresh (uncached) calls.
    assert set(second.answered) == {"review", "meta_review", "refine", "format_review"}
    assert second.answered == Counter(
        {k: v for k, v in first.answered.items() if k in second.answered}
    )
    after = _snapshot_done_outputs(base)
    for rel in ("outline_v0.json", "latex_writeup/raw_draft_paper.tex"):
        assert after[rel] == before[rel]
    stages = _state(base)["stages"]
    assert stages["section_writing"]["attempts"] == 1
    assert stages["refinement"]["attempts"] == 1  # reset, then run once


def test_cli_restart_from_plotting_needs_plotting(tmp_path, env, monkeypatch, capsys):
    code, out = _cli(
        monkeypatch, capsys, str(tmp_path / "x"), "--restart-from", "plotting"
    )
    assert code == 1 and "--use_plotting" in out.err


def test_resume_command_rebuilds_arguments():
    import paper_writing_cli as cli

    cmd = cli._resume_command(
        [
            "paper_writing_cli.py",
            "--raw_materials_dir",
            "raw dir",
            "--restart-from",
            "outline",
            "--restart",
        ],
        "./paper_output_1",
    )
    assert cmd.endswith(
        "paper_writing_cli.py --raw_materials_dir 'raw dir' --output_dir ./paper_output_1"
    )
    assert cli._resume_command(["/bin/paper-orchestra", "--output_dir=o"], "o") == (
        "/bin/paper-orchestra --output_dir=o"
    )


# --- with the real LaTeX toolchain -------------------------------------------------


@needs_pdflatex
def test_real_latex_resume_replays_refinement_from_cache(tmp_path, env, monkeypatch):
    """With pdfTeX timestamps pinned per run, the recompiled draft PDF is
    byte-identical on resume, so the refinement calls that carry it hit the
    cache."""
    base = _base_dir(tmp_path)
    first = Script(fail_on="refine", nth=2)
    _install(first)
    with pytest.raises(Crash):
        _write(base, False, max_reflections=2)

    second = Script()
    _install(second)
    assert _write(base, False, max_reflections=2)
    total = first.answered + second.answered
    # Same number of calls as one uninterrupted run would make with real
    # LaTeX: compare with a reference run using the real toolchain.
    ref_dir = tmp_path / "ref"
    shutil.copytree(RAW_MATERIALS, ref_dir / "raw_materials")
    monkeypatch.setenv(llm.CACHE_DIR_ENV_VAR, str(ref_dir / ".llm_cache"))
    monkeypatch.delenv("SOURCE_DATE_EPOCH")
    monkeypatch.delenv("_PAPER_ORCHESTRA_SET_SOURCE_DATE_EPOCH")
    ref_script = Script()
    _install(ref_script)
    assert _write(str(ref_dir), False, max_reflections=2)
    assert total == ref_script.answered
    with open(os.path.join(base, "final_paper.pdf"), "rb") as f:
        assert f.read(5) == b"%PDF-"
