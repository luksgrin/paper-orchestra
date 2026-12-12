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

"""Each migrated agent run end to end against the fake backend.

The tests assert the requests the agents send (parts, model, system,
temperature, web_search) and that their output files are written.
"""

import base64
import json
import os
import shutil
import time

import pytest

from tests.conftest import FIGURE_PNG, RAW_MATERIALS, TEMPLATE_DIR
from utils import llm

IDEA = os.path.join(RAW_MATERIALS, "idea_sparse.md")
LOG = os.path.join(RAW_MATERIALS, "experimental_log.md")
FIG_INFO = os.path.join(RAW_MATERIALS, "figures", "info.json")
TEMPLATE = os.path.join(TEMPLATE_DIR, "template.tex")
GUIDELINES = os.path.join(TEMPLATE_DIR, "guidelines.md")


def _text(part):
    assert part.kind == "text"
    return part.text


def _first_text(request):
    return request.parts[0].text or ""


# --- outline --------------------------------------------------------------


def test_outline_agent(fake, tmp_path):
    from methods.agents.outline_agent import OutlineAgent
    from methods.prompts.outline_agent import outline_agent_system_prompt

    backend = fake(['```json\n{"plotting_plan": [], "section_plan": []}\n```'])
    out = tmp_path / "outline.json"
    result = OutlineAgent(
        model_name="gemini-3.1-pro-preview", cutoff_date="2024-11"
    ).run(IDEA, LOG, TEMPLATE, GUIDELINES, output_filepath=str(out))

    assert result == {"plotting_plan": [], "section_plan": []}
    assert json.loads(out.read_text()) == result
    (call,) = backend.calls
    req = call.request
    assert call.model == "gemini-3.1-pro-preview"
    # Role and rules in the system text; the inputs as labelled sections.
    assert [p.kind for p in req.parts] == ["text"]
    assert req.system == outline_agent_system_prompt.format(cutoff_date="2024-11")
    user = _text(req.parts[0])
    for label, path in [
        ("idea.md", IDEA),
        ("experimental_log.md", LOG),
        ("template.tex", TEMPLATE),
        ("conference_guidelines.md", GUIDELINES),
    ]:
        assert f"=== {label} ===\n" + open(path).read() in user
    assert user.index("=== idea.md ===") < user.index("=== conference_guidelines.md")
    assert req.temperature is None and not req.web_search
    assert req.parser is None  # backend's default JSON parser


# --- section writing ------------------------------------------------------


def test_section_writing_agent(fake, tmp_path):
    from methods.agents.section_writing_agent import SectionWritingAgent
    from methods.prompts.section_writing_agent import section_writing_agent_prompt

    outline = tmp_path / "outline.json"
    outline.write_text(json.dumps({"section_plan": []}))
    citation_map = tmp_path / "citation_map.json"
    citation_map.write_text(
        json.dumps({"Doe2021X": {"title": "T", "authors": ["A"], "year": 2021}})
    )
    backend = fake(["Here you go:\n```latex\n\\documentclass{article}\nBODY\n```"])
    out = tmp_path / "paper.tex"
    agent = SectionWritingAgent(
        outline_path=str(outline),
        template_path=TEMPLATE,
        idea_path=IDEA,
        experimental_log_path=LOG,
        citation_map_path=str(citation_map),
        figures_info_path=FIG_INFO,
        guidelines_path=GUIDELINES,
        model_name="gpt-5",
    )
    latex = agent.run(str(out))

    assert latex == "\\documentclass{article}\nBODY"
    assert out.read_text() == latex
    (call,) = backend.calls
    req = call.request
    assert call.model == "gpt-5"
    assert [p.kind for p in req.parts] == ["text", "image"]
    assert "=== citation_map.json ===" in _text(req.parts[0])
    assert "=== TEMPLATE PACKAGES AND MACROS ===" in _text(req.parts[0])
    assert "Doe2021X" in _text(req.parts[0])
    assert req.parts[1].path == os.path.join(
        os.path.dirname(FIG_INFO), "accuracy_vs_epochs.png"
    )
    assert req.parts[1].mime_type is None  # each backend derives it
    assert req.system == section_writing_agent_prompt
    assert req.temperature == 0.7
    assert req.parser is llm.parse_gemini_latex_results
    assert not req.web_search


# --- content refinement ---------------------------------------------------


def _doc(body):
    return "\\documentclass{article}\n\\begin{document}\n" + body + "\n\\end{document}"


DRAFT = _doc("DRAFT TEX")
REFINED = _doc("REFINED TEX")
FORMATTED = _doc("FORMATTED TEX")

REVIEW_JSON = (
    "THOUGHT: fine\nREVIEW JSON:\n```json\n"
    '{{"Summary": "s", "Originality": 3, "Quality": 3, "Clarity": 3, '
    '"Significance": 3, "Soundness": 3, "Presentation": 3, "Contribution": 3, '
    '"Overall": {overall}, "Confidence": 4, "Decision": "Accept"}}\n```'
)


@pytest.fixture
def refinement_env(monkeypatch):
    import methods.agents.content_refinement_agent as cra

    def compile_latex(cwd, pdf_file, texfile_name="template", timeout=30):
        with open(pdf_file, "wb") as f:
            f.write(b"%PDF-1.4 " + texfile_name.encode())

    def pdf_to_grid_images(pdf_path, output_dir, scale=2.0):
        os.makedirs(output_dir, exist_ok=True)
        dst = os.path.join(output_dir, "grid_1.png")
        shutil.copy(FIGURE_PNG, dst)
        return [dst]

    monkeypatch.setattr(cra, "compile_latex", compile_latex)
    monkeypatch.setattr(cra, "pdf_to_grid_images", pdf_to_grid_images)
    monkeypatch.setattr(cra, "load_paper", lambda pdf_path, **kw: "PAPER TEXT")
    return cra


def test_content_refinement_agent(fake, tmp_path, refinement_env):
    from methods.prompts.content_refinement_agent import (
        content_refinement_agent_system_prompt,
    )

    state = {"refined": False}

    def respond(req, model):
        first = _first_text(req)
        if req.system and "You are a reviewer" in req.system:
            return REVIEW_JSON.format(overall=7 if state["refined"] else 5)
        if req.system and "area chair" in req.system:
            return REVIEW_JSON.format(overall=7 if state["refined"] else 5)
        if req.parts[0].kind == "pdf":
            state["refined"] = True
            return '```json\n{"changes": ["x"]}\n```\n```latex\n' + REFINED + "\n```"
        if req.system and req.system.startswith("Role: Layout reviewer"):
            return '```json\n{"figure_and_tables": {}, "other_issues": []}\n```'
        raise AssertionError(f"unexpected request: {first[:80]}")

    backend = fake(respond)
    work_dir = tmp_path / "work"
    tex = tmp_path / "draft.tex"
    tex.write_text(DRAFT)
    cit = tmp_path / "citation_map.json"
    cit.write_text("{}")

    agent = refinement_env.ContentRefinementAgent(
        experimental_log_path=LOG,
        citation_map_path=str(cit),
        guidelines_path=GUIDELINES,
        model_name="gemini-3.1-pro-preview",
        max_reflections=1,
        work_dir=str(work_dir),
    )
    final_pdf = agent.run(str(tex))

    assert os.path.exists(final_pdf)
    assert (work_dir / "final_refined_paper.tex").read_text() == REFINED
    worklog = json.loads((work_dir / "content_refinement_worklog.json").read_text())
    assert worklog["v1"]["outcome"] == "ACCEPTED_SCORE_INCREASE"
    assert (work_dir / "peer_reviews" / "review_v0.json").exists()
    assert (work_dir / "peer_reviews" / "review_v1.json").exists()

    assert {c.model for c in backend.calls} == {"gemini-3.1-pro-preview"}
    # 2 peer reviews x (3 ensemble reviews + 1 meta review), 1 refinement,
    # 1 formatting review.
    assert len(backend.calls) == 10

    reviews = [
        r for r in backend.requests if r.system and "You are a reviewer" in r.system
    ]
    assert len(reviews) == 6
    assert all(r.temperature == 0.75 for r in reviews)
    assert all("PAPER TEXT" in _text(r.parts[0]) for r in reviews)
    meta = [r for r in backend.requests if r.system and "area chair" in r.system]
    assert len(meta) == 2 and all(r.temperature == 0.75 for r in meta)

    (refine,) = [r for r in backend.requests if r.parts[0].kind == "pdf"]
    assert refine.parts[0].path == str(work_dir / "initial_draft.pdf")
    assert refine.parts[0].mime_type == "application/pdf"
    assert "=== REFLECTION ITERATION ===\n1\n" in _text(refine.parts[1])
    assert "=== CURRENT LATEX SOURCE ===\n" + DRAFT in _text(refine.parts[1])
    assert refine.system == content_refinement_agent_system_prompt
    assert refine.parser is llm.parse_gemini_json_latex_response
    assert refine.temperature is None and not refine.web_search

    (fmt,) = [
        r
        for r in backend.requests
        if r.system and r.system.startswith("Role: Layout reviewer")
    ]
    assert [p.kind for p in fmt.parts] == ["text", "image"]
    assert fmt.parts[1].path.endswith(
        os.path.join("format_refinement", "v1", "grid_1.png")
    )


def test_content_refinement_formatting_fix(fake, tmp_path, refinement_env):
    """With formatting issues reported, the fix request is plain text."""

    def respond(req, model):
        first = _first_text(req)
        if req.system and (
            "You are a reviewer" in req.system or "area chair" in req.system
        ):
            return REVIEW_JSON.format(overall=5)
        if req.system and req.system.startswith("Role: Layout reviewer"):
            return (
                '```json\n{"figure_and_tables": {"Figure 1": {"detected_issue": '
                '"too wide", "suggested_fix": "scale"}}, "other_issues": []}\n```'
            )
        if req.system and req.system.startswith("Role: LaTeX formatting expert"):
            return "```latex\n" + FORMATTED + "\n```"
        raise AssertionError(f"unexpected request: {first[:80]}")

    backend = fake(respond)
    work_dir = tmp_path / "work"
    tex = tmp_path / "draft.tex"
    tex.write_text(DRAFT)
    agent = refinement_env.ContentRefinementAgent(
        experimental_log_path=LOG,
        citation_map_path=str(tmp_path / "missing.json"),
        guidelines_path=GUIDELINES,
        max_reflections=0,
        work_dir=str(work_dir),
    )
    agent.run(str(tex))

    (fix,) = [
        r
        for r in backend.requests
        if r.system and r.system.startswith("Role: LaTeX formatting expert")
    ]
    assert [p.kind for p in fix.parts] == ["text"]
    assert fix.check_parsed_response_not_none is False
    assert fix.parser("abc") == {"raw_response": "abc"}
    assert (work_dir / "final_refined_paper.tex").read_text() == FORMATTED
    assert (work_dir / "format_refinement_worklog.json").exists()


# --- literature review ----------------------------------------------------


def test_literature_review_agent(fake, tmp_path, monkeypatch):
    import methods.agents.literature_review_agent as lit
    from utils.scholar_utils import S2Lookup
    from methods.prompts.literature_review_agent import (
        literature_review_agent_writter_prompt,
    )

    monkeypatch.setattr(time, "sleep", lambda s: None)

    def s2_title_search(title, year, cutoff_date):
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

    install_sources(monkeypatch, lambda *a: S2Lookup(s2_title_search(*a), "found"))

    def respond(req, model):
        if req.web_search:
            return (
                '```json\n{"section_name": "Introduction", "candidates": '
                '[{"title": "Training data-efficient image transformers", '
                '"year": 2021, "reason": "DeiT"}]}\n```'
            )
        return "```latex\n\\section{Introduction}\nText \\cite{Touvron2021TrainingData}\n```"

    backend = fake(respond)
    outline = {
        "intro_related_work_plan": {
            "introduction_strategy": {
                "search_directions": ["distillation for small vision transformers"],
                "problem_gap_hypothesis": "gap",
            },
            "related_work_strategy": {
                "subsections": [
                    {
                        "subsection_title": "KD",
                        "limitation_search_queries": ["teacher-free distillation"],
                    }
                ]
            },
        },
        "section_plan": [],
    }
    outline_path = tmp_path / "outline.json"
    outline_path.write_text(json.dumps(outline))
    out_dir = tmp_path / "lit"
    agent = lit.HybridLiteratureAgent(
        idea_path=IDEA,
        experimental_log_path=LOG,
        latex_template_path=TEMPLATE,
        conference_guidelines_path=GUIDELINES,
        output_dir=str(out_dir),
        model_name="gemini-3.1-pro-preview",
    )
    agent.run(str(outline_path), cutoff_date="2024-11")

    for name in (
        "updated_template.tex",
        "references.bib",
        "citation_map.json",
        "outline_v1.json",
    ):
        assert (out_dir / name).exists(), name
    assert "\\section{Introduction}" in (out_dir / "updated_template.tex").read_text()
    assert "Touvron2021TrainingDataefficient" in json.loads(
        (out_dir / "citation_map.json").read_text()
    )

    discovery = [c for c in backend.calls if c.request.web_search]
    assert len(discovery) == 2
    for c in discovery:
        assert c.model == "gemini-3-flash-preview"
        assert c.request.temperature == 0.4  # exploration tasks
        assert [p.kind for p in c.request.parts] == ["text"]
        user = _text(c.request.parts[0])
        assert user.startswith("=== SEARCH TASK ===\n")
        assert "Google" not in user  # backend-neutral: "your web search tool"
        assert "web search tool" in c.request.system
        assert '"candidates"' in c.request.system  # the JSON Schema

    (writer,) = [c for c in backend.calls if not c.request.web_search]
    assert writer.model == "gemini-3.1-pro-preview"
    assert _text(writer.request.parts[0]) == (
        "Generate the LaTeX for Introduction and Related Work sections."
    )
    inputs = _text(writer.request.parts[1])
    assert '=== citation_checklist ===\n["Touvron2021TrainingDataefficient"]' in inputs
    for label in (
        "intro_related_work_plan",
        "collected_papers",
        "TEMPLATE PACKAGES AND MACROS",
        "template.tex",
    ):
        assert f"=== {label} ===\n" in inputs
    assert writer.request.system == literature_review_agent_writter_prompt.format(
        paper_count=1, min_cite_paper_count=0, cutoff_date="2024-11"
    )
    assert writer.request.parser is llm.parse_gemini_latex_results


# --- plotting -------------------------------------------------------------


def test_plotting_agent(fake, tmp_path, monkeypatch):
    import utils.paper_banana_utils as pb
    from methods.agents.plotting_agent import PlottingAgent

    monkeypatch.setattr(pb, "PB_DIR", str(tmp_path / "no_paperbanana"))
    png_b64 = base64.b64encode(open(FIGURE_PNG, "rb").read()).decode()

    def respond(req, model):
        # Figure prompts send their role prompt as the system text.
        first = req.system or _first_text(req)
        if first == pb.PLOT_VISUALIZER_AGENT_SYSTEM_PROMPT:
            return "```python\nimport matplotlib.pyplot as plt\nplt.plot([1, 2], [3, 4])\n```"
        if first in (
            pb.PLOT_PLANNER_AGENT_SYSTEM_PROMPT,
            pb.DIAGRAM_PLANNER_AGENT_SYSTEM_PROMPT,
        ):
            return "planned description"
        if first in (
            pb.PLOT_STYLIST_AGENT_SYSTEM_PROMPT,
            pb.DIAGRAM_STYLIST_AGENT_SYSTEM_PROMPT,
        ):
            return "styled description"
        if first in (
            pb.PLOT_CRITIC_AGENT_SYSTEM_PROMPT,
            pb.DIAGRAM_CRITIC_AGENT_SYSTEM_PROMPT,
        ):
            return (
                '```json\n{"critic_suggestions": "No changes needed.", '
                '"revised_description": "No changes needed."}\n```'
            )
        if "Please provide the final caption" in _first_text(req):
            return "Caption: A fine figure."
        raise AssertionError(f"unexpected request: {first[:80]}")

    backend = fake(respond, images=lambda req, model: png_b64)
    outline = {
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
        ]
    }
    outline_path = tmp_path / "outline.json"
    outline_path.write_text(json.dumps(outline))
    out_file = tmp_path / "plots" / "figures_info.json"

    results = PlottingAgent(
        model_name="gemini-3.1-pro-preview",
        image_model_name="gemini-3-pro-image-preview",
        max_critic_rounds=1,
    ).run(str(outline_path), RAW_MATERIALS, output_filepath=str(out_file))

    assert {r["figure_id"] for r in results} == {"Fig Acc", "Fig Method"}
    assert all(r["caption"] == "A fine figure." for r in results)
    assert (tmp_path / "plots" / "figures" / "fig_acc.jpg").stat().st_size > 1000
    assert (tmp_path / "plots" / "figures" / "fig_method.jpg").exists()
    assert len(json.loads(out_file.read_text())) == 2

    text_calls = [c for c in backend.calls if c.kind == "text"]
    assert {c.model for c in text_calls} == {"gemini-3.1-pro-preview"}
    assert not any(c.request.web_search for c in text_calls)

    (image_call,) = [c for c in backend.calls if c.kind == "image"]
    assert image_call.model == "gemini-3-pro-image-preview"
    assert image_call.request.system == pb.DIAGRAM_VISUALIZER_AGENT_SYSTEM_PROMPT
    assert image_call.request.aspect_ratio == "16:9"
    assert image_call.request.prompt.startswith(
        "Render an image based on the following detailed description: styled description"
    )

    plot_critic = [
        c.request
        for c in text_calls
        if c.request.system == pb.PLOT_CRITIC_AGENT_SYSTEM_PROMPT
    ][0]
    assert [p.kind for p in plot_critic.parts] == ["text", "image", "text"]
    assert plot_critic.parts[1].mime_type == "image/jpeg"
    assert plot_critic.parts[1].data[:2] == b"\xff\xd8"  # the rendered JPEG
    assert "Measurements at print size" in plot_critic.parts[2].text

    captions = [
        c.request
        for c in text_calls
        if "Please provide the final caption" in _first_text(c.request)
    ]
    assert all(r.temperature == 0.5 for r in captions)
    assert all([p.kind for p in r.parts] == ["text", "image"] for r in captions)


# --- autoraters and helpers -----------------------------------------------


def test_agent_review(fake):
    from autoraters.agent_review import perform_review_agentreview

    backend = fake([REVIEW_JSON.format(overall=6)])
    review = perform_review_agentreview(
        "paper", "gemini-3.1-pro-preview", num_review_ensemble=1
    )
    assert review["Overall"] == 6
    (req,) = backend.requests
    assert req.temperature == 0.75
    assert "You are a reviewer" in req.system
    assert "Here is the paper you are asked to review" in _text(req.parts[0])


def test_lit_review_quality_sends_pdf(fake, tmp_path):
    from autoraters.lit_review_quality import rate_single_paper

    pdf = tmp_path / "p.pdf"
    pdf.write_bytes(b"%PDF")
    backend = fake(['{"overall_quality_score": 70}'])
    assert rate_single_paper(str(pdf), model_name="m") == {"overall_quality_score": 70}
    (req,) = backend.requests
    assert [p.kind for p in req.parts] == ["pdf", "text"]
    assert req.parts[0].path == str(pdf)
    assert _text(req.parts[1]) == "Rate this paper."
    assert req.temperature == 0.0 and "58" in req.system


def test_lit_review_quality_text_fallback_without_pdf_capability(
    fake, tmp_path, monkeypatch
):
    import autoraters.lit_review_quality as lrq

    monkeypatch.setattr(lrq, "load_paper", lambda p, min_size=100: "EXTRACTED")
    pdf = tmp_path / "p.pdf"
    pdf.write_bytes(b"%PDF")
    backend = fake(['{"overall_quality_score": 70}'], capabilities={"image_in"})
    rate_single_paper = lrq.rate_single_paper
    assert rate_single_paper(str(pdf), model_name="m") == {"overall_quality_score": 70}
    (req,) = backend.requests
    assert [p.kind for p in req.parts] == ["text"]
    assert _text(req.parts[0]) == "Paper Content:\nEXTRACTED\n\nTask:\nRate this paper."
    assert req.temperature is None


def test_sxs_paper_quality_sends_both_pdfs(fake, tmp_path):
    from autoraters.sxs_paper_quality import rate_sxs_paper_quality

    a, b = tmp_path / "a.pdf", tmp_path / "b.pdf"
    a.write_bytes(b"%PDF a")
    b.write_bytes(b"%PDF b")
    backend = fake(['{"winner": "Paper 1"}'])
    assert rate_sxs_paper_quality(str(a), str(b), model_name="m") == {
        "winner": "Paper 1"
    }
    (req,) = backend.requests
    assert [p.kind for p in req.parts] == ["text", "pdf", "text", "pdf", "text"]
    assert [req.parts[1].path, req.parts[3].path] == [str(a), str(b)]
    assert req.temperature == 0.0 and req.system


def test_sxs_lit_review_quality(fake):
    from autoraters.sxs_lit_review_quality import rate_sxs_lit_review

    backend = fake(['{"winner": 2}'])
    assert rate_sxs_lit_review("one", "two", model_name="gemini-3.1-pro-preview") == {
        "winner": 2
    }
    (req,) = backend.requests
    assert req.temperature == 0.0 and req.system
    assert _text(req.parts[0]).startswith("Paper 1:\none")


def test_citation_title_extraction_keeps_order(tmp_path, monkeypatch):
    import random
    import time

    from autoraters import citation_f1

    def slow_title(ref):  # finishes out of order across the 10 threads
        time.sleep(random.Random(ref).random() / 100)
        return ref.upper()

    monkeypatch.setattr(citation_f1, "extract_paper_title_from_citation", slow_title)
    ev = citation_f1.ReferenceF1V1Evaluator(log_folder=str(tmp_path))
    raw = "".join(f"[{i}] ref {i}\n" for i in range(1, 31))
    refs, titles = ev._clean_text_to_list(raw)
    assert refs == [f"ref {i}" for i in range(1, 31)]
    assert titles == [f"REF {i}" for i in range(1, 31)]


def test_citation_priorities(fake, tmp_path):
    from autoraters.citation_f1 import ReferenceF1V1Evaluator

    backend = fake(['{"1": "P0"}'])
    ev = ReferenceF1V1Evaluator(log_folder=str(tmp_path), model_name="gpt-5")
    assert ev._get_citation_priorities("paper", ["Ref A"]) == {"1": "P0"}
    (call,) = backend.calls
    assert call.model == "gpt-5" and call.request.temperature == 0.0


def test_reference_extraction_and_title_helpers(fake):
    from utils.content_parsing_utils import extract_paper_title_from_citation
    from utils.pdf_utils import extract_reference_from_pdf_text

    backend = fake(["  [1] A. Ref.  ", "  A Title  "])
    assert extract_reference_from_pdf_text("text", model_name="m") == "[1] A. Ref."
    assert extract_paper_title_from_citation("cit") == "A Title"
    first, second = backend.calls
    assert first.request.parser is llm.identity_parse
    assert first.request.check_parsed_response_not_none is False
    assert second.model == "gemini-3-flash-preview"
    assert second.request.check_parsed_response_not_none is False
