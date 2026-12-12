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

"""Phase 8 (text prompts): LaTeX checks and repair in the refinement loop,
early stopping, output contracts, the figure and macro rules of the section
writer, and the small fixes that came with them. Fake backend only."""

import json
import os
import shutil

import pytest

from tests.conftest import FIGURE_PNG, RAW_MATERIALS, TEMPLATE_DIR
from utils import llm
from utils.latex_checks import (
    apply_edits,
    find_latex_problems,
    latex_log_errors,
    template_macros_summary,
)

LOG = os.path.join(RAW_MATERIALS, "experimental_log.md")
GUIDELINES = os.path.join(TEMPLATE_DIR, "guidelines.md")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _doc(body):
    return "\\documentclass{article}\n\\begin{document}\n" + body + "\n\\end{document}"


# --- the checks ----------------------------------------------------------------

# The sentence of the refinement answer that broke the latest run: the model
# wrote "*" where it meant "}" (cached response 0a6e9440..., iteration 1).
BROKEN_LINE = (
    "a controlled test of supervision \\emph{duration*: the loss, projectors and "
    "targets are held fixed. We report top-1 accuracy."
)


def test_unclosed_brace_is_reported_at_its_line():
    tex = _doc("Intro.\n" + BROKEN_LINE + "\nMore text \\emph{fine}.")
    (problem,) = find_latex_problems(tex)
    assert problem.startswith("line 4: a '{' is never closed")
    assert "duration*" in problem


@pytest.mark.parametrize(
    "body, expected",
    [
        ("\\begin{figure*}x\\end{figure}", "(expected \\end{figure*})"),
        ("\\end{table}", "\\end{table} without \\begin{table}"),
        ("\\begin{table}x", "(expected \\end{table})"),
        ("x}", "a '}' closes nothing"),
    ],
)
def test_structural_problems(body, expected):
    assert any(expected in p for p in find_latex_problems(_doc(body)))


def test_escaped_commented_and_verbatim_braces_do_not_count():
    body = (
        "a \\{ set \\} and 100\\% % a comment with { brace\n"
        "\\verb|{| and\n\\begin{verbatim}\n{ unbalanced\n\\end{verbatim}\n"
        "a line break \\\\{} done"
    )
    assert find_latex_problems(_doc(body)) == []


def test_cut_off_document_is_reported():
    problems = find_latex_problems("\\documentclass{article}\n\\begin{document}\nText")
    assert any("\\end{document} appears 0 times" in p for p in problems)


def test_the_cached_full_papers_pass_except_the_broken_one():
    """No false positives on the real drafts of a recorded run.

    Opt-in: set PAPER_ORCHESTRA_TEST_RUN_DIR to the output directory of the
    run whose first refinement draft had the unbalanced \\emph.
    """
    workdir = os.environ.get("PAPER_ORCHESTRA_TEST_RUN_DIR", "")
    path = os.path.join(workdir, "content_refinement_workdir")
    if not workdir or not os.path.isdir(path):
        pytest.skip("PAPER_ORCHESTRA_TEST_RUN_DIR is not set")
    for name in ("initial_draft.tex", "final_refined_paper.tex"):
        assert find_latex_problems(open(os.path.join(path, name)).read()) == []
    broken = open(os.path.join(path, "refined_paper_v1.tex")).read()
    assert len(find_latex_problems(broken)) == 1


def test_log_errors():
    log = (
        "noise\nRunaway argument?\n{duration*: the loss\n"
        "! File ended while scanning use of \\emph .\n<inserted text>\nl.189 x\n"
    )
    errors = latex_log_errors(log)
    assert errors.startswith("Runaway argument?")
    assert "File ended while scanning" in errors


def test_apply_edits():
    tex = "a \\emph{duration*: b} c"
    new, failures = apply_edits(
        tex,
        [
            {"find": "\\emph{duration*:", "replace": "\\emph{duration}:"},
            {"find": "missing", "replace": "x"},
            {"find": "", "replace": "x"},
            "not an edit",
        ],
    )
    assert new == "a \\emph{duration}: b} c"
    assert len(failures) == 3


def test_template_macros_summary_iclr():
    tex = open(os.path.join(TEMPLATE_DIR, "template.tex")).read()
    summary = template_macros_summary(tex, TEMPLATE_DIR)
    assert "amsmath" in summary and "bm" in summary
    assert "\\1 = {\\bm{1}}" in summary  # the indicator the model should use
    assert "\\eqref#1 = {equation~\\ref{#1}}" in summary
    assert "\\vx" in summary.split("Definitions")[0]


def test_template_macros_summary_cvpr_and_missing_dir():
    cvpr = os.path.join(REPO, "templates", "cvpr2025")
    tex = open(os.path.join(cvpr, "template.tex")).read()
    assert "cvpr" in template_macros_summary(tex, cvpr)
    assert "Packages loaded" in template_macros_summary(tex, None)


# --- refinement: repair, early stop --------------------------------------------------

REVIEW = (
    "ASSESSMENT: ok\nREVIEW JSON:\n```json\n"
    '{{"Weaknesses": ["w"], "Questions": [], "Originality": 2, "Quality": 2, '
    '"Clarity": 3, "Significance": 2, "Soundness": 2, "Presentation": 3, '
    '"Contribution": 2, "Overall": {overall}, "Confidence": 4, "Decision": "Reject"}}\n```'
)
DRAFT = _doc("Draft \\emph{text}.")


def _worklog(statuses):
    plan = {"addressed_weaknesses": [], "integrated_answers": [], "actions_taken": []}
    for i, status in enumerate(statuses):
        key = (
            "addressed_weaknesses" if status == "addressed" else "needs_new_experiments"
        )
        plan.setdefault(key, []).append(f"point {i}")
    return json.dumps(plan)


def _refined(body, statuses=("addressed",)):
    return "```json\n" + _worklog(statuses) + "\n```\n```latex\n" + body + "\n```"


@pytest.fixture
def cra(monkeypatch):
    """The refinement agent with LaTeX compilation and page rendering faked:
    a source "compiles" unless it contains BROKEN."""
    import methods.agents.content_refinement_agent as cra

    def compile_latex(cwd, pdf_file, texfile_name="template", timeout=30):
        tex = open(os.path.join(cwd, f"{texfile_name}.tex")).read()
        if "BROKEN" in tex:
            with open(os.path.join(cwd, f"{texfile_name}.log"), "w") as f:
                f.write("! Undefined control sequence.\nl.3 BROKEN\n")
            return
        with open(pdf_file, "wb") as f:
            f.write(b"%PDF-1.4 " + tex.encode())

    def grid(pdf_path, output_dir, scale=2.0):
        os.makedirs(output_dir, exist_ok=True)
        dst = os.path.join(output_dir, "grid_1.png")
        shutil.copy(FIGURE_PNG, dst)
        return [dst]

    monkeypatch.setattr(cra, "compile_latex", compile_latex)
    monkeypatch.setattr(cra, "pdf_to_grid_images", grid)
    monkeypatch.setattr(cra, "load_paper", lambda pdf_path, **kw: open(pdf_path).read())
    return cra


def _kind(req):
    system = req.system or ""
    if "You are a reviewer" in system:
        return "review"
    if "area chair" in system:
        return "meta"
    if system.startswith("Role: Layout reviewer"):
        return "format_review"
    if system.startswith("Role: LaTeX expert"):
        return "repair"
    if system.startswith("Role: LaTeX formatting expert"):
        return "format_fix"
    if req.parts[0].kind == "pdf":
        return "refine"
    raise AssertionError(system[:80])


class Script:
    """refine answers in order; reviews scored by the paper text they see."""

    def __init__(self, refines, repairs=(), score=lambda text: 4, fmt_issues=False):
        self.refines, self.repairs = list(refines), list(repairs)
        self.score, self.fmt_issues = score, fmt_issues
        self.kinds = []
        self.requests = []

    def __call__(self, req, model):
        kind = _kind(req)
        self.kinds.append(kind)
        self.requests.append(req)
        if kind in ("review", "meta"):
            text = req.parts[0].text
            return REVIEW.format(overall=self.score(text))
        if kind == "refine":
            return self.refines.pop(0)
        if kind == "repair":
            return self.repairs.pop(0)
        if kind == "format_review":
            issue = "too wide" if self.fmt_issues else "None"
            return json.dumps(
                {
                    "figure_and_tables": {
                        "Figure 1": {"detected_issue": issue, "suggested_fix": "x"}
                    },
                    "other_issues": [],
                }
            )
        if kind == "format_fix":
            return "```latex\n" + _doc("FORMATTED BROKEN") + "\n```"


def _run(cra, fake, tmp_path, script, **kwargs):
    fake(script)
    tex = tmp_path / "draft.tex"
    tex.write_text(DRAFT)
    agent = cra.ContentRefinementAgent(
        experimental_log_path=LOG,
        citation_map_path=str(tmp_path / "missing.json"),
        guidelines_path=GUIDELINES,
        model_name="m",
        work_dir=str(tmp_path / "work"),
        **kwargs,
    )
    agent.run(str(tex))
    worklog_path = tmp_path / "work" / "content_refinement_worklog.json"
    worklog = json.loads(worklog_path.read_text()) if worklog_path.exists() else {}
    final = (tmp_path / "work" / "final_refined_paper.tex").read_text()
    return agent, worklog, final


def test_unbalanced_answer_is_repaired_before_compiling(cra, fake, tmp_path):
    broken = _doc("Revised \\emph{duration*: rest.")
    script = Script(
        refines=[_refined(broken)],
        repairs=[
            '```json\n{"edits": [{"find": "\\\\emph{duration*:", '
            '"replace": "\\\\emph{duration}:"}]}\n```'
        ],
        score=lambda text: 5 if "duration}" in text else 4,
    )
    _, worklog, final = _run(cra, fake, tmp_path, script, max_reflections=1)
    assert script.kinds.count("repair") == 1
    repair = script.requests[script.kinds.index("repair")]
    prompt = repair.parts[0].text
    assert "line 3: a '{' is never closed" in prompt  # the check's finding
    assert "    3| Revised \\emph{duration*: rest." in prompt  # numbered excerpt
    assert "=== LATEX SOURCE ===\n" + broken in prompt
    assert repair.parser is llm.parse_gemini_json_results
    assert final == _doc("Revised \\emph{duration}: rest.")
    entry = worklog["v1"]
    assert entry["outcome"] == "ACCEPTED_SCORE_INCREASE"
    assert entry["latex_check"]["repaired"] is True


def test_compile_failure_sends_the_log_and_bad_repair_skips_iteration(
    cra, fake, tmp_path
):
    script = Script(
        refines=[_refined(_doc("BROKEN text"))],
        repairs=['```json\n{"edits": [{"find": "not there", "replace": "x"}]}\n```'],
    )
    _, worklog, final = _run(cra, fake, tmp_path, script, max_reflections=1)
    repair = script.requests[script.kinds.index("repair")]
    assert "! Undefined control sequence." in repair.parts[0].text
    assert worklog["v1"]["outcome"] == "REJECTED_COMPILE_FAILURE"
    assert final == DRAFT  # fell back to the previous version
    # The iteration was not reviewed (no review after the initial one).
    assert script.kinds.count("review") == 3


def test_at_most_one_repair_per_iteration(cra, fake, tmp_path):
    script = Script(
        refines=[_refined(_doc("BROKEN one")), _refined(_doc("fine two"))],
        repairs=[
            '```json\n{"edits": [{"find": "one", "replace": "still BROKEN"}]}\n```'
        ],
    )
    _, worklog, _ = _run(cra, fake, tmp_path, script, max_reflections=2)
    assert script.kinds.count("repair") == 1
    assert worklog["v1"]["outcome"] == "REJECTED_COMPILE_FAILURE"
    assert worklog["v1"]["latex_check"]["repaired"] is True
    assert worklog["v2"]["outcome"].startswith("ACCEPTED")


def test_default_runs_every_iteration_even_without_gain(cra, fake, tmp_path):
    script = Script(refines=[_refined(_doc(f"v{i}")) for i in range(3)])
    _, worklog, _ = _run(cra, fake, tmp_path, script, max_reflections=3)
    assert [e["outcome"] for e in worklog.values()] == [
        "ACCEPTED_NEUTRAL_IMPROVEMENT"
    ] * 3


def test_patience_stops_after_iterations_without_gain(cra, fake, tmp_path):
    script = Script(refines=[_refined(_doc(f"v{i}")) for i in range(3)])
    _, worklog, _ = _run(
        cra, fake, tmp_path, script, max_reflections=3, refinement_patience=2
    )
    assert list(worklog) == ["v1", "v2"]
    assert script.kinds.count("refine") == 2


def test_patience_counts_only_iterations_without_gain(cra, fake, tmp_path):
    script = Script(
        refines=[_refined(_doc(f"v{i}")) for i in range(3)],
        score=lambda text: 5 if "v1" in text or "v2" in text else 4,
    )
    _, worklog, _ = _run(
        cra, fake, tmp_path, script, max_reflections=3, refinement_patience=1
    )
    outcomes = [e["outcome"] for e in worklog.values()]
    assert outcomes == ["ACCEPTED_NEUTRAL_IMPROVEMENT"]  # v0 -> v0': no gain


def test_patience_stops_when_nothing_is_addressable(cra, fake, tmp_path):
    script = Script(
        refines=[_refined(_doc("same"), statuses=("needs_new_experiments",) * 3)]
    )
    _, worklog, final = _run(
        cra, fake, tmp_path, script, max_reflections=3, refinement_patience=2
    )
    assert worklog["v1"]["outcome"] == "STOPPED_NOTHING_ADDRESSABLE"
    assert final == DRAFT
    assert script.kinds.count("review") == 3  # the rewrite was not reviewed


def test_nothing_addressable_is_ignored_by_default(cra, fake, tmp_path):
    script = Script(refines=[_refined(_doc("x"), statuses=("needs_new_experiments",))])
    _, worklog, _ = _run(cra, fake, tmp_path, script, max_reflections=1)
    assert worklog["v1"]["outcome"].startswith("ACCEPTED")
    assert worklog["v1"]["review_points_addressed"] == 0


def test_format_fix_failure_is_repaired_too(cra, fake, tmp_path):
    script = Script(
        refines=[],
        repairs=[
            '```json\n{"edits": [{"find": "FORMATTED BROKEN", '
            '"replace": "FORMATTED"}]}\n```'
        ],
        fmt_issues=True,
    )
    _, _, final = _run(cra, fake, tmp_path, script, max_reflections=0)
    assert script.kinds.count("repair") == 1
    assert final == _doc("FORMATTED")


def test_refinement_prompt_has_labelled_sections_and_macros(cra, fake, tmp_path):
    shutil.copytree(TEMPLATE_DIR, tmp_path / "work")
    script = Script(refines=[_refined(_doc("x"))])
    _run(cra, fake, tmp_path, script, max_reflections=1)
    (refine,) = [r for r, k in zip(script.requests, script.kinds) if k == "refine"]
    user = refine.parts[1].text
    for label in (
        "REVIEWER FEEDBACK",
        "PREVIOUS ITERATION LOG",
        "CONFERENCE GUIDELINES",
        "EXPERIMENTAL LOG",
        "CITATION MAP",
        "TEMPLATE PACKAGES AND MACROS",
        "CURRENT LATEX SOURCE",
        "TASK",
    ):
        assert f"=== {label}" in user
    assert '"needs_new_experiments"' in refine.system


# --- contracts ---------------------------------------------------------------------


def _system_prompts():
    from methods.prompts.content_refinement_agent import (
        content_refinement_agent_system_prompt,
        format_fix_system_prompt,
        format_review_system_prompt,
        latex_repair_system_prompt,
    )
    from methods.prompts.literature_review_agent import (
        literature_review_agent_writter_prompt,
    )
    from methods.prompts.outline_agent import outline_agent_system_prompt
    from methods.prompts.section_writing_agent import section_writing_agent_prompt
    from utils.content_parsing_utils import extract_title_system_prompt

    return {
        "refine": content_refinement_agent_system_prompt,
        "format_fix": format_fix_system_prompt,
        "format_review": format_review_system_prompt,
        "repair": latex_repair_system_prompt,
        "lit_writer": literature_review_agent_writter_prompt.format(
            paper_count=10, min_cite_paper_count=9, cutoff_date="2024-11"
        ),
        "outline": outline_agent_system_prompt.format(cutoff_date="2024-11"),
        "section": section_writing_agent_prompt,
        "title": extract_title_system_prompt,
    }


@pytest.mark.parametrize("name", list(_system_prompts()))
def test_every_text_prompt_states_its_output_contract(name):
    prompt = _system_prompts()[name]
    lowered = prompt.lower()
    assert "output format" in lowered
    if name == "title":
        assert "single line" in lowered
    elif name == "refine":
        assert "exactly two fenced blocks" in lowered
    else:
        assert "exactly one ```" in lowered


@pytest.mark.parametrize("name", ["refine", "format_fix", "lit_writer", "section"])
def test_latex_writing_prompts_state_the_macro_rules(name):
    prompt = _system_prompts()[name]
    assert "TEMPLATE PACKAGES AND MACROS" in prompt
    assert "\\mathbb{1}" in prompt


def test_discovery_prompt_is_backend_neutral(fake, tmp_path):
    from methods.agents.literature_review_agent import HybridLiteratureAgent

    backend = fake(['```json\n{"section_name": "s", "candidates": []}\n```'] * 2)
    agent = HybridLiteratureAgent.__new__(HybridLiteratureAgent)
    agent.discovery_model_name = "m"
    outline = {"intro_related_work_plan": {"introduction_strategy": {}}}
    for search_type in ("targeted", "exploration"):
        agent._discover_candidates(
            {"focus": "f", "context": "c", "search_type": search_type},
            outline,
            "2024-11",
        )
    for req in backend.requests:
        text = req.parts[0].text + req.system
        assert "Google" not in text
        assert req.web_search and "web search tool" in req.system
        assert "exactly one ```json block" in req.system


# --- section writer: figures ---------------------------------------------------------


def _section_agent(tmp_path, figures):
    from methods.agents.section_writing_agent import SectionWritingAgent

    fig_dir = tmp_path / "figures"
    fig_dir.mkdir()
    shutil.copy(FIGURE_PNG, fig_dir / "accuracy_vs_epochs.png")
    (fig_dir / "info.json").write_text(json.dumps(figures))
    (tmp_path / "outline.json").write_text("{}")
    (tmp_path / "cit.json").write_text("{}")
    return SectionWritingAgent(
        outline_path=str(tmp_path / "outline.json"),
        template_path=os.path.join(TEMPLATE_DIR, "template.tex"),
        idea_path=os.path.join(RAW_MATERIALS, "idea_sparse.md"),
        experimental_log_path=LOG,
        citation_map_path=str(tmp_path / "cit.json"),
        figures_info_path=str(fig_dir / "info.json"),
        guidelines_path=GUIDELINES,
        model_name="m",
    )


def test_section_writer_passes_width_and_placement(fake, tmp_path):
    backend = fake(["```latex\n" + _doc("x") + "\n```"])
    agent = _section_agent(
        tmp_path,
        [
            {
                "name": "accuracy_vs_epochs.png",
                "caption": "Accuracy.",
                "width_cm": 8.25,
                "placement": "column",
            },
            {"name": "other.png", "caption": "No size.", "placement": "sideways"},
        ],
    )
    agent.run(str(tmp_path / "out.tex"))
    user = backend.requests[0].parts[0].text
    figures = user.split("=== figures_list ===")[1].split("===")[0]
    assert "Drawn at print width: 8.25 cm (include at natural size" in figures
    assert "Placement: column" in figures
    assert "sideways" not in figures  # unknown placements are dropped
    assert figures.count("print width") == 1
    assert "\\1 = {\\bm{1}}" in user  # the template's macros reach the writer


def test_section_writer_strips_scaling_of_sized_figures(fake, tmp_path):
    body = (
        "\\includegraphics[width=0.7\\linewidth]{figures/accuracy_vs_epochs.png}\n"
        "\\includegraphics[width=\\linewidth]{figures/user_figure.png}"
    )
    fake(["```latex\n" + _doc(body) + "\n```"])
    agent = _section_agent(
        tmp_path,
        [
            {"name": "accuracy_vs_epochs.png", "caption": "c", "width_cm": 8},
            {"name": "user_figure.png", "caption": "user-provided, no size"},
        ],
    )
    latex = agent.run(str(tmp_path / "out.tex"))
    assert "\\includegraphics{figures/accuracy_vs_epochs.png}" in latex
    assert "\\includegraphics[width=\\linewidth]{figures/user_figure.png}" in latex
    assert (tmp_path / "out.tex").read_text() == latex


def test_strip_figure_scaling_keeps_other_options():
    from utils.latex_checks import strip_figure_scaling

    tex = (
        "\\includegraphics[scale=0.5, page=2]{figures/a.pdf} "
        "\\includegraphics[width=3cm,height=2cm]{figures/a} "
        "\\includegraphics{figures/a.pdf} "
        "\\includegraphics[width=3cm]{figures/b.pdf}"
    )
    new, changed = strip_figure_scaling(tex, ["a.pdf"])
    assert new == (
        "\\includegraphics[page=2]{figures/a.pdf} "
        "\\includegraphics{figures/a} "
        "\\includegraphics{figures/a.pdf} "
        "\\includegraphics[width=3cm]{figures/b.pdf}"
    )
    assert changed == ["a.pdf", "a"]
    assert strip_figure_scaling(tex, []) == (tex, [])


def test_refinement_strips_scaling_of_sized_figures(cra, fake, tmp_path):
    fig_dir = tmp_path / "work" / "figures"
    fig_dir.mkdir(parents=True)
    (fig_dir / "info.json").write_text(
        json.dumps([{"name": "fig_a.pdf", "caption": "c", "width_cm": 7.5}])
    )
    revised = _doc("\\includegraphics[width=0.8\\linewidth]{figures/fig_a.pdf} new")
    script = Script(refines=[_refined(revised)])
    _, worklog, final = _run(cra, fake, tmp_path, script, max_reflections=1)
    assert final == _doc("\\includegraphics{figures/fig_a.pdf} new")
    assert worklog["v1"]["latex_check"]["unscaled_figures"] == ["fig_a.pdf"]


def test_section_writer_without_figures_says_so(fake, tmp_path):
    backend = fake(["```latex\n" + _doc("x") + "\n```"])
    agent = _section_agent(tmp_path, [])
    agent.run(str(tmp_path / "out.tex"))
    user = backend.requests[0].parts[0].text
    assert "No figures are provided. Do not include any figure environment" in user


def test_section_writer_prompt_forbids_invented_figures():
    from methods.prompts.section_writing_agent import section_writing_agent_prompt

    assert "Do not create any other figure environment" in section_writing_agent_prompt
    assert "Never present a table, an algorithm" in section_writing_agent_prompt


# --- small fixes ---------------------------------------------------------------------


def test_sxs_lit_review_runs_for_any_backend(fake):
    from autoraters.sxs_lit_review_quality import rate_sxs_lit_review

    fake(['```json\n{"winner": "tie"}\n```'])
    assert rate_sxs_lit_review("a", "b", model_name="opus") == {"winner": "tie"}


def test_title_extraction_keeps_the_first_line(fake):
    from utils.content_parsing_utils import extract_paper_title_from_citation

    backend = fake(["  Attention Is All You Need\nAuthors: Vaswani\n", ""])
    assert extract_paper_title_from_citation("[1] ...") == "Attention Is All You Need"
    assert extract_paper_title_from_citation("[2] ...") == ""
    assert backend.requests[0].system.startswith("You are an expert bibliographic")


def test_claude_code_output_limit_is_not_retried(tmp_path):
    from tests.agent_cli_helpers import FakeRunner, claude_result
    from utils.llm.backends.agent_cli import AgentCLITruncatedError
    from utils.llm.backends.claude_code_backend import ClaudeCodeBackend

    binary = tmp_path / "claude"
    binary.write_text("#!/bin/sh\n")
    binary.chmod(0o755)
    runner = FakeRunner([claude_result("half a paper", stop_reason="max_tokens")] * 3)
    backend = ClaudeCodeBackend(runner=runner, binary=str(binary))
    with pytest.raises(AgentCLITruncatedError, match="CLAUDE_CODE_MAX_OUTPUT_TOKENS"):
        backend.generate(
            llm.LLMRequest(parts=[llm.Part.text_part("x")], parser=llm.identity_parse),
            "default",
        )
    assert len(runner.runs) == 1
