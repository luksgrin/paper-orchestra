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

"""Figure prompts (phase 8): print-size design, measurement, contracts."""

import json
import os
import shutil

import pytest

from tests.test_pipeline import (  # noqa: F401  (fixtures)
    ANSWERS,
    Script,
    _base_dir,
    _write,
    classify,
    env,
    fake_latex,
)
from utils import config as cfg
from utils import figure_geometry as fg
from utils import llm
from utils.figure_metrics import legibility_defects, measure_pdf
from utils.llm.backends.fake_backend import FakeBackend
from utils.plot_sandbox import run_matplotlib

needs_pdflatex = pytest.mark.skipif(
    shutil.which("pdflatex") is None, reason="needs pdflatex"
)
CONTRACT = "Return exactly one fenced code block and nothing else."


# --- geometry -------------------------------------------------------------------


def test_figure_sizes_follow_the_template_and_clamp_the_aspect_ratio():
    single = fg.PageGeometry(textwidth_cm=14.0, columnwidth_cm=14.0)
    diagram = fg.figure_size(single, "diagram", "21:9")
    assert (diagram.width_cm, diagram.height_cm, diagram.placement) == (
        14.0,
        7.0,
        "full",
    )
    plot = fg.figure_size(single, "plot", "4:3")
    assert plot.width_cm == 10.5 and plot.placement == "column"
    two = fg.PageGeometry(textwidth_cm=17.5, columnwidth_cm=8.3)
    assert fg.figure_size(two, "plot", "4:3").width_cm == 8.3
    assert fg.figure_size(two, "plot", "2:1").placement == "full"
    assert fg.figure_size(two, "diagram", "1:1").height_cm == round(17.5 / 1.3, 2)
    spec = diagram.spec()
    assert "14.0 cm wide x 7.0 cm tall" in spec and "7 pt" in spec
    assert "about 16 labelled elements" in spec


def test_missing_template_gives_the_default_geometry(tmp_path):
    g = fg.probe_page_geometry(str(tmp_path / "nothing"))
    assert g.textwidth_cm == fg.DEFAULT_TEXTWIDTH_CM and not g.probed


@needs_pdflatex
def test_template_widths_are_probed():
    from tests.conftest import REPO_ROOT

    iclr = fg.probe_page_geometry(os.path.join(REPO_ROOT, "templates", "iclr2025"))
    assert iclr.probed and abs(iclr.textwidth_cm - 13.97) < 0.05
    assert iclr.font == "times" and not iclr.two_column
    cvpr = fg.probe_page_geometry(os.path.join(REPO_ROOT, "templates", "cvpr2025"))
    assert cvpr.two_column and abs(cvpr.columnwidth_cm - 8.33) < 0.05


# --- measurement -------------------------------------------------------------------


def _pdf(font_pt, width_in):
    code = (
        "import matplotlib.pyplot as plt\n"
        f"plt.figure(figsize=({width_in}, 2))\n"
        f"plt.text(0.5, 0.5, 'label', fontsize={font_pt})\nplt.axis('off')\n"
    )
    result = run_matplotlib(code, want_pdf=True, isolation="process")
    assert result.ok, result.error
    return result.pdf_bytes


def test_smallest_text_is_measured_at_print_size():
    pdf = _pdf(9, 3)
    natural = measure_pdf(pdf, max_width_cm=20)  # printed at its own size
    assert natural.scale == 1 and abs(natural.min_font_pt - 9) < 0.05
    halved = measure_pdf(pdf, printed_width_cm=natural.width_cm / 2)
    assert abs(halved.min_font_pt - 4.5) < 0.05
    capped = measure_pdf(pdf, max_width_cm=natural.width_cm / 3)
    assert abs(capped.min_font_pt - 3.0) < 0.05
    assert legibility_defects(natural) == []
    (defect,) = legibility_defects(halved)
    assert "The smallest text is 4.5 pt at print size" in defect


# --- prompt contracts -----------------------------------------------------------------


def _figure_requests(tmp_path, renderer):
    cfg.activate(
        cfg.OrchestraConfig(backend="fake", source="f.toml", diagram_renderer=renderer)
    )
    backend = FakeBackend(Script())
    llm.register_backend("fake", backend)
    assert _write(_base_dir(tmp_path), use_plotting=True)
    return backend.requests


@pytest.mark.parametrize(
    "renderer",
    [pytest.param("tikz", marks=needs_pdflatex), "matplotlib"],
)
def test_figure_calls_use_system_text_contracts_and_print_size(
    tmp_path, env, fake_latex, renderer
):
    import utils.paper_banana_utils as pb

    requests = _figure_requests(tmp_path, renderer)
    figure_labels = {
        "plan",
        "style",
        "plot_code",
        "diagram_code",
        "tikz_code",
        "critic",
    }
    figure_reqs = [r for r in requests if classify(r) in figure_labels]
    assert figure_reqs
    for req in figure_reqs:
        assert req.system, classify(req)
        user = "\n".join(p.text or "" for p in req.parts if p.kind == "text")
        assert req.system not in user  # not duplicated into the user text
    for req in figure_reqs:
        label = classify(req)
        user = "\n".join(p.text or "" for p in req.parts if p.kind == "text")
        if label in ("plot_code", "diagram_code", "tikz_code"):
            assert CONTRACT in req.system and user.rstrip().endswith(CONTRACT)
            assert "Printed size:" in user
        if label in ("plan", "style"):
            assert "Printed size:" in user
        if label == "critic":
            assert "Measurements at print size" in user
            assert "No changes needed." in req.system
    critic = pb.PLOT_CRITIC_AGENT_SYSTEM_PROMPT
    for criterion in ("Fidelity", "Legibility at print size", "Overlaps", "Labels"):
        assert (
            criterion in critic and criterion in pb.DIAGRAM_CRITIC_AGENT_SYSTEM_PROMPT
        )
    assert "Not defects: stylistic preferences" in critic


def test_info_json_records_width_and_placement(tmp_path, env, fake_latex):
    _figure_requests(tmp_path, "matplotlib")
    base = _base_dir(tmp_path)
    info = json.load(open(os.path.join(base, "latex_writeup", "figures", "info.json")))
    for entry in info:
        assert entry["width_cm"] and entry["placement"] in ("full", "column")


@needs_pdflatex
def test_tikz_answers_go_into_the_fixed_preamble():
    from utils.diagram_renderers import get_renderer, tikz_document

    answer = (
        "```latex\n\\documentclass{article}\\usepackage{tikz}\\newcommand{\\lg}{x}\n"
        "\\definecolor{mine}{HTML}{112233}\n\\begin{document}\n"
        "\\begin{tikzpicture}\\node[fig box, fill=mine!20] {Student};"
        "\\end{tikzpicture}\n\\end{document}\n```"
    )
    geometry = fg.PageGeometry()
    document = tikz_document(answer.split("```latex")[1].split("```")[0], geometry)
    assert "\\newcommand" not in document  # the model's preamble is dropped
    assert "\\usepackage{mathptmx}" in document  # the paper's font
    assert "\\definecolor{mine}" in document  # colours it defined are kept
    size = fg.figure_size(geometry, "diagram", "16:9")
    result = get_renderer("tikz").render(answer, size, geometry)
    assert result.ok, result.error
    assert (
        measure_pdf(result.pdf_bytes, max_width_cm=size.width_cm).min_font_pt >= 8.5
    )  # \\small at 10 pt


@needs_pdflatex
def test_echoed_preamble_and_sans_switch_still_compile_in_the_paper_font():
    import pymupdf

    from utils.diagram_renderers import get_renderer, tikz_document

    geometry = fg.PageGeometry()
    body = (
        "\\begin{tikzpicture}\\tikzset{every node/.style={font=\\sffamily\\small}}"
        "\\node[fig box] {Student};\\end{tikzpicture}"
    )
    echoed = tikz_document(body, geometry)  # the model returns a full document
    size = fg.figure_size(geometry, "diagram", "16:9")
    result = get_renderer("tikz").render("```latex\n" + echoed + "```", size, geometry)
    assert result.ok, result.error
    with pymupdf.open(stream=result.pdf_bytes, filetype="pdf") as doc:
        fonts = {f[3] for f in doc[0].get_fonts()}
    assert any("NimbusRom" in f or "Times" in f for f in fonts), fonts
