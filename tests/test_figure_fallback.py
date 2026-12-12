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

"""A figure never loses its last good render; failed renders get a repair.

The replay test uses the four TikZ answers recorded in the first full run
with plotting (tests/fixtures/plotting_replay/): the initial diagram code
failed with "Command \\lg already defined" and the three regenerations with
"Dimension too large".
"""

import base64
import json
import os
import shutil

import pytest

from tests.test_pipeline import ANSWERS, Script, classify, env  # noqa: F401
from utils import llm
from utils.llm.backends.fake_backend import FakeBackend

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "plotting_replay")
needs_pdflatex = pytest.mark.skipif(
    shutil.which("pdflatex") is None, reason="needs pdflatex"
)

# Canned plot code that is legible at print size (small figure, 9 pt
# text), so no fix call is triggered by the measurement.
_LEGIBLE = (
    "import matplotlib.pyplot as plt\nplt.rcParams['font.size'] = 9\n"
    "plt.figure(figsize=(3, 2))\n"
)
GOOD_PLOT_A = f"```python\n{_LEGIBLE}plt.plot([1, 2, 3])\n```"
GOOD_PLOT_B = f"```python\n{_LEGIBLE}plt.bar([1, 2], [3, 1])\n```"
BAD_PLOT = "```python\nimport matplotlib.pyplot as plt\nplt.plot(undefined_name)\n```"
TINY_PLOT = (
    "```python\nimport matplotlib.pyplot as plt\nplt.rcParams['font.size'] = 4\n"
    "plt.figure(figsize=(3, 2))\nplt.plot([1, 2, 3])\n```"
)
GOOD_TIKZ = ANSWERS["tikz_code"]


def recorded(i):
    with open(os.path.join(FIXTURES, f"tikz_answer_{i}.txt"), encoding="utf-8") as f:
        return f.read()


class Sequenced(Script):
    """Code answers and critic verdicts in a given order; records requests."""

    def __init__(self, code_label, codes, critics):
        super().__init__()
        self.code_label = code_label
        self.codes, self.critics = list(codes), list(critics)
        self.requests = {"code": [], "critic": [], "caption": []}

    def __call__(self, req, model):
        label = classify(req)
        if label == self.code_label:
            self.requests["code"].append(req)
            return self.codes.pop(0)
        if label == "critic":
            self.requests["critic"].append(req)
            return self.critics.pop(0)
        if label == "caption":
            self.requests["caption"].append(req)
            return "Caption for the kept version."
        return super().__call__(req, model)


def changes(n):
    return json.dumps(
        {"critic_suggestions": f"Change {n}.", "revised_description": f"desc-r{n}"}
    )


NO_CHANGES = ANSWERS["critic"]


def _text(req):
    return "\n".join(p.text or "" for p in req.parts if p.kind == "text")


def _images(req):
    return [p for p in req.parts if p.kind == "image"]


def _run(kind, script, rounds, renderer="matplotlib"):
    from methods.agents.plotting_agent import process_single_figure
    from tests.conftest import RAW_MATERIALS

    llm.register_backend("fake", FakeBackend(script))
    plan = {
        "figure_id": f"Fig {kind}",
        "title": kind,
        "plot_type": kind,
        "data_source": "experimental_log.md",
        "objective": "o",
        "aspect_ratio": "4:3",
    }
    return process_single_figure(
        plan,
        RAW_MATERIALS,
        model_name=llm.ModelSpec("m", "fake"),
        image_model_name=False,
        max_critic_rounds=rounds,
        diagram_renderer=renderer,
    )


def test_failed_regenerations_keep_the_last_good_render(env):
    script = Sequenced(
        "plot_code",
        # initial; round 1; round 2 + its fix; round 3 + its fix
        codes=[GOOD_PLOT_A, GOOD_PLOT_B, BAD_PLOT, BAD_PLOT, BAD_PLOT, BAD_PLOT],
        critics=[changes(1), changes(2), changes(3)],
    )
    result = _run("plot", script, rounds=3)

    assert len(script.requests["code"]) == 6
    assert result["render_failures"] == 4
    # The figure is the round-1 render (plot B) with the description it was
    # drawn from, and the caption was written for that description.
    assert "plt.bar" in result["source_code"]
    assert result["pdf_bytes"].startswith(b"%PDF-")
    assert result["description"] == "desc-r1"
    (caption_req,) = script.requests["caption"]
    assert "Detailed Figure Description: desc-r1" in _text(caption_req)
    assert result["caption"] == "Caption for the kept version."
    # After the failed round-2 revision, the critic judged the round-1 image
    # against desc-r1, with a note about the failure and the measurements.
    third = script.requests["critic"][2]
    assert len(_images(third)) == 1
    assert "Detailed Description: desc-r1" in _text(third)
    assert "This is the last version of the figure that rendered" in _text(third)
    assert "NameError" in _text(third)
    assert "Measurements at print size" in _text(third)
    # Each failed revision got its fix attempt with the code and the error.
    fix = _text(script.requests["code"][3])
    assert "The previous code for this plot has a problem" in fix
    assert "undefined_name" in fix


def test_a_failed_revision_gets_one_fix_attempt(env):
    script = Sequenced(
        "plot_code",
        codes=[GOOD_PLOT_A, BAD_PLOT, GOOD_PLOT_B],
        critics=[changes(1)],
    )
    result = _run("plot", script, rounds=1)
    assert len(script.requests["code"]) == 3  # initial, revision, its fix
    assert "plt.bar" in result["source_code"]
    assert result["description"] == "desc-r1"
    assert result["render_failures"] == 1


def test_no_changes_needed_ends_the_loop(env):
    script = Sequenced(
        "plot_code",
        codes=[GOOD_PLOT_A, BAD_PLOT, BAD_PLOT],
        critics=[changes(1), NO_CHANGES, changes(99)],
    )
    result = _run("plot", script, rounds=3)
    assert len(script.requests["critic"]) == 2  # stopped at "No changes needed"
    assert len(script.requests["code"]) == 3
    assert "plt.plot([1, 2, 3])" in result["source_code"]
    assert result["description"] == "styled description"


def test_a_figure_that_never_rendered_is_dropped_without_a_caption_call(env):
    script = Sequenced(
        "plot_code",
        codes=[BAD_PLOT] * 6,
        critics=[changes(1), changes(2)],
    )
    result = _run("plot", script, rounds=2)
    assert len(script.requests["code"]) == 6  # (render + fix) x 3
    assert result["base64_img"] is None and result["pdf_bytes"] is None
    assert script.requests["caption"] == []
    # Without a good image the critic gets the failure notice, no image.
    assert _images(script.requests["critic"][0]) == []
    assert "could not be generated" in _text(script.requests["critic"][0])


# --- measured legibility -------------------------------------------------------------


def test_too_small_text_is_measured_and_fed_back(env):
    script = Sequenced(
        "plot_code", codes=[TINY_PLOT, GOOD_PLOT_A], critics=[NO_CHANGES]
    )
    result = _run("plot", script, rounds=1)
    fix = _text(script.requests["code"][1])
    assert "The smallest text is 4.0 pt at print size" in fix
    assert "minimum of 7 pt" in fix
    assert result["min_font_pt"] >= 7
    assert "font.size'] = 9" in result["source_code"]


def test_a_less_legible_revision_is_discarded(env):
    script = Sequenced(
        "plot_code",
        codes=[GOOD_PLOT_A, TINY_PLOT, TINY_PLOT],
        critics=[changes(1), NO_CHANGES],
    )
    result = _run("plot", script, rounds=2)
    assert len(script.requests["code"]) == 3
    assert "plt.plot([1, 2, 3])" in result["source_code"]
    assert result["description"] == "styled description"
    second = _text(script.requests["critic"][1])
    assert "rendered but was discarded" in second


# --- replay of the recorded run ------------------------------------------------------


@needs_pdflatex
def test_recorded_dimension_error_is_fed_back_with_its_hint(env):
    script = Sequenced(
        "tikz_code", codes=[recorded(1), GOOD_TIKZ], critics=[NO_CHANGES]
    )
    result = _run("diagram", script, rounds=1, renderer="tikz")
    codes = script.requests["code"]
    assert len(codes) == 2
    assert "Dimension too large" in _text(codes[1])
    assert "precomputed points" in _text(codes[1])
    assert result["render_failures"] == 1
    assert result["pdf_bytes"].startswith(b"%PDF-")
    assert result["min_font_pt"] >= 7


@needs_pdflatex
def test_early_good_renders_survive_later_failures(env):
    second = GOOD_TIKZ.replace("Student", "Round one")
    script = Sequenced(
        "tikz_code",
        codes=[GOOD_TIKZ, second, recorded(1), recorded(1), recorded(3), recorded(3)],
        critics=[changes(1), changes(2), changes(3)],
    )
    result = _run("diagram", script, rounds=3, renderer="tikz")
    assert len(script.requests["code"]) == 6
    assert "Round one" in result["source_code"]
    assert result["description"] == "desc-r1"
    assert base64.b64decode(result["base64_img"])[:2] == b"\xff\xd8"
    assert "Detailed Figure Description: desc-r1" in _text(
        script.requests["caption"][0]
    )


def test_tikz_prompt_keeps_coordinates_small():
    from utils.diagram_renderers import get_renderer
    from utils.figure_geometry import PageGeometry, figure_size

    geometry = PageGeometry()
    instructions = get_renderer("tikz").instructions(
        figure_size(geometry, "diagram", "21:9"), geometry
    )
    assert "Dimension too large" in instructions
    assert "precomputed points" in instructions
    assert "x from 0 to 14.0" in instructions
