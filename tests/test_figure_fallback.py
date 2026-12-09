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

GOOD_PLOT_A = "```python\nimport matplotlib.pyplot as plt\nplt.plot([1, 2, 3])\n```"
GOOD_PLOT_B = "```python\nimport matplotlib.pyplot as plt\nplt.bar([1, 2], [3, 1])\n```"
BAD_PLOT = "```python\nimport matplotlib.pyplot as plt\nplt.plot(undefined_name)\n```"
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
        codes=[GOOD_PLOT_A, GOOD_PLOT_B, BAD_PLOT, BAD_PLOT, BAD_PLOT],
        critics=[changes(1), changes(2), changes(3)],
    )
    result = _run("plot", script, rounds=3)

    # Initial + 3 regenerations + 1 repair.
    assert len(script.requests["code"]) == 5
    assert result["render_failures"] == 3
    # The figure is the round-1 render (plot B) with the description it was
    # drawn from, and the caption was written for that description.
    assert "plt.bar" in result["source_code"]
    assert result["pdf_bytes"].startswith(b"%PDF-")
    assert result["description"] == "desc-r1"
    (caption_req,) = script.requests["caption"]
    assert "Detailed Figure Description: desc-r1" in _text(caption_req)
    assert result["caption"] == "Caption for the kept version."
    # After the failed round-2 render, the critic judged the round-1 image
    # against desc-r1, with a note about the failure.
    third = script.requests["critic"][2]
    assert len(_images(third)) == 1
    assert "Detailed Description: desc-r1" in _text(third)
    assert "This is the last version of the figure that rendered" in _text(third)
    assert "NameError" in _text(third)
    # The repair got the failed code and its error.
    repair = _text(script.requests["code"][4])
    assert "The previous code for this plot failed" in repair
    assert "undefined_name" in repair


def test_repair_after_the_last_round_can_save_the_figure(env):
    script = Sequenced(
        "plot_code",
        codes=[GOOD_PLOT_A, BAD_PLOT, GOOD_PLOT_B],
        critics=[changes(1)],
    )
    result = _run("plot", script, rounds=1)
    assert len(script.requests["code"]) == 3  # initial, regeneration, repair
    assert "plt.bar" in result["source_code"]
    assert result["description"] == "desc-r1"
    assert result["render_failures"] == 1


def test_no_changes_needed_ends_the_loop_without_a_repair(env):
    script = Sequenced(
        "plot_code",
        codes=[GOOD_PLOT_A, BAD_PLOT],
        critics=[changes(1), NO_CHANGES, changes(99)],
    )
    result = _run("plot", script, rounds=3)
    assert len(script.requests["critic"]) == 2  # stopped at "No changes needed"
    assert len(script.requests["code"]) == 2  # no repair
    assert "plt.plot([1, 2, 3])" in result["source_code"]
    assert result["description"] == "styled description"


def test_a_figure_that_never_rendered_is_dropped_without_a_caption_call(env):
    script = Sequenced(
        "plot_code",
        codes=[BAD_PLOT] * 4,
        critics=[changes(1), changes(2)],
    )
    result = _run("plot", script, rounds=2)
    assert len(script.requests["code"]) == 4  # initial + 2 + repair
    assert result["base64_img"] is None and result["pdf_bytes"] is None
    assert script.requests["caption"] == []
    # Without a good image the critic gets the failure notice, no image.
    assert _images(script.requests["critic"][0]) == []
    assert "could not be generated" in _text(script.requests["critic"][0])


# --- replay of the recorded run ------------------------------------------------------


@needs_pdflatex
def test_replay_of_the_recorded_tikz_failures_ends_with_the_repaired_diagram(env):
    script = Sequenced(
        "tikz_code",
        codes=[recorded(0), recorded(1), recorded(2), recorded(3), GOOD_TIKZ],
        critics=[changes(1), changes(2), changes(3)],
    )
    result = _run("diagram", script, rounds=3, renderer="tikz")
    codes = script.requests["code"]
    assert len(codes) == 5  # the recorded four, plus one repair
    # The recorded errors are fed back, with the matching hints.
    assert "already defined" in _text(codes[1])
    assert "a \\newcommand reused an existing name" in _text(codes[1])
    assert "Dimension too large" in _text(codes[4])
    assert "exceeded TeX's limit" in _text(codes[4])
    assert result["render_failures"] == 4
    assert result["pdf_bytes"].startswith(b"%PDF-")
    assert result["source_code"].strip().startswith("\\documentclass")
    assert result["description"] == "desc-r3"


@needs_pdflatex
def test_replay_where_early_renders_succeeded_keeps_the_round_one_diagram(env):
    """The sequence the bug report describes: two good renders, then two
    failures. The repair fails too, and the round-1 diagram is kept."""
    script = Sequenced(
        "tikz_code",
        codes=[
            GOOD_TIKZ,
            GOOD_TIKZ.replace("Student", "Round one"),
            recorded(1),
            recorded(3),
            recorded(3),
        ],
        critics=[changes(1), changes(2), changes(3)],
    )
    result = _run("diagram", script, rounds=3, renderer="tikz")
    assert len(script.requests["code"]) == 5
    assert "Round one" in result["source_code"]
    assert result["description"] == "desc-r1"
    assert base64.b64decode(result["base64_img"])[:2] == b"\xff\xd8"
    assert "Detailed Figure Description: desc-r1" in _text(
        script.requests["caption"][0]
    )


def test_tikz_prompt_keeps_coordinates_small():
    from utils.diagram_renderers import get_renderer

    instructions = get_renderer("tikz").instructions
    assert "Dimension too large" in instructions
    assert "scaled units" in instructions
