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

"""Opt-in smoke tests against the real claude and opencode CLIs.

Skipped unless PAPER_ORCHESTRA_LIVE_TESTS=1. They spend subscription quota
(3 small calls per CLI) and need the CLI installed and logged in:

    PAPER_ORCHESTRA_LIVE_TESTS=1 uv run pytest tests/test_agent_cli_live.py -v

Both use the CLI's default model. There is no live test for codex.
"""

import os

import pytest

from tests.conftest import FIGURE_PNG
from utils import llm
from utils.llm import LLMRequest, Part

pytestmark = pytest.mark.skipif(
    os.environ.get("PAPER_ORCHESTRA_LIVE_TESTS") != "1",
    reason="live CLI calls; set PAPER_ORCHESTRA_LIVE_TESTS=1",
)

PDF_PATH = os.path.join(
    os.path.dirname(__file__), "..", "spikes", "agent_cli", "fixtures", "tiny.pdf"
)
BACKENDS = ["claude-code", "opencode"]


@pytest.fixture(autouse=True)
def _fresh_backends():
    # Undo any test that replaced the registered instances.
    for name in BACKENDS:
        llm.registry._instances.pop(name, None)


@pytest.mark.parametrize("backend", BACKENDS)
def test_live_text(backend):
    out = llm.generate(
        LLMRequest(
            parts=[
                Part.text_part(
                    'Return the JSON object {"word": "ok"} in a ```json code block.'
                )
            ]
        ),
        model="default",
        backend=backend,
    )
    assert out["parsed_response"] == {"word": "ok"}


@pytest.mark.parametrize("backend", BACKENDS)
def test_live_pdf_and_png(backend):
    out = llm.generate(
        LLMRequest(
            parts=[
                Part.text_part("Here is a one-page paper:"),
                Part.pdf(PDF_PATH),
                Part.text_part("And a figure:"),
                Part.image(FIGURE_PNG),
                Part.text_part(
                    "Reply with only a JSON object with keys "
                    '"codeword" (the secret codeword in the paper), '
                    '"accuracy" (the CIFAR-100 accuracy it states, a number), '
                    '"legend" (the legend labels of the figure) and '
                    '"best_at_300" (the legend label of the highest curve at '
                    "epoch 300)."
                ),
            ],
            system="You extract facts from documents precisely.",
        ),
        model="default",
        backend=backend,
    )
    parsed = out["parsed_response"]
    assert parsed["codeword"] == "PERIWINKLE-42"
    assert float(parsed["accuracy"]) == pytest.approx(87.3)
    assert "WarmStart-KD (ours)" in parsed["legend"]
    assert parsed["best_at_300"] == "WarmStart-KD (ours)"


@pytest.mark.parametrize("backend", BACKENDS)
def test_live_web_search(backend):
    out = llm.generate(
        LLMRequest(
            parts=[
                Part.text_part(
                    "Search the web for one arXiv paper on knowledge distillation "
                    "for vision transformers. Reply with only a JSON object "
                    '{"title": ..., "url": ...} where url is its arxiv.org/abs URL.'
                )
            ],
            web_search=True,
        ),
        model="default",
        backend=backend,
    )
    parsed = out["parsed_response"]
    assert parsed["title"]
    assert "arxiv.org/abs/" in parsed["url"]
