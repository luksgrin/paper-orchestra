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

"""Old code vs new code: the SDK must receive identical arguments.

Each test sends the same call through the pre-refactor function (copied in
tests/legacy_reference) and through the new request a migrated call site now
builds, both against the same mocked client, and compares what the client
received. The request shapes mirror the migrated call sites.
"""

import base64
import os
import sys
import types as _pytypes

import pytest

pytest.importorskip("google.genai")
pytest.importorskip("openai")

# The verbatim legacy openai_utils.py imports cv2 without using it; opencv is
# no longer a dependency, so stand in an empty module for that import.
sys.modules.setdefault("cv2", _pytypes.ModuleType("cv2"))

from google.genai import types  # noqa: E402

from tests.conftest import FIGURE_PNG, gemini_response, openai_response  # noqa: E402
from tests.legacy_reference import gemini_utils as old_gemini  # noqa: E402
from tests.legacy_reference import llm_backend_utils as old_router  # noqa: E402
from tests.legacy_reference import openai_utils as old_openai  # noqa: E402
from utils import llm  # noqa: E402
from utils.llm import LLMRequest, Part  # noqa: E402


@pytest.fixture
def both_gemini(monkeypatch, gemini_client):
    monkeypatch.setattr(old_gemini, "_genai_client", gemini_client)
    monkeypatch.setattr(old_gemini.time, "sleep", lambda s: None)
    return gemini_client


@pytest.fixture
def both_openai(monkeypatch, openai_client):
    monkeypatch.setattr(old_openai, "_openai_client", openai_client)
    monkeypatch.setattr(old_openai.time, "sleep", lambda s: None)
    return openai_client


def _calls(mock_method):
    calls = []
    for c in mock_method.call_args_list:
        kwargs = dict(c.kwargs)
        if "contents" in kwargs:
            # The literature agent used to pass plain strings; the SDK turns
            # strings and Part.from_text parts into the same user Content, so
            # compare what the SDK actually sends.
            from google.genai import _transformers

            kwargs["contents"] = _transformers.t_contents(kwargs["contents"])
        calls.append(kwargs)
    return calls


def _compare(mock_method, old_fn, new_fn):
    mock_method.reset_mock()
    old_out = old_fn()
    old_calls = _calls(mock_method)
    mock_method.reset_mock()
    new_out = new_fn()
    new_calls = _calls(mock_method)
    assert len(old_calls) == len(new_calls) == 1
    assert new_calls == old_calls
    assert new_out == old_out


# --- Gemini call shapes ---------------------------------------------------


def test_outline_style_text_parts(both_gemini):
    texts = ["SYSTEM PROMPT", "'idea.md':\nidea", "'template.tex':\nT", "guide"]
    _compare(
        both_gemini.models.generate_content,
        lambda: old_gemini.call_gemini_with_contents(
            contents=[types.Part.from_text(text=t) for t in texts],
            model_name="gemini-3.1-pro-preview",
        ),
        lambda: llm.generate(
            LLMRequest(parts=[Part.text_part(t) for t in texts]),
            model="gemini-3.1-pro-preview",
        ),
    )


def test_section_writing_images_system_temperature(both_gemini):
    both_gemini.models.generate_content.return_value = gemini_response(
        "```latex\nX\n```"
    )
    _compare(
        both_gemini.models.generate_content,
        lambda: old_router.call_llm_with_images(
            prompt="user prompt",
            images=[FIGURE_PNG],
            generation_configs={"system_instruction": "SYS", "temperature": 0.7},
            model_name="gemini-3.1-pro-preview",
            result_parsing_func=old_gemini.parse_gemini_latex_results,
            check_parsed_response_not_none=True,
        ),
        lambda: llm.generate(
            LLMRequest(
                parts=[Part.text_part("user prompt"), Part.image(FIGURE_PNG)],
                system="SYS",
                temperature=0.7,
                parser=llm.parse_gemini_latex_results,
            ),
            model="gemini-3.1-pro-preview",
        ),
    )


def test_refinement_pdf_with_system(both_gemini, tmp_path):
    pdf = tmp_path / "draft.pdf"
    pdf.write_bytes(b"%PDF-1.4 draft")
    both_gemini.models.generate_content.return_value = gemini_response(
        '```json\n{"a": 1}\n```\n```latex\nTEX\n```'
    )
    _compare(
        both_gemini.models.generate_content,
        lambda: old_gemini.call_gemini_with_contents(
            contents=[
                types.Part.from_bytes(
                    data=pdf.read_bytes(), mime_type="application/pdf"
                ),
                types.Part.from_text(text="refine"),
            ],
            generation_configs={"system_instruction": "SYS"},
            model_name="gemini-3.1-pro-preview",
            result_parsing_func=old_gemini.parse_gemini_json_latex_response,
        ),
        lambda: llm.generate(
            LLMRequest(
                parts=[Part.pdf(str(pdf)), Part.text_part("refine")],
                system="SYS",
                parser=llm.parse_gemini_json_latex_response,
            ),
            model="gemini-3.1-pro-preview",
        ),
    )


def test_formatting_review_images(both_gemini):
    _compare(
        both_gemini.models.generate_content,
        lambda: old_gemini.call_gemini_with_images(
            prompt="analyze", images=[FIGURE_PNG], model_name="gemini-3.1-pro-preview"
        ),
        lambda: llm.generate(
            LLMRequest(parts=[Part.text_part("analyze"), Part.image(FIGURE_PNG)]),
            model="gemini-3.1-pro-preview",
        ),
    )


def test_literature_discovery_web_search(both_gemini):
    tool = types.Tool(google_search=types.GoogleSearch())
    _compare(
        both_gemini.models.generate_content,
        lambda: old_gemini.call_gemini_with_contents(
            model_name="gemini-3-flash-preview",
            contents=["find papers"],
            generation_configs={"tools": [tool], "temperature": 0.4},
        ),
        lambda: llm.generate(
            LLMRequest(
                parts=[Part.text_part("find papers")], web_search=True, temperature=0.4
            ),
            model="gemini-3-flash-preview",
        ),
    )


def test_literature_writer_string_contents(both_gemini):
    both_gemini.models.generate_content.return_value = gemini_response("TEX")
    _compare(
        both_gemini.models.generate_content,
        lambda: old_gemini.call_gemini_with_contents(
            model_name="gemini-3.1-pro-preview",
            contents=["Generate", '{"k": 1}'],
            generation_configs={"system_instruction": "WRITER"},
            result_parsing_func=old_gemini.parse_gemini_latex_results,
        ),
        lambda: llm.generate(
            LLMRequest(
                parts=[Part.text_part("Generate"), Part.text_part('{"k": 1}')],
                system="WRITER",
                parser=llm.parse_gemini_latex_results,
            ),
            model="gemini-3.1-pro-preview",
        ),
    )


def test_text_prompt_with_system_and_temperature(both_gemini):
    # agent_review, sxs_lit_review_quality, citation_f1, content_parsing_utils
    _compare(
        both_gemini.models.generate_content,
        lambda: old_gemini.call_gemini_with_text_prompt(
            prompt="review",
            model_name="gemini-3.1-pro-preview",
            generation_configs={"temperature": 0.75, "system_instruction": "REV"},
        ),
        lambda: llm.generate(
            LLMRequest(
                parts=[Part.text_part("review")], system="REV", temperature=0.75
            ),
            model="gemini-3.1-pro-preview",
        ),
    )


def test_caption_with_base64_image(both_gemini):
    both_gemini.models.generate_content.return_value = gemini_response("Caption")
    b64 = base64.b64encode(b"x" * 200).decode()
    _compare(
        both_gemini.models.generate_content,
        lambda: old_gemini.call_gemini_with_contents(
            contents=[
                types.Part.from_text(text="caption it"),
                types.Part.from_bytes(
                    data=base64.b64decode(b64), mime_type="image/jpeg"
                ),
            ],
            model_name="gemini-3.1-pro-preview",
            result_parsing_func=lambda r: r,
            generation_configs={"temperature": 0.5},
            check_parsed_response_not_none=True,
        ),
        lambda: llm.generate(
            LLMRequest(
                parts=[
                    Part.text_part("caption it"),
                    Part.image(data=base64.b64decode(b64), mime_type="image/jpeg"),
                ],
                temperature=0.5,
                parser=llm.identity_parse,
            ),
            model="gemini-3.1-pro-preview",
        ),
    )


def test_lit_review_quality_pdf(both_gemini, tmp_path):
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4 paper")
    _compare(
        both_gemini.models.generate_content,
        lambda: old_router.call_llm_with_pdf(
            pdf_path=str(pdf),
            prompt="Rate this paper.",
            model_name="gemini-3.1-pro-preview",
            system_instruction="SYS",
            temperature=0.0,
        ),
        lambda: llm.generate(
            LLMRequest(
                parts=[Part.pdf(str(pdf)), Part.text_part("Rate this paper.")],
                system="SYS",
                temperature=0.0,
            ),
            model="gemini-3.1-pro-preview",
        ),
    )


def test_image_generation(both_gemini):
    from types import SimpleNamespace as NS

    both_gemini.models.generate_content.return_value = NS(
        candidates=[NS(content=NS(parts=[NS(inline_data=NS(data=b"IMG"))]))]
    )
    _compare(
        both_gemini.models.generate_content,
        lambda: old_gemini.generate_image_with_gemini(
            model_name="gemini-3-pro-image-preview",
            prompt="render",
            aspect_ratio="16:9",
            generation_configs={"system_instruction": "DRAW"},
        ),
        lambda: llm.generate_image(
            "render",
            model="gemini-3-pro-image-preview",
            aspect_ratio="16:9",
            system="DRAW",
        ),
    )


def test_gemini_shim_matches_old(both_gemini):
    from utils import gemini_utils as shim

    _compare(
        both_gemini.models.generate_content,
        lambda: old_gemini.call_gemini_with_text_prompt(
            prompt="p", model_name="gemini-3", generation_configs={"temperature": 0.1}
        ),
        lambda: shim.call_gemini_with_text_prompt(
            prompt="p", model_name="gemini-3", generation_configs={"temperature": 0.1}
        ),
    )


# --- OpenAI call shapes ---------------------------------------------------


def test_openai_images_system_temperature_dropped(both_openai):
    _compare(
        both_openai.chat.completions.create,
        lambda: old_router.call_llm_with_images(
            prompt="user prompt",
            images=[FIGURE_PNG],
            generation_configs={"system_instruction": "SYS", "temperature": 0.7},
            model_name="gpt-5",
        ),
        lambda: llm.generate(
            LLMRequest(
                parts=[Part.text_part("user prompt"), Part.image(FIGURE_PNG)],
                system="SYS",
                temperature=0.7,
            ),
            model="gpt-5",
        ),
    )


def test_openai_text_o_series(both_openai):
    _compare(
        both_openai.chat.completions.create,
        lambda: old_router.call_llm_with_text_prompt(
            prompt="p",
            model_name="o3-mini",
            generation_configs={"system_instruction": "SYS", "temperature": 0.0},
        ),
        lambda: llm.generate(
            LLMRequest(parts=[Part.text_part("p")], system="SYS", temperature=0.0),
            model="o3-mini",
        ),
    )


def test_openai_pdf_fallback_matches_old_router(both_openai, monkeypatch, tmp_path):
    import autoraters.lit_review_quality as lrq
    import utils.pdf_utils as pdf_utils

    monkeypatch.setattr(old_router, "load_paper", lambda p, min_size=100: "PAPER TEXT")
    monkeypatch.setattr(lrq, "load_paper", lambda p, min_size=100: "PAPER TEXT")
    monkeypatch.setattr(pdf_utils, "load_paper", lambda p, min_size=100: "PAPER TEXT")
    pdf = tmp_path / "p.pdf"
    pdf.write_bytes(b"%PDF")
    from utils import llm_backend_utils as shim

    for new_fn in (
        lambda: lrq.rate_single_paper(str(pdf), model_name="gpt-5"),
        lambda: shim.call_llm_with_pdf(
            pdf_path=str(pdf),
            prompt="Rate this paper.",
            model_name="gpt-5",
            system_instruction=lrq.lit_review_quality_system_prompt.format(
                avg_citation_count=58
            ),
            temperature=0.0,
        )["parsed_response"],
    ):
        _compare(
            both_openai.chat.completions.create,
            lambda: old_router.call_llm_with_pdf(
                pdf_path=str(pdf),
                prompt="Rate this paper.",
                model_name="gpt-5",
                system_instruction=lrq.lit_review_quality_system_prompt.format(
                    avg_citation_count=58
                ),
                temperature=0.0,
            )["parsed_response"],
            new_fn,
        )


def test_openai_shim_matches_old(both_openai):
    from utils import openai_utils as shim

    content = [{"type": "text", "text": "x"}]
    _compare(
        both_openai.chat.completions.create,
        lambda: old_openai.call_openai_models_with_content(
            content=content, model_name="gpt-5", system_prompt="S"
        ),
        lambda: shim.call_openai_models_with_content(
            content=content, model_name="gpt-5", system_prompt="S"
        ),
    )


# --- Autorater call sites run end to end against both implementations ----


def _make_pdf(path, text):
    import pymupdf

    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), text)
    doc.save(str(path))
    return str(path)


def test_sxs_paper_quality_openai_matches_old(both_openai, monkeypatch, tmp_path):
    import autoraters.sxs_paper_quality as sxs

    p1 = _make_pdf(tmp_path / "a.pdf", "Paper one")
    p2 = _make_pdf(tmp_path / "b.pdf", "Paper two")
    monkeypatch.setattr(sxs, "load_paper", lambda p, min_size=100: f"TEXT OF {p}")
    prompt_text = "Task: Compare the overall scientific contribution, technical depth, formatting, presentation, and writing quality of these two papers side by side."

    def old_call():
        # The pre-refactor OpenAI branch of rate_sxs_paper_quality, verbatim.
        content = [{"type": "text", "text": "Paper 1 Text:\n" + f"TEXT OF {p1}"}]
        content.append({"type": "text", "text": "Paper 1 Visual Pages:"})
        for b64_img in sxs.get_pdf_page_images_base64(p1, max_pages=15):
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"},
                }
            )
        content.append({"type": "text", "text": "Paper 2 Text:\n" + f"TEXT OF {p2}"})
        content.append({"type": "text", "text": "Paper 2 Visual Pages:"})
        for b64_img in sxs.get_pdf_page_images_base64(p2, max_pages=15):
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"},
                }
            )
        content.append({"type": "text", "text": prompt_text})
        return old_openai.call_openai_models_with_content(
            content=content,
            model_name="gpt-5",
            result_parsing_func=old_router.get_llm_parser("gpt-5", return_json=True),
            check_parsed_response_not_none=True,
            system_prompt=sxs.sxs_paper_quality_system_prompt,
        )["parsed_response"]

    _compare(
        both_openai.chat.completions.create,
        old_call,
        lambda: sxs.rate_sxs_paper_quality(p1, p2, model_name="gpt-5"),
    )


def test_sxs_paper_quality_gemini_matches_old(both_gemini, tmp_path):
    import autoraters.sxs_paper_quality as sxs

    p1, p2 = tmp_path / "a.pdf", tmp_path / "b.pdf"
    p1.write_bytes(b"%PDF one")
    p2.write_bytes(b"%PDF two")
    _compare(
        both_gemini.models.generate_content,
        lambda: old_gemini.call_gemini_with_contents(
            contents=[
                types.Part.from_text(text="Paper 1:"),
                types.Part.from_bytes(data=b"%PDF one", mime_type="application/pdf"),
                types.Part.from_text(text="\n\nPaper 2:"),
                types.Part.from_bytes(data=b"%PDF two", mime_type="application/pdf"),
                types.Part.from_text(
                    text="\n\nTask: Compare the overall scientific contribution, technical depth, formatting, presentation, and writing quality of these two papers side by side."
                ),
            ],
            model_name="gemini-3.1-pro-preview",
            result_parsing_func=old_router.get_llm_parser(
                "gemini-3.1-pro-preview", return_json=True
            ),
            generation_configs={
                "temperature": 0.0,
                "system_instruction": sxs.sxs_paper_quality_system_prompt,
            },
            check_parsed_response_not_none=True,
        )["parsed_response"],
        lambda: sxs.rate_sxs_paper_quality(
            str(p1), str(p2), model_name="gemini-3.1-pro-preview"
        ),
    )
