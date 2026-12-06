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

"""Request translation and retry behavior of the API backends (SDK clients
mocked; no network, no keys)."""

import base64

import pytest

from tests.conftest import FIGURE_PNG, gemini_response, openai_response
from utils import llm
from utils.llm import LLMRequest, Part

PNG_BYTES = open(FIGURE_PNG, "rb").read()


# --- Gemini ---------------------------------------------------------------


@pytest.fixture
def genai_types():
    return pytest.importorskip("google.genai").types


def test_gemini_translation_full(gemini_client, genai_types):
    types = genai_types
    req = LLMRequest(
        parts=[
            Part.text_part("hello"),
            Part.image(FIGURE_PNG),
            Part.image(data=b"jpegbytes", mime_type="image/jpeg"),
            Part.pdf(data=b"%PDF-1.4 fake"),
        ],
        system="be terse",
        temperature=0.3,
        web_search=True,
    )
    out = llm.generate(req, "gemini-3.1-pro-preview")
    assert out == {"raw_response": '{"ok": 1}', "parsed_response": {"ok": 1}}

    kwargs = gemini_client.models.generate_content.call_args.kwargs
    assert kwargs["model"] == "gemini-3.1-pro-preview"
    assert kwargs["contents"] == [
        types.Part.from_text(text="hello"),
        types.Part.from_bytes(data=PNG_BYTES, mime_type="image/png"),
        types.Part.from_bytes(data=b"jpegbytes", mime_type="image/jpeg"),
        types.Part.from_bytes(data=b"%PDF-1.4 fake", mime_type="application/pdf"),
    ]
    assert kwargs["config"] == types.GenerateContentConfig(
        system_instruction="be terse",
        temperature=0.3,
        tools=[types.Tool(google_search=types.GoogleSearch())],
    )


def test_gemini_minimal_request_sends_empty_config(gemini_client, genai_types):
    llm.generate(LLMRequest(parts=[Part.text_part("hi")]), "gemini-3")
    kwargs = gemini_client.models.generate_content.call_args.kwargs
    assert kwargs["config"] == genai_types.GenerateContentConfig()


def test_gemini_image_mime_default_is_png(gemini_client, genai_types, tmp_path):
    odd = tmp_path / "figure.bmpx"
    odd.write_bytes(b"xx")
    llm.generate(LLMRequest(parts=[Part.image(str(odd))]), "gemini-3")
    part = gemini_client.models.generate_content.call_args.kwargs["contents"][0]
    assert part.inline_data.mime_type == "image/png"


def test_gemini_parser_selection(gemini_client, genai_types):
    gemini_client.models.generate_content.return_value = gemini_response(
        "```latex\n\\section{A}\n```"
    )
    out = llm.generate(
        LLMRequest(parts=[Part.text_part("x")], parser=llm.parse_gemini_latex_results),
        "gemini-3",
    )
    assert out["parsed_response"] == "\\section{A}"


def test_gemini_retries_with_backoff_then_succeeds(gemini_client, genai_types, sleeps):
    gemini_client.models.generate_content.side_effect = [
        RuntimeError("503 unavailable"),
        RuntimeError("503 unavailable"),
        RuntimeError("503 unavailable"),
        gemini_response('{"a": 2}'),
    ]
    out = llm.generate(LLMRequest(parts=[Part.text_part("x")]), "gemini-3")
    assert out["parsed_response"] == {"a": 2}
    assert gemini_client.models.generate_content.call_count == 4
    assert sleeps == [5, 10]  # no wait after the first failure


def test_gemini_gives_up_after_max_retries(gemini_client, genai_types, sleeps):
    gemini_client.models.generate_content.side_effect = RuntimeError("boom")
    with pytest.raises(RuntimeError, match="boom"):
        llm.generate(LLMRequest(parts=[Part.text_part("x")]), "gemini-3")
    assert gemini_client.models.generate_content.call_count == 5
    assert sleeps == [5, 10, 20]


@pytest.mark.parametrize(
    "message",
    [
        "400 Bad Request: something",
        "error code: 400",
        "400 INVALID_ARGUMENT. request too large",
        "The input token count exceeds the maximum number of tokens allowed",
    ],
)
def test_gemini_does_not_retry_bad_request(gemini_client, genai_types, sleeps, message):
    gemini_client.models.generate_content.side_effect = RuntimeError(message)
    with pytest.raises(RuntimeError):
        llm.generate(LLMRequest(parts=[Part.text_part("x")]), "gemini-3")
    assert gemini_client.models.generate_content.call_count == 1
    assert sleeps == []


def test_gemini_retries_unparseable_and_empty_responses(gemini_client, genai_types):
    gemini_client.models.generate_content.side_effect = [
        gemini_response(None),
        gemini_response("no json here"),
        gemini_response('{"b": 3}'),
    ]
    out = llm.generate(LLMRequest(parts=[Part.text_part("x")]), "gemini-3")
    assert out["parsed_response"] == {"b": 3}
    assert gemini_client.models.generate_content.call_count == 3


def test_gemini_no_check_returns_none_parse(gemini_client, genai_types):
    gemini_client.models.generate_content.return_value = gemini_response("plain")
    out = llm.generate(
        LLMRequest(parts=[Part.text_part("x")], check_parsed_response_not_none=False),
        "gemini-3",
    )
    assert out == {"raw_response": "plain", "parsed_response": None}
    assert gemini_client.models.generate_content.call_count == 1


def _image_response(data: bytes):
    from types import SimpleNamespace as NS

    return NS(
        candidates=[
            NS(content=NS(parts=[NS(inline_data=None), NS(inline_data=NS(data=data))]))
        ]
    )


def test_gemini_image_generation(gemini_client, genai_types, tmp_path):
    types = genai_types
    gemini_client.models.generate_content.return_value = _image_response(b"PNGDATA")
    save_path = str(tmp_path / "out" / "img.png")
    b64 = llm.generate_image(
        "draw a box",
        "gemini-3-pro-image-preview",
        aspect_ratio="4:3",
        system="you draw",
        save_path=save_path,
    )
    assert base64.b64decode(b64) == b"PNGDATA"
    assert open(save_path, "rb").read() == b"PNGDATA"
    kwargs = gemini_client.models.generate_content.call_args.kwargs
    assert kwargs["model"] == "gemini-3-pro-image-preview"
    assert kwargs["contents"] == [types.Part.from_text(text="draw a box")]
    assert kwargs["config"] == types.GenerateContentConfig(
        temperature=0.7,
        candidate_count=1,
        response_modalities=["IMAGE"],
        image_config=types.ImageConfig(aspect_ratio="4:3", image_size="1k"),
        system_instruction="you draw",
    )


def test_gemini_image_generation_failures_return_none(
    gemini_client, genai_types, sleeps
):
    from types import SimpleNamespace as NS

    gemini_client.models.generate_content.side_effect = [
        NS(candidates=[]),  # no image: next attempt, no wait
        RuntimeError("500"),
        RuntimeError("500"),
        RuntimeError("500"),
        RuntimeError("500"),
    ]
    assert llm.generate_image("x", "gemini-3-pro-image-preview") is None
    assert gemini_client.models.generate_content.call_count == 5
    assert sleeps == [5, 10, 20]


# --- OpenAI ---------------------------------------------------------------


def test_openai_translation(openai_client):
    req = LLMRequest(
        parts=[
            Part.text_part("hello"),
            Part.image(FIGURE_PNG),
            Part.image(data=b"raw", mime_type="image/webp"),
        ],
        system="be terse",
        temperature=0.7,
    )
    out = llm.generate(req, "gpt-5")
    assert out == {"raw_response": '{"ok": 1}', "parsed_response": {"ok": 1}}
    kwargs = openai_client.chat.completions.create.call_args.kwargs
    png_b64 = base64.b64encode(PNG_BYTES).decode()
    assert kwargs == {
        "model": "gpt-5",
        "messages": [
            {"role": "system", "content": "be terse"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "hello"},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{png_b64}"},
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/webp;base64,"
                            + base64.b64encode(b"raw").decode()
                        },
                    },
                ],
            },
        ],
    }  # temperature is not sent


def test_openai_o_series_uses_developer_role_and_no_system_when_absent(openai_client):
    llm.generate(LLMRequest(parts=[Part.text_part("x")], system="rules"), "o3-mini")
    messages = openai_client.chat.completions.create.call_args.kwargs["messages"]
    assert messages[0] == {"role": "developer", "content": "rules"}
    llm.generate(LLMRequest(parts=[Part.text_part("x")]), "gpt-5")
    messages = openai_client.chat.completions.create.call_args.kwargs["messages"]
    assert [m["role"] for m in messages] == ["user"]


def test_openai_image_mime_default_is_jpeg(openai_client, tmp_path):
    odd = tmp_path / "figure.bmpx"
    odd.write_bytes(b"xx")
    llm.generate(LLMRequest(parts=[Part.image(str(odd))]), "gpt-5")
    content = openai_client.chat.completions.create.call_args.kwargs["messages"][0][
        "content"
    ]
    assert content[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_openai_uses_its_own_default_json_parser(openai_client):
    # Only parse_openai_json_results has the bare-array fallback.
    openai_client.chat.completions.create.return_value = openai_response(
        "result: [1, 2,]"
    )
    out = llm.generate(LLMRequest(parts=[Part.text_part("x")]), "gpt-5")
    assert out["parsed_response"] == [1, 2]


def test_openai_retries_every_error_including_400(openai_client, sleeps):
    openai_client.chat.completions.create.side_effect = RuntimeError("400 Bad Request")
    with pytest.raises(RuntimeError):
        llm.generate(LLMRequest(parts=[Part.text_part("x")]), "gpt-5")
    assert openai_client.chat.completions.create.call_count == 5
    assert sleeps == [5, 10, 20]


def test_openai_missing_key(sleeps):
    pytest.importorskip("openai")
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        llm.generate(LLMRequest(parts=[Part.text_part("x")]), "gpt-5")
    assert sleeps == []
