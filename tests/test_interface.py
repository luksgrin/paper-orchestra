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

"""Backend resolution, capability checks, missing-SDK errors, lazy imports."""

import os
import subprocess
import sys

import pytest

from tests.conftest import REPO_ROOT
from utils import llm
from utils.llm import LLMRequest, Part
from utils.llm.backends.fake_backend import FakeBackend


# --- resolution -----------------------------------------------------------


@pytest.mark.parametrize(
    "model, expected",
    [
        ("gemini-3.1-pro-preview", "gemini"),
        ("gemini-3-flash-preview", "gemini"),
        ("gemini-3-pro-image-preview", "gemini"),
        ("gpt-5", "openai"),
        ("GPT-4o", "openai"),
        ("o1-preview", "openai"),
        ("o3-mini", "openai"),
        ("some-other-model", "gemini"),
    ],
)
def test_heuristic_resolution(model, expected):
    assert llm.resolve_backend_name(model) == expected


def test_env_var_overrides_heuristic(monkeypatch):
    monkeypatch.setenv(llm.BACKEND_ENV_VAR, "openai")
    assert llm.resolve_backend_name("gemini-3.1-pro-preview") == "openai"


def test_explicit_backend_overrides_env(monkeypatch):
    monkeypatch.setenv(llm.BACKEND_ENV_VAR, "openai")
    assert llm.resolve_backend_name("gpt-5", backend="gemini") == "gemini"


def test_blank_env_var_is_ignored(monkeypatch):
    monkeypatch.setenv(llm.BACKEND_ENV_VAR, "  ")
    assert llm.resolve_backend_name("gpt-5") == "openai"


def test_explicit_backend_parameter_routes_call():
    backend = FakeBackend(["hello"], name="other-fake")
    llm.register_backend("other-fake", backend)
    try:
        req = LLMRequest(parts=[Part.text_part("x")], parser=llm.identity_parse)
        out = llm.generate(req, "gemini-3.1-pro-preview", backend="other-fake")
    finally:
        llm.unregister_backend("other-fake")
    assert out == {"raw_response": "hello", "parsed_response": "hello"}
    assert backend.calls[0].model == "gemini-3.1-pro-preview"


def test_unknown_backend_is_a_clear_error(monkeypatch):
    monkeypatch.setenv(llm.BACKEND_ENV_VAR, "nope")
    with pytest.raises(ValueError, match="Unknown LLM backend 'nope'.*gemini"):
        llm.generate(LLMRequest(parts=[Part.text_part("x")]), "gemini-3")


def test_register_backend_accepts_a_class():
    llm.register_backend("cls-fake", FakeBackend)
    try:
        assert isinstance(llm.get_backend("cls-fake"), FakeBackend)
    finally:
        llm.unregister_backend("cls-fake")


def test_builtin_capabilities():
    assert llm.get_backend("gemini").capabilities == {
        "pdf",
        "image_in",
        "web_search",
        "image_gen",
    }
    assert llm.get_backend("openai").capabilities == {"image_in"}
    assert llm.supports("pdf", "gemini-3.1-pro-preview")
    assert not llm.supports("pdf", "gpt-5")


# --- capability errors ----------------------------------------------------


@pytest.mark.parametrize(
    "request_kwargs, missing",
    [
        ({"parts": [Part.pdf(data=b"%PDF")]}, "pdf"),
        ({"parts": [Part.image(data=b"img", mime_type="image/png")]}, "image_in"),
        ({"parts": [Part.text_part("x")], "web_search": True}, "web_search"),
    ],
)
def test_capability_error(fake, request_kwargs, missing):
    backend = fake(["unused"], capabilities=set())
    with pytest.raises(llm.CapabilityError, match=missing):
        llm.generate(LLMRequest(**request_kwargs), "any-model")
    assert backend.calls == []  # refused before the backend is called


def test_openai_rejects_web_search_and_pdf_before_any_call(openai_client):
    with pytest.raises(llm.CapabilityError, match="web_search"):
        llm.generate(LLMRequest(parts=[Part.text_part("x")], web_search=True), "gpt-5")
    with pytest.raises(llm.CapabilityError, match="pdf"):
        llm.generate(LLMRequest(parts=[Part.pdf(data=b"%PDF")]), "gpt-5")
    openai_client.chat.completions.create.assert_not_called()


def test_image_generation_capability_error(fake):
    fake([], capabilities={"pdf"})
    with pytest.raises(llm.CapabilityError, match="cannot generate images"):
        llm.generate_image("draw", "any-model")


def test_part_validation():
    with pytest.raises(ValueError):
        Part.image()  # neither path nor data
    with pytest.raises(ValueError):
        Part(kind="audio", text="x")
    assert Part.pdf(data=b"x").mime_type == "application/pdf"


# --- missing SDKs ---------------------------------------------------------


def test_missing_gemini_sdk_names_the_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "google.genai", None)
    with pytest.raises(llm.BackendUnavailableError, match=r"paper-orchestra\[gemini\]"):
        llm.generate(LLMRequest(parts=[Part.text_part("x")]), "gemini-3.1-pro-preview")


def test_missing_openai_sdk_names_the_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "openai", None)
    with pytest.raises(llm.BackendUnavailableError, match=r"paper-orchestra\[openai\]"):
        llm.generate(LLMRequest(parts=[Part.text_part("x")]), "gpt-5")


def test_missing_sdk_is_not_retried(monkeypatch, sleeps):
    monkeypatch.setitem(sys.modules, "google.genai", None)
    with pytest.raises(llm.BackendUnavailableError):
        llm.generate(LLMRequest(parts=[Part.text_part("x")]), "gemini-3")
    assert sleeps == []


def test_missing_api_key_raises_value_error_without_retry(sleeps):
    pytest.importorskip("google.genai")
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        llm.generate(LLMRequest(parts=[Part.text_part("x")]), "gemini-3")
    assert sleeps == []


def test_imports_succeed_without_any_sdk():
    """Importing the interface, every agent, the autoraters and the CLI must
    not import google-genai or openai (checked in a clean interpreter where
    both are blocked)."""
    code = r"""
import sys
class Block:
    def find_spec(self, name, path=None, target=None):
        if name == "openai" or name.startswith("openai.") or name.startswith("google.genai"):
            raise ImportError("blocked " + name)
sys.meta_path.insert(0, Block())
import utils.llm, paper_writing_cli
import methods.agents.outline_agent, methods.agents.section_writing_agent
import methods.agents.content_refinement_agent, methods.agents.literature_review_agent
import methods.agents.plotting_agent, methods.paper_writer, methods.paper_writer_with_plotting
import utils.paper_banana_utils, utils.gemini_utils, utils.openai_utils, utils.llm_backend_utils
import autoraters.agent_review, autoraters.lit_review_quality, autoraters.sxs_paper_quality
import autoraters.sxs_lit_review_quality
import importlib.util
if importlib.util.find_spec("joblib"):  # ships with the `eval` extra
    import autoraters.citation_f1
bad = [m for m in sys.modules if m == "openai" or m.startswith(("openai.", "google.genai"))]
assert not bad, bad
print("IMPORTS-OK")
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": REPO_ROOT},
    )
    assert "IMPORTS-OK" in result.stdout, result.stderr
