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

import os
import sys
from types import SimpleNamespace
from unittest import mock

import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from utils import llm  # noqa: E402
from utils import literature_sources, scholar_utils  # noqa: E402
from utils.llm import retry as llm_retry  # noqa: E402
from utils.llm.backends import gemini_backend, openai_backend  # noqa: E402
from utils.llm.backends.fake_backend import FakeBackend  # noqa: E402

FIXTURE_DIR = os.path.join(REPO_ROOT, "tests", "fixtures", "synthetic_paper")
RAW_MATERIALS = os.path.join(FIXTURE_DIR, "raw_materials")
FIGURE_PNG = os.path.join(RAW_MATERIALS, "figures", "accuracy_vs_epochs.png")
TEMPLATE_DIR = os.path.join(REPO_ROOT, "templates", "iclr2025")


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    """No backend override, no credentials, no real sleeping, fresh clients."""
    for var in (
        llm.BACKEND_ENV_VAR,
        llm.CACHE_DIR_ENV_VAR,
        "PAPER_ORCHESTRA_CONFIG_JSON",
        "SOURCE_DATE_EPOCH",
        "_PAPER_ORCHESTRA_SET_SOURCE_DATE_EPOCH",
        "FORCE_SOURCE_DATE",
        "GEMINI_API_KEY",
        "OPENAI_API_KEY",
        "VERTEX_AI_PROJECT",
        "VERTEX_AI_LOCATION",
        "SEMANTIC_SCHOLAR_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)
    sleeps = []
    monkeypatch.setattr(llm_retry, "_sleep", sleeps.append)
    monkeypatch.setattr(scholar_utils, "_sleep", sleeps.append)
    scholar_utils.reset_throttles()
    literature_sources.reset_state()

    # No real HTTP from the metadata sources: tests that need responses
    # replace requests.get themselves (the opt-in live tests restore it).
    def _no_network(*args, **kwargs):
        raise RuntimeError("network access is disabled in tests")

    monkeypatch.setattr(scholar_utils.requests, "get", _no_network)
    # The venue lookup by title finds nothing unless a test says otherwise
    # (test_venue_resolution.py exercises the real functions).
    for name in literature_sources.VENUE_LOOKUPS:
        monkeypatch.setitem(literature_sources.VENUE_LOOKUPS, name, lambda title: [])
    monkeypatch.setattr(gemini_backend, "_sleep", sleeps.append)
    monkeypatch.setattr(gemini_backend, "_genai_client", None)
    monkeypatch.setattr(openai_backend, "_openai_client", None)
    llm.reset_usage_limit()
    llm.cache.start_session()
    llm.set_max_concurrency(None)
    # The built-in defaults, activated so that a paper-orchestra.toml in the
    # current directory cannot leak into the tests.
    from utils.config import OrchestraConfig, activate

    activate(OrchestraConfig())
    yield sleeps
    llm.reset_usage_limit()


def install_sources(monkeypatch, lookup, names=None):
    """Replaces the metadata sources (all, or ``names``) with ``lookup``:
    (title, year, cutoff) -> scholar_utils.S2Lookup."""
    for name in names or literature_sources.SOURCE_NAMES:
        monkeypatch.setitem(literature_sources.LOOKUPS, name, lookup)


@pytest.fixture
def sleeps(_isolate):
    return _isolate


@pytest.fixture
def fake(monkeypatch):
    """Installs a FakeBackend as the backend for every call; returns a factory."""
    installed = []

    def install(responses=None, images=None, capabilities=None):
        backend = FakeBackend(responses, images=images, capabilities=capabilities)
        llm.register_backend("fake", backend)
        monkeypatch.setenv(llm.BACKEND_ENV_VAR, "fake")
        installed.append(backend)
        return backend

    yield install
    llm.unregister_backend("fake")


def gemini_response(text):
    return SimpleNamespace(text=text)


def openai_response(text):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))]
    )


@pytest.fixture
def gemini_client(monkeypatch):
    """A mocked google-genai client installed in the Gemini backend."""
    client = mock.MagicMock()
    client.models.generate_content.return_value = gemini_response('{"ok": 1}')
    monkeypatch.setattr(gemini_backend, "_genai_client", client)
    return client


@pytest.fixture
def openai_client(monkeypatch):
    """A mocked OpenAI client installed in the OpenAI backend."""
    client = mock.MagicMock()
    client.chat.completions.create.return_value = openai_response('{"ok": 1}')
    monkeypatch.setattr(openai_backend, "_openai_client", client)
    return client
