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

"""The on-disk call cache and the usage-limit stop in utils.llm."""

import glob
import json
import multiprocessing
import os
import threading

import pytest

from tests.conftest import FIGURE_PNG
from utils import llm
from utils.llm import LLMRequest, Part, cache


@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    d = tmp_path / "cache"
    monkeypatch.setenv(llm.CACHE_DIR_ENV_VAR, str(d))
    return d


def _req(text="hello", **kw):
    return LLMRequest(parts=[Part.text_part(text)], **kw)


def _entries(d):
    return sorted(glob.glob(os.path.join(str(d), "*", "*.json")))


def test_no_cache_dir_means_no_caching(fake, tmp_path):
    backend = fake(['{"a": 1}', '{"a": 2}'])
    assert llm.generate(_req(), "m")["parsed_response"] == {"a": 1}
    llm.cache.start_session()
    assert llm.generate(_req(), "m")["parsed_response"] == {"a": 2}
    assert len(backend.calls) == 2


def test_hit_replays_raw_response_and_reparses(fake, cache_dir):
    backend = fake(['```json\n{"a": 1}\n```'])
    first = llm.generate(_req(), "m")
    assert len(_entries(cache_dir)) == 1
    entry = json.load(open(_entries(cache_dir)[0]))
    assert entry["response"] == '```json\n{"a": 1}\n```'
    assert entry["backend"] == "fake" and entry["model"] == "m"

    llm.cache.start_session()  # a resumed run
    second = llm.generate(_req(parser=llm.identity_parse), "m")
    assert len(backend.calls) == 1
    assert first["parsed_response"] == {"a": 1}
    assert second == {
        "raw_response": '```json\n{"a": 1}\n```',
        "parsed_response": '```json\n{"a": 1}\n```',
    }


def test_identical_requests_in_one_session_are_distinct_occurrences(fake, cache_dir):
    backend = fake(['{"n": 1}', '{"n": 2}', '{"n": 3}'])
    got = [llm.generate(_req(), "m")["parsed_response"]["n"] for _ in range(3)]
    assert got == [1, 2, 3]  # e.g. the AgentReview ensemble keeps its variety

    llm.cache.start_session()
    replay = [llm.generate(_req(), "m")["parsed_response"]["n"] for _ in range(3)]
    assert replay == [1, 2, 3]  # replayed one for one, in order
    assert len(backend.calls) == 3


def test_failed_parse_is_not_stored(fake, cache_dir):
    backend = fake(["no json", '{"ok": true}'])
    with pytest.raises(AssertionError):
        llm.generate(_req(), "m")  # the fake backend does not retry
    assert _entries(cache_dir) == []
    llm.cache.start_session()
    assert llm.generate(_req(), "m")["parsed_response"] == {"ok": True}
    assert len(backend.calls) == 2


def test_backend_errors_are_not_stored(fake, cache_dir):
    fake([RuntimeError("boom")])
    with pytest.raises(RuntimeError):
        llm.generate(_req(), "m")
    assert _entries(cache_dir) == []


def test_unchecked_none_parse_is_stored(fake, cache_dir):
    fake(["plain text"])
    out = llm.generate(_req(check_parsed_response_not_none=False), "m")
    assert out["parsed_response"] is None
    assert len(_entries(cache_dir)) == 1


def test_cached_entry_rejected_by_new_parser_triggers_a_call(fake, cache_dir):
    backend = fake(["plain", '{"x": 1}'])
    llm.generate(_req(parser=llm.identity_parse), "m")
    llm.cache.start_session()
    out = llm.generate(_req(), "m")  # JSON parser rejects the cached "plain"
    assert out["parsed_response"] == {"x": 1}
    assert len(backend.calls) == 2


def _key(model="m", backend="fake", **req_kw):
    return cache.fingerprint_key(
        cache.request_fingerprint(backend, model, _req(**req_kw))
    )


def test_key_is_stable_and_ignores_parser_and_retry_settings():
    base = _key()
    assert _key() == base
    assert _key(parser=llm.identity_parse, max_retries=1, base_interval_sec=0) == base
    assert _key(check_parsed_response_not_none=False) == base


@pytest.mark.parametrize(
    "change",
    [
        {"model": "other-model"},
        {"backend": "gemini"},
        {"text": "hello!"},  # a prompt edit
        {"system": "sys"},
        {"temperature": 0.2},
        {"web_search": True},
        {"extra_config": {"k": 1}},
    ],
)
def test_key_changes_with_request_content(change):
    assert _key(**change) != _key()


def test_key_covers_file_bytes_not_paths(tmp_path):
    copy = tmp_path / "copy.png"
    copy.write_bytes(open(FIGURE_PNG, "rb").read())
    other = tmp_path / "other.png"
    other.write_bytes(b"different")

    def key(part):
        return cache.fingerprint_key(
            cache.request_fingerprint("fake", "m", LLMRequest(parts=[part]))
        )

    assert key(Part.image(FIGURE_PNG)) == key(Part.image(str(copy)))
    assert key(Part.image(FIGURE_PNG)) == key(
        Part.image(data=open(FIGURE_PNG, "rb").read())
    )
    assert key(Part.image(FIGURE_PNG)) != key(Part.image(str(other)))
    assert key(Part.image(FIGURE_PNG)) != key(
        Part.image(FIGURE_PNG, mime_type="image/jpeg")
    )


def test_image_generation_is_cached(fake, cache_dir):
    backend = fake(images=["QUJD", "REVG"])
    assert llm.generate_image("draw", "img-model", aspect_ratio="4:3") == "QUJD"
    llm.cache.start_session()
    assert llm.generate_image("draw", "img-model", aspect_ratio="4:3") == "QUJD"
    assert llm.generate_image("draw", "img-model", aspect_ratio="1:1") == "REVG"
    assert len(backend.calls) == 2


def test_failed_image_generation_is_not_stored(fake, cache_dir):
    backend = fake(images=[None, "QUJD"])
    assert llm.generate_image("draw", "img-model") is None
    llm.cache.start_session()
    assert llm.generate_image("draw", "img-model") == "QUJD"
    assert len(backend.calls) == 2


def test_concurrent_threads_writing_the_cache(fake, cache_dir):
    backend = fake(lambda req, model: json.dumps({"t": req.parts[0].text}))
    errors = []

    def worker(i):
        try:
            for j in range(20):
                text = f"q{j % 5}"  # heavy overlap between threads
                out = llm.generate(_req(text), "m")
                assert out["parsed_response"] == {"t": text}
        except Exception as e:  # pragma: no cover - reported below
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    files = _entries(cache_dir)
    # 5 distinct prompts, each requested 32 times: occurrences 0..31.
    assert len(files) == 5 * 32
    for path in files:
        json.load(open(path))  # every file is complete
    assert not glob.glob(os.path.join(str(cache_dir), "*", ".tmp-*"))


def _process_writer(cache_dir, n):
    os.environ[llm.CACHE_DIR_ENV_VAR] = cache_dir
    for i in range(50):
        cache.write_entry("ab" * 32, 0, {"type": "text"}, f"writer {n} round {i}")


def test_concurrent_processes_writing_the_same_entry(tmp_path):
    d = str(tmp_path / "cache")
    ctx = multiprocessing.get_context("spawn")
    procs = [ctx.Process(target=_process_writer, args=(d, n)) for n in range(4)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    assert all(p.exitcode == 0 for p in procs)
    (path,) = glob.glob(os.path.join(d, "*", "*.json"))
    entry = json.load(open(path))  # complete, from one of the writers
    assert entry["response"].startswith("writer ")
    assert not glob.glob(os.path.join(d, "*", ".tmp-*"))


def test_memoize_json(cache_dir):
    calls = []

    def compute():
        calls.append(1)
        return {"title": "T"}

    assert cache.memoize_json("s2", ["T", 2021], compute) == {"title": "T"}
    assert cache.memoize_json("s2", ["T", 2021], compute) == {"title": "T"}
    assert len(calls) == 1
    assert cache.memoize_json("s2", ["missing"], lambda: None) is None


# --- usage limits -----------------------------------------------------------


def test_usage_limit_is_not_retried_and_stops_later_calls(fake, cache_dir):
    backend = fake([llm.UsageLimitError("quota"), '{"a": 1}'])
    with pytest.raises(llm.UsageLimitError):
        llm.generate(_req(), "m")
    assert isinstance(llm.usage_limit_error(), llm.UsageLimitError)
    with pytest.raises(llm.UsageLimitError):
        llm.generate(_req("another"), "m")  # fails fast, backend not called
    with pytest.raises(llm.UsageLimitError):
        llm.generate_image("draw", "img")
    assert len(backend.calls) == 1
    llm.reset_usage_limit()
    assert llm.generate(_req("another"), "m")["parsed_response"] == {"a": 1}


def test_usage_limit_is_not_retried_by_the_api_backends(gemini_client, sleeps):
    pytest.importorskip("google.genai")
    gemini_client.models.generate_content.side_effect = llm.UsageLimitError("cap")
    with pytest.raises(llm.UsageLimitError):
        llm.generate(_req(), "gemini-3")
    assert gemini_client.models.generate_content.call_count == 1
    assert sleeps == []
