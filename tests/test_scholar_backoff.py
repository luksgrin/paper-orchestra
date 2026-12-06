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

"""Semantic Scholar request pacing and retries (utils.scholar_utils and the
citation_f1 autorater), against a mocked HTTP layer and a fake clock (no real
sleeping, no network)."""

import pytest
import requests

from utils import llm, scholar_utils as su

TITLE = "Distilling the Knowledge in a Neural Network"
PAPER = {
    "title": TITLE,
    "year": 2015,
    "publicationDate": "2015-03-09",
    "abstract": "An abstract.",
    "authors": [{"name": "Geoffrey Hinton"}],
}


class Clock:
    def __init__(self):
        self.t = 1000.0
        self.sleeps = []

    def now(self):
        return self.t

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.t += seconds


class Rsp:
    def __init__(self, status, data=None, headers=None):
        self.status_code = status
        self._data = data
        self.headers = headers or {}

    def json(self):
        return self._data


@pytest.fixture
def clock(monkeypatch):
    c = Clock()
    monkeypatch.setattr(su, "_now", c.now)
    monkeypatch.setattr(su, "_sleep", c.sleep)
    monkeypatch.setattr(su, "_random", lambda: 0.0)  # no jitter
    su._THROTTLE.reset()
    return c


@pytest.fixture
def http(monkeypatch, clock):
    """Queue of responses (or exceptions); records (time, headers, query)."""
    queue, calls = [], []

    def get(url, headers=None, params=None, timeout=None):
        calls.append((clock.t, dict(headers or {}), params["query"]))
        item = queue.pop(0) if queue else Rsp(200, {"data": [PAPER]})
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(su.requests, "get", get)
    return queue, calls


def ok(*papers):
    return Rsp(200, {"data": list(papers)})


def test_429_then_200_succeeds(http, clock):
    queue, calls = http
    queue += [Rsp(429), ok(PAPER)]
    result = su.s2_lookup(TITLE, 2015, "2024-11")
    assert result.reason == su.FOUND and result.paper == PAPER
    assert len(calls) == 2
    assert calls[1][0] - calls[0][0] == su.RETRY_BASE_DELAY


def test_5xx_and_network_errors_are_retried(http):
    queue, calls = http
    queue += [
        Rsp(503),
        requests.ConnectionError("reset"),
        requests.Timeout(),
        ok(PAPER),
    ]
    assert su.s2_lookup(TITLE).reason == su.FOUND
    assert len(calls) == 4
    # exponential: 2, 4, 8 seconds between attempts
    gaps = [b[0] - a[0] for a, b in zip(calls, calls[1:])]
    assert gaps == [2.0, 4.0, 8.0]


def test_retry_after_is_honored(http):
    queue, calls = http
    queue += [Rsp(429, headers={"Retry-After": "7"}), ok(PAPER)]
    assert su.s2_lookup(TITLE).reason == su.FOUND
    assert calls[1][0] - calls[0][0] == 7.0


def test_gives_up_after_the_bound_and_reports_rate_limited(http, clock):
    queue, calls = http
    queue += [Rsp(429)] * 50
    start = clock.t
    result = su.s2_lookup(TITLE)
    assert result.paper is None and result.reason == su.RATE_LIMITED
    assert "HTTP 429" in result.detail
    # Waits 2, 4, 8, 16, 30, 30, 30 (= 120 s); one more would pass the bound.
    assert len(calls) == 8
    assert clock.t - start <= su.MAX_WAIT_WITHOUT_KEY


def test_server_errors_give_up_as_unavailable(http):
    queue, _ = http
    queue += [Rsp(502)] * 50
    assert su.s2_lookup(TITLE).reason == su.UNAVAILABLE


@pytest.mark.parametrize(
    "response,reason",
    [
        (ok(), su.NO_MATCH),
        (ok({"title": "Something else entirely", "year": 2015}), su.BELOW_THRESHOLD),
        (ok(dict(PAPER, publicationDate="2025-01-02", year=2025)), su.AFTER_CUTOFF),
        (Rsp(404), su.ERROR),
    ],
)
def test_definitive_answers_are_not_retried(http, response, reason):
    queue, calls = http
    queue.append(response)
    result = su.s2_lookup(TITLE, None, "2024-11")
    assert result.paper is None and result.reason == reason
    assert len(calls) == 1


def test_throttle_spacing_without_key(http, clock):
    _, calls = http
    for _ in range(3):
        su.s2_lookup(TITLE)
    gaps = [b[0] - a[0] for a, b in zip(calls, calls[1:])]
    assert gaps == pytest.approx([su.MIN_INTERVAL_WITHOUT_KEY] * 2)
    assert all("X-API-KEY" not in headers for _, headers, _ in calls)


def test_throttle_spacing_with_key(http, clock, monkeypatch):
    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", "dummy-test-value")
    _, calls = http
    for _ in range(3):
        su.s2_lookup(TITLE)
    gaps = [b[0] - a[0] for a, b in zip(calls, calls[1:])]
    assert gaps == pytest.approx([su.MIN_INTERVAL_WITH_KEY] * 2)
    assert all(h.get("X-API-KEY") == "dummy-test-value" for _, h, _ in calls)


def test_with_key_the_bound_is_shorter(http, clock, monkeypatch):
    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", "dummy-test-value")
    queue, _ = http
    queue += [Rsp(429)] * 50
    start = clock.t
    assert su.s2_lookup(TITLE).reason == su.RATE_LIMITED
    assert clock.t - start <= su.MAX_WAIT_WITH_KEY


def test_rate_limit_pushes_back_the_shared_throttle(http, clock):
    queue, calls = http
    queue += [Rsp(429, headers={"Retry-After": "20"})] + [Rsp(429)] * 50
    su.s2_lookup(TITLE)
    # The next request from anyone in the process waits for the backoff too.
    assert su._THROTTLE._next >= calls[-1][0]


# --- citation_f1 autorater -------------------------------------------------


def test_citation_f1_fetch_retries_and_gives_up(http, tmp_path):
    from autoraters.citation_f1 import ReferenceF1V1Evaluator

    queue, calls = http
    hit = Rsp(200, {"total": 1, "data": [{"paperId": "p1", "title": TITLE}]})
    queue += [Rsp(429), Rsp(500), hit]
    ev = ReferenceF1V1Evaluator(log_folder=str(tmp_path), api_key=None)
    assert ev._fetch_paper_id(TITLE) == {
        "fetched_paper_id": "p1",
        "fetched_paper_title": TITLE,
    }
    assert len(calls) == 3

    queue += [Rsp(429)] * 50
    assert ev._fetch_paper_id(TITLE) is None  # bounded: no endless recursion
