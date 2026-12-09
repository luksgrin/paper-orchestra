# Copyright 2026 Google LLC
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

import warnings
import os
import random
import re
import requests
import threading
import time
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from typing import Any, List, Dict, Union, Optional
import datetime

from dotenv import load_dotenv  # type: ignore

cur_dir = os.path.dirname(os.path.realpath(__file__))
load_dotenv(os.path.join(cur_dir, "../.env"))
S2_API_KEY = os.environ.get("SEMANTIC_SCHOLAR_API_KEY")
# Never print the key itself, only whether one is configured.
print(f"Semantic Scholar API key: {'set' if S2_API_KEY else 'not set'}")


# --- FUZZY MATCHING ---


def _lcs_length(a: str, b: str) -> int:
    """Length of the longest common subsequence of a and b (by code point)."""
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for ch in a:
        cur = [0]
        for j, other in enumerate(b):
            cur.append(prev[j] + 1 if ch == other else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def fuzz_ratio(s1: str, s2: str) -> int:
    """Similarity of two strings as an integer from 0 to 100.

    Drop-in replacement for `thefuzz.fuzz.ratio` (rapidfuzz's normalized Indel
    similarity, rounded with Python's round()): the Indel distance is
    len(s1) + len(s2) - 2 * LCS, normalized by len(s1) + len(s2). No
    preprocessing is applied, as in thefuzz.
    """
    lensum = len(s1) + len(s2)
    if lensum == 0:
        return 100
    dist = lensum - 2 * _lcs_length(s1, s2)
    return int(round(100 * (1.0 - dist / lensum)))


# --- SEMANTIC SCHOLAR REQUESTS: PACING AND RETRIES ---

S2_SEARCH_URL = "https://api.semanticscholar.org/graph/v1/paper/search"

# Pacing between requests from this process. With a key, Semantic Scholar
# allows 1 request/second. Without one, requests share a pool with every
# unauthenticated client in the world and are rejected with 429 whenever that
# pool is busy, whatever our own rate; pacing then only keeps us polite, and
# the retries below do the real work.
MIN_INTERVAL_WITH_KEY = 1.1
MIN_INTERVAL_WITHOUT_KEY = 1.5

# Retries on 429, 5xx and network errors: exponential backoff from
# RETRY_BASE_DELAY, capped at RETRY_MAX_DELAY per wait, with up to 50% jitter;
# a Retry-After header, when sent, sets the wait instead. A lookup gives up
# once its total time would exceed the bound below.
RETRY_BASE_DELAY = 2.0
RETRY_MAX_DELAY = 30.0
MAX_WAIT_WITH_KEY = 60.0
MAX_WAIT_WITHOUT_KEY = 120.0

# Indirections so that tests can use a fake clock.
_sleep = time.sleep
_now = time.monotonic
_random = random.random


def _api_key() -> Optional[str]:
    return os.environ.get("SEMANTIC_SCHOLAR_API_KEY") or None


class _Throttle:
    """Process-wide request spacing shared by all threads. A rate-limited
    request also pushes back the next slot, so other threads back off too."""

    def __init__(self):
        self._lock = threading.Lock()
        self._next = None

    def reset(self):
        with self._lock:
            self._next = None

    def wait(self, interval: float) -> None:
        with self._lock:
            now = _now()
            start = now if self._next is None else max(now, self._next)
            self._next = start + interval
        if start > now:
            _sleep(start - now)

    def defer(self, until: float) -> None:
        with self._lock:
            if self._next is None or until > self._next:
                self._next = until


_THROTTLES: Dict[str, _Throttle] = {}
_THROTTLES_LOCK = threading.Lock()


def throttle_for(host: str) -> _Throttle:
    """The process-wide throttle of one host (each host is paced separately)."""
    with _THROTTLES_LOCK:
        return _THROTTLES.setdefault(host, _Throttle())


def reset_throttles() -> None:
    with _THROTTLES_LOCK:
        for throttle in _THROTTLES.values():
            throttle.reset()


S2_HOST = "api.semanticscholar.org"
_THROTTLE = throttle_for(S2_HOST)


def _retry_after_seconds(headers) -> Optional[float]:
    value = (headers or {}).get("Retry-After")
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value)
        now = datetime.datetime.now(when.tzinfo or datetime.timezone.utc)
        return max(0.0, (when - now).total_seconds())
    except (TypeError, ValueError):
        return None


@dataclass
class S2Response:
    status: str  # "ok", "rate_limited", "unavailable" or "error"
    data: Any = None  # parsed JSON (or the text, with parse="text") when "ok"
    detail: str = ""
    attempts: int = 0


# A generic User-Agent; no contact details are sent to any service.
USER_AGENT = "paper-orchestra/0.1 (literature metadata lookup)"


def http_get(
    url: str,
    params: Dict[str, Any],
    *,
    host: str,
    interval: float,
    max_total_wait: float,
    headers: Optional[Dict[str, str]] = None,
    timeout: float = 10,
    parse: str = "json",
    give_up: Optional[Any] = None,
) -> S2Response:
    """GET with per-host pacing and bounded retries.

    Requests to ``host`` are spaced ``interval`` seconds apart process-wide.
    Retries 429, 5xx and network errors with exponential backoff and jitter
    (or Retry-After) until ``max_total_wait``; any other non-200 status is
    final. ``give_up(response)`` may return a reason to stop retrying a 429
    at once (e.g. a daily budget). Never raises for HTTP or network failures.
    """
    throttle = throttle_for(host)
    headers = {"User-Agent": USER_AGENT, **(headers or {})}
    start = _now()
    attempt = 0
    while True:
        attempt += 1
        throttle.wait(interval)
        retry_after = None
        try:
            rsp = requests.get(url, headers=headers, params=params, timeout=timeout)
        except (requests.ConnectionError, requests.Timeout) as e:
            status, last = None, f"network error ({type(e).__name__})"
        else:
            status = rsp.status_code
            if status == 200:
                if parse == "text":
                    return S2Response("ok", rsp.text, attempts=attempt)
                try:
                    return S2Response("ok", rsp.json(), attempts=attempt)
                except ValueError:
                    return S2Response("error", None, "invalid JSON", attempt)
            if status != 429 and status < 500:
                return S2Response("error", None, f"HTTP {status}", attempt)
            if status == 429 and give_up is not None:
                reason = give_up(rsp)
                if reason:
                    return S2Response("rate_limited", None, reason, attempt)
            retry_after = _retry_after_seconds(getattr(rsp, "headers", None))
            last = f"HTTP {status}"

        if retry_after is not None:
            delay = retry_after
        else:
            delay = min(RETRY_MAX_DELAY, RETRY_BASE_DELAY * 2 ** (attempt - 1))
            delay *= 1 + 0.5 * _random()
        now = _now()
        if now - start + delay > max_total_wait:
            kind = "rate_limited" if status == 429 else "unavailable"
            return S2Response(
                kind,
                None,
                f"{last} after {attempt} attempts in {now - start:.0f}s",
                attempt,
            )
        throttle.defer(now + delay)


def s2_get(
    url: str,
    params: Dict[str, Any],
    timeout: float = 10,
    max_total_wait: Optional[float] = None,
    api_key: Optional[str] = None,
) -> S2Response:
    """GET a Semantic Scholar endpoint with pacing and bounded retries (see
    http_get). The key (``api_key``, else SEMANTIC_SCHOLAR_API_KEY) is sent
    only as a header and never logged."""
    key = api_key or _api_key()
    if max_total_wait is None:
        max_total_wait = MAX_WAIT_WITH_KEY if key else MAX_WAIT_WITHOUT_KEY
    return http_get(
        url,
        params,
        host=S2_HOST,
        interval=MIN_INTERVAL_WITH_KEY if key else MIN_INTERVAL_WITHOUT_KEY,
        max_total_wait=max_total_wait,
        headers={"X-API-KEY": key} if key else {},
        timeout=timeout,
    )


# --- SEMANTIC SCHOLAR TITLE SEARCH ---

S2_SEARCH_FIELDS = (
    "title,authors,venue,year,abstract,citationCount,journal,publicationDate,"
    "externalIds,url"
)
MATCH_THRESHOLD = 70  # title similarity must be above this (see match_results)

# Lookup outcomes (S2Lookup.reason).
FOUND = "found"
RATE_LIMITED = "rate_limited"
UNAVAILABLE = "unavailable"
NO_MATCH = "no_match"
BELOW_THRESHOLD = "below_threshold"
AFTER_CUTOFF = "after_cutoff"
ERROR = "error"


@dataclass
class S2Lookup:
    paper: Optional[Dict]
    reason: str
    detail: str = ""


def _is_date_valid(p_date, p_year, cutoff_str):
    if not cutoff_str:
        return True
    try:
        c_year, c_month = map(int, cutoff_str.split("-"))
        cutoff_dt = datetime.datetime(c_year, c_month, 1)
        if p_date:
            try:
                p_dt = datetime.datetime.strptime(p_date, "%Y-%m-%d")
                return p_dt < cutoff_dt
            except ValueError:
                pass
        if p_year:
            if p_year < c_year:
                return True
            if p_year == c_year and c_month > 1:
                return True
            return False
        return True
    except Exception:
        return True


def s2_lookup(
    title_query: str, year_hint: int = None, cutoff_date: str = None
) -> S2Lookup:
    """Finds the Semantic Scholar record for a title, with the reason when
    there is none. A search that returns no acceptable result is final (not
    retried); only rate limiting, server errors and network errors are."""
    try:
        rsp = s2_get(
            S2_SEARCH_URL,
            params={"query": title_query, "limit": 3, "fields": S2_SEARCH_FIELDS},
        )
        if rsp.status != "ok":
            return S2Lookup(None, rsp.status, rsp.detail)
        results = (rsp.data or {}).get("data") or []
        lookup = match_results(title_query, year_hint, cutoff_date, results)
        if lookup.paper is not None:
            lookup.paper.setdefault("source", "semantic_scholar")
        return lookup
    except Exception as e:
        print(f"      ⚠️ S2 Error for '{title_query}': {e}")
        return S2Lookup(None, ERROR, str(e))


_STOPWORDS = {
    "a", "an", "the", "of", "for", "in", "on", "and", "to", "with", "via",
    "by", "is", "are", "from", "at", "as", "or", "do", "does", "be",
}  # fmt: skip


def _title_words(title: str) -> set:
    """Content words of a title, lowercased, with a plural "s" dropped."""
    words = re.findall(r"[a-z0-9]+", title.lower())
    return {
        w[:-1] if len(w) > 3 and w.endswith("s") else w
        for w in words
        if w not in _STOPWORDS
    }


def _core_title(title: str) -> str:
    """The part of "Prefix: Rest" that names the work: Rest when the prefix
    is an acronym or short name (at most two words, "DearKD: ..."), else the
    part before the colon (a subtitle follows). Other titles are unchanged."""
    parts = [p.strip() for p in title.split(":")]
    if len(parts) != 2:
        return title
    head, tail = parts
    return tail if len(head.split()) <= 2 else head


def titles_agree(query: str, candidate: str) -> bool:
    """Every content word of each title's core appears in the other title.
    Rejects a match that drops a distinguishing word ("Tiny ImageNet ..." vs
    "ImageNet Large Scale ...") or adds one ("... Based on the Big Data
    Technologies"), while allowing an acronym prefix or a subtitle."""
    q_words, c_words = _title_words(query), _title_words(candidate)
    return _title_words(_core_title(query)) <= c_words and (
        _title_words(_core_title(candidate)) <= q_words
    )


def match_results(
    title_query: str, year_hint: Optional[int], cutoff_date: Optional[str], results
) -> S2Lookup:
    """The acceptance rule shared by every metadata source. A result matches
    when its title similarity alone is above MATCH_THRESHOLD and the titles
    agree word for word (titles_agree); among the matches published before
    the cutoff, the highest similarity wins, +10 when the year equals the
    hint (the year ranks matches, it never makes one). Results are dicts with
    title, year and publicationDate."""
    if not results:
        return S2Lookup(None, NO_MATCH, "no search results")

    best_match = None
    best_rank = -1
    excluded = False  # a match published after the cutoff
    best_seen = (0, None)

    for r in results:
        if not r.get("title"):
            continue
        ratio = fuzz_ratio(title_query.lower(), r["title"].lower())
        if ratio > best_seen[0]:
            best_seen = (ratio, r["title"])
        if ratio <= MATCH_THRESHOLD or not titles_agree(title_query, r["title"]):
            continue
        if not _is_date_valid(r.get("publicationDate"), r.get("year"), cutoff_date):
            excluded = True
            continue
        rank = ratio + (10 if year_hint and r.get("year") == year_hint else 0)
        if rank > best_rank:
            best_rank = rank
            best_match = r

    if best_match is not None:
        return S2Lookup(best_match, FOUND)
    if excluded:
        return S2Lookup(None, AFTER_CUTOFF, f"published after {cutoff_date}")
    if best_seen[1] is None:
        return S2Lookup(None, NO_MATCH, "no titled results")
    return S2Lookup(
        None,
        BELOW_THRESHOLD,
        f"best: {best_seen[1]!r} (similarity {best_seen[0]})",
    )


def s2_title_search(
    title_query: str, year_hint: int = None, cutoff_date: str = None
) -> Optional[Dict]:
    """The matching Semantic Scholar record, or None (see s2_lookup)."""
    return s2_lookup(title_query, year_hint, cutoff_date).paper
