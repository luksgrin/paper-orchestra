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

"""The stdlib fuzzy title match that replaced `thefuzz.fuzz.ratio`.

The expected scores were produced by thefuzz 0.22.1 (rapidfuzz 3.14.7);
s2_title_search accepts a match when the score (+10 for a matching year) is
strictly above 70.
"""

from types import SimpleNamespace

import pytest

from utils import scholar_utils
from utils.scholar_utils import fuzz_ratio, s2_title_search

QUERY = "distilling the knowledge in a neural network"

# (candidate title, thefuzz.fuzz.ratio(QUERY, candidate))
THEFUZZ_SCORES = [
    ("distilling the knowledge in a network", 91),
    ("distilling the knowledge", 71),
    ("the knowledge in networks", 70),
    ("distilling the knowledg", 69),
    ("teaching a neural network", 61),
    ("teaching a neural networks", 60),
    ("neural network knowledge transfer", 49),
]


@pytest.mark.parametrize("candidate,expected", THEFUZZ_SCORES)
def test_fuzz_ratio_matches_thefuzz(candidate, expected):
    assert fuzz_ratio(QUERY, candidate) == expected
    assert fuzz_ratio(candidate, QUERY) == expected


def test_fuzz_ratio_edge_cases():
    assert fuzz_ratio("", "") == 100
    assert fuzz_ratio("", "abc") == 0
    assert fuzz_ratio("abc", "abc") == 100
    assert fuzz_ratio("abc", "xyz") == 0
    # thefuzz rounds with Python's round(): 2*1/4 = 50.0, 2*2/7 = 57.14 -> 57.
    assert fuzz_ratio("ab", "ac") == 50
    assert fuzz_ratio("abc", "abde") == 57


def _search(monkeypatch, title, year=None, year_hint=None):
    data = [{"title": title, "year": year}]
    rsp = SimpleNamespace(status_code=200, json=lambda: {"data": data})
    monkeypatch.setattr(scholar_utils.requests, "get", lambda *a, **k: rsp)
    return s2_title_search(QUERY, year_hint=year_hint)


@pytest.mark.parametrize(
    "candidate,year_hint,accepted",
    [
        ("distilling the knowledge", None, True),  # 71
        ("the knowledge in networks", None, False),  # 70
        ("teaching a neural network", 2015, True),  # 61 + 10
        ("teaching a neural networks", 2015, False),  # 60 + 10
    ],
)
def test_s2_title_search_threshold(monkeypatch, candidate, year_hint, accepted):
    result = _search(monkeypatch, candidate.title(), year=2015, year_hint=year_hint)
    assert (result is not None) == accepted
