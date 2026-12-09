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
s2_title_search accepts a match when the title similarity alone is above 70
and the titles agree word for word (see scholar_utils.match_results).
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
        (QUERY, None, True),  # identical
        ("distilling the knowledge in a neural networks", None, True),  # plural
        # Similarity 71, but "neural network" is missing from the match.
        ("distilling the knowledge", None, False),
        ("the knowledge in networks", None, False),  # 70
        # 61: the year (+10) ranks matches; it never lifts one over the line.
        ("teaching a neural network", 2015, False),
        ("teaching a neural networks", 2015, False),  # 60 + 10
    ],
)
def test_s2_title_search_threshold(monkeypatch, candidate, year_hint, accepted):
    result = _search(monkeypatch, candidate.title(), year=2015, year_hint=year_hint)
    assert (result is not None) == accepted


@pytest.mark.parametrize(
    "query,candidate,agree",
    [
        # An acronym or short name before the colon may be added or dropped.
        (
            "Data-Efficient Early Knowledge Distillation for Vision Transformers",
            "DearKD: Data-Efficient Early Knowledge Distillation for Vision Transformers",
            True,
        ),
        (
            "DIST: Knowledge Distillation from a Stronger Teacher",
            "Knowledge Distillation from a Stronger Teacher",
            True,
        ),
        # A trailing plural "s" is ignored.
        ("Toward More Efficient Training", "Towards More Efficient Training", True),
        # A distinguishing word missing on either side is a different work.
        (
            "Tiny ImageNet Visual Recognition Challenge",
            "ImageNet Large Scale Visual Recognition Challenge",
            False,
        ),
        (
            "Knowledge Distillation via Token-level Relationship Graph",
            "Knowledge Distillation via Token-Level Relationship Graph Based on "
            "the Big Data Technologies",
            False,
        ),
        (
            "Critical Learning Periods in Deep Networks",
            "Critical Learning Periods Emerge Even in Deep Linear Networks",
            False,
        ),
    ],
)
def test_titles_agree(query, candidate, agree):
    assert scholar_utils.titles_agree(query, candidate) == agree


def test_year_ranks_matches():
    query = "Knowledge Distillation from a Stronger Teacher"
    results = [
        {"title": "Knowledge distillation from a stronger teacher", "year": 2021},
        {"title": "Knowledge Distillation from a Stronger Teacher.", "year": 2022},
    ]
    found = scholar_utils.match_results(query, 2022, None, results).paper
    assert found["year"] == 2022


def test_match_rule_history_fixture():
    """Real pairs labelled by hand: the current rule accepts none of the
    wrong matches. The old rule's decisions are kept in the fixture only as
    history."""
    import json
    import os

    from tests.conftest import REPO_ROOT

    path = os.path.join(
        REPO_ROOT, "tests", "fixtures", "literature", "match_rule_history.json"
    )
    with open(path, encoding="utf-8") as f:
        pairs = json.load(f)["pairs"]
    from utils.literature_sources import clean_title

    for p in pairs:
        result = scholar_utils.match_results(
            clean_title(p["query"]),
            p["query_year"],
            None,
            [{"title": p["result_title"], "year": p["result_year"]}],
        )
        assert (result.paper is not None) == p["new_rule_accepted"], p["query"]
        if not p["correct_by_hand"]:
            assert result.paper is None, p["query"]
