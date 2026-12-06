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

"""The literature agent's Semantic Scholar enrichment: per-reason drop counts,
the stop after repeated rate limits, and caching of successes only. The
lookup itself is faked (see test_scholar_backoff.py for the request layer)."""

from tests.conftest import install_sources
from utils import llm, scholar_utils as su

PAPER = {
    "title": "Distilling the Knowledge in a Neural Network",
    "year": 2015,
    "publicationDate": "2015-03-09",
    "abstract": "An abstract.",
    "authors": [{"name": "Geoffrey Hinton"}],
}
TITLE = PAPER["title"]


def test_enrichment_drop_reasons_are_counted_and_logged(tmp_path, monkeypatch, capsys):
    import methods.agents.literature_review_agent as lit

    outcomes = {
        "Found Paper": su.S2Lookup(dict(PAPER, title="Found Paper"), su.FOUND),
        "Limited Paper": su.S2Lookup(None, su.RATE_LIMITED, "HTTP 429"),
        "Missing Paper": su.S2Lookup(None, su.NO_MATCH),
        "Fuzzy Paper": su.S2Lookup(None, su.BELOW_THRESHOLD),
        "Late Paper": su.S2Lookup(None, su.AFTER_CUTOFF),
        "Late Cached Paper": su.S2Lookup(
            dict(PAPER, title="Late Cached Paper", publicationDate="2025-02-01"),
            su.FOUND,
        ),
        "Bare Paper": su.S2Lookup(
            dict(PAPER, title="Bare Paper", abstract=""), su.FOUND
        ),
    }
    lookups = []

    def fake_lookup(title, year, cutoff):
        lookups.append(title)
        return outcomes[title]

    install_sources(monkeypatch, fake_lookup, ["arxiv"])
    candidates = [{"title": t, "year": 2015, "reason": "r"} for t in outcomes]
    # Repeats: of a found paper, of a final miss (not re-queried) and of a
    # rate-limited one (queried again).
    candidates += [
        {"title": "Found Paper", "year": 2015, "reason": "r"},
        {"title": "Missing Paper", "year": 2015, "reason": "r"},
        {"title": "Limited Paper", "year": 2015, "reason": "r"},
    ]

    agent = lit.HybridLiteratureAgent(
        idea_path="none",
        experimental_log_path="none",
        latex_template_path="none",
        conference_guidelines_path="none",
        output_dir=str(tmp_path / "lit"),
        model_name="m",
        discovery_model_name="m",
        literature_sources=["arxiv"],
    )
    monkeypatch.setattr(agent, "_process_search_task_google", lambda *a: candidates)
    registry = {}
    agent._execute_tasks_in_parallel(
        [{"section": "Intro", "focus": "kd"}], {}, registry, set(), "2024-11"
    )

    assert list(registry) == ["foundpaper"]
    assert agent.enrichment_counts == {
        "added": 1,
        su.RATE_LIMITED: 2,
        su.NO_MATCH: 1,
        su.BELOW_THRESHOLD: 1,
        su.AFTER_CUTOFF: 2,
        "no_abstract": 1,
        "duplicate": 2,
    }
    assert lookups.count("Missing Paper") == 1
    assert lookups.count("Limited Paper") == 2
    out = capsys.readouterr().out
    assert "10 candidates, 1 added, 9 dropped" in out
    assert "rate-limited after retries: 2" in out
    assert "dropped [no_abstract]: Bare Paper" in out
    assert "SEMANTIC_SCHOLAR_API_KEY" in out


def test_stops_querying_after_consecutive_rate_limits(tmp_path, monkeypatch, capsys):
    import methods.agents.literature_review_agent as lit

    monkeypatch.setenv(llm.CACHE_DIR_ENV_VAR, str(tmp_path / ".llm_cache"))
    # A cached success from an earlier run is still used after the stop.
    llm.cache.memoize_json(
        "semantic_scholar",
        ["arxiv_title_search", "Cached Paper", 2015, "2024-11"],
        lambda: dict(PAPER, title="Cached Paper"),
    )
    lookups = []

    def fake_lookup(title, year, cutoff):
        lookups.append(title)
        return su.S2Lookup(None, su.RATE_LIMITED, "HTTP 429")

    install_sources(monkeypatch, fake_lookup, ["arxiv"])
    n = lit.MAX_CONSECUTIVE_RATE_LIMITED
    titles = [f"Limited {i}" for i in range(n + 2)] + ["Cached Paper"]
    candidates = [{"title": t, "year": 2015, "reason": "r"} for t in titles]
    agent = lit.HybridLiteratureAgent(
        idea_path="none",
        experimental_log_path="none",
        latex_template_path="none",
        conference_guidelines_path="none",
        output_dir=str(tmp_path / "lit"),
        model_name="m",
        discovery_model_name="m",
        literature_sources=["arxiv"],
    )
    monkeypatch.setattr(agent, "_process_search_task_google", lambda *a: candidates)
    registry = {}
    agent._execute_tasks_in_parallel(
        [{"section": "Intro", "focus": "kd"}], {}, registry, set(), "2024-11"
    )
    assert lookups == titles[:n]
    assert agent.enrichment_counts == {su.RATE_LIMITED: n, "skipped": 2, "added": 1}
    assert list(registry) == ["cachedpaper"]
    out = capsys.readouterr().out
    assert "skipping its remaining uncached lookups" in out
    assert f"{n + 2} candidates are missing" in out


def test_misses_are_not_cached_successes_are(tmp_path, monkeypatch):
    import methods.agents.literature_review_agent as lit

    monkeypatch.setenv(llm.CACHE_DIR_ENV_VAR, str(tmp_path / ".llm_cache"))
    replies = [su.S2Lookup(None, su.RATE_LIMITED), su.S2Lookup(PAPER, su.FOUND)]
    calls = []

    def fake_lookup(*a):
        calls.append(a)
        return replies[min(len(calls) - 1, 1)]

    install_sources(monkeypatch, fake_lookup, ["arxiv"])
    agent = lit.HybridLiteratureAgent(
        idea_path="none",
        experimental_log_path="none",
        latex_template_path="none",
        conference_guidelines_path="none",
        output_dir=str(tmp_path / "lit"),
        model_name="m",
        discovery_model_name="m",
        literature_sources=["arxiv"],
    )
    cand = {"title": TITLE, "year": 2015, "reason": "r"}
    task = {"section": "Intro"}
    assert (
        agent._enrich_and_register_paper(cand, task, {}, "2024-11") == su.RATE_LIMITED
    )
    assert agent._enrich_and_register_paper(cand, task, {}, "2024-11") == "added"
    assert agent._enrich_and_register_paper(cand, task, {}, "2024-11") == "added"
    assert len(calls) == 2  # the third came from the cache
