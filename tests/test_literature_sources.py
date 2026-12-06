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

"""Keyless paper-metadata sources (arXiv, OpenAlex), the source chain, the
BibTeX they produce and the [literature] config section.

Source parsing runs on real responses recorded from the services
(tests/fixtures/literature/); HTTP is mocked and the clock is fake.
"""

import json
import os
import shutil

import pytest

from tests.conftest import REPO_ROOT, install_sources
from utils import literature_sources as ls
from utils import llm
from utils import scholar_utils as su

FIXTURES = os.path.join(REPO_ROOT, "tests", "fixtures", "literature")
HINTON = "Distilling the Knowledge in a Neural Network"


def fixture(name):
    with open(os.path.join(FIXTURES, name), encoding="utf-8") as f:
        return f.read()


class Clock:
    def __init__(self):
        self.t = 1000.0

    def now(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds


class Rsp:
    def __init__(self, status, text="", headers=None):
        self.status_code = status
        self.text = text
        self.headers = headers or {}

    def json(self):
        return json.loads(self.text)


@pytest.fixture
def http(monkeypatch):
    """Queue of responses; records (time, url, params, headers)."""
    clock = Clock()
    monkeypatch.setattr(su, "_now", clock.now)
    monkeypatch.setattr(su, "_sleep", clock.sleep)
    monkeypatch.setattr(su, "_random", lambda: 0.0)
    su.reset_throttles()
    queue, calls = [], []

    def get(url, headers=None, params=None, timeout=None):
        calls.append((clock.t, url, dict(params or {}), dict(headers or {})))
        return queue.pop(0)

    monkeypatch.setattr(su.requests, "get", get)
    return queue, calls


# --- arXiv ------------------------------------------------------------------


def test_parse_arxiv_feed():
    rec = ls.parse_arxiv_feed(fixture("arxiv_hinton2015.xml"))[0]
    assert rec["title"] == HINTON
    assert [a["name"] for a in rec["authors"]] == [
        "Geoffrey Hinton",
        "Oriol Vinyals",
        "Jeff Dean",
    ]
    assert rec["year"] == 2015 and rec["publicationDate"] == "2015-03-09"
    assert rec["abstract"].startswith("A very simple way to improve")
    assert rec["citationCount"] is None  # arXiv has no counts: unknown, not 0
    assert rec["externalIds"]["ArXiv"] == "1503.02531"
    assert rec["url"] == "https://arxiv.org/abs/1503.02531"
    assert rec["source"] == "arxiv" and rec["venueType"] == "preprint"


def test_arxiv_phrase_search_then_paced(http):
    queue, calls = http
    queue += [Rsp(200, fixture("arxiv_hinton2015.xml"))] * 2
    for _ in range(2):
        result = ls.arxiv_lookup(HINTON, 2015, "2024-11")
        assert result.reason == su.FOUND and result.paper["title"] == HINTON
    assert calls[0][2]["search_query"] == f'ti:"{HINTON}"'
    assert calls[1][0] - calls[0][0] == pytest.approx(ls.ARXIV_INTERVAL)
    assert "@" not in calls[0][3]["User-Agent"]  # no contact details


def test_arxiv_falls_back_to_all_words_then_reports_no_match(http):
    queue, calls = http
    queue += [Rsp(200, fixture("arxiv_no_results.xml"))] * 2
    result = ls.arxiv_lookup("Learning to Grow Pretrained Models (LiGO)", 2023)
    assert result.reason == su.NO_MATCH
    assert calls[0][2]["search_query"] == 'ti:"Learning to Grow Pretrained Models"'
    assert calls[1][2]["search_query"] == (
        "ti:Learning AND ti:Grow AND ti:Pretrained AND ti:Models"
    )


def test_arxiv_id_in_candidate_title_is_looked_up_directly(http):
    queue, calls = http
    queue.append(Rsp(200, fixture("arxiv_hinton2015.xml")))
    result = ls.arxiv_lookup(f"{HINTON} (arXiv 1503.02531)", 2015)
    assert result.reason == su.FOUND
    assert calls[0][2] == {"id_list": "1503.02531", "max_results": 1}


# --- OpenAlex ---------------------------------------------------------------------


def test_reconstruct_abstract():
    assert ls.reconstruct_abstract({"world": [1], "hello": [0], "again": [2]}) == (
        "hello world again"
    )
    assert ls.reconstruct_abstract(None) == ""


def test_parse_openalex_preprint_and_conference_paper():
    hinton = json.loads(fixture("openalex_hinton2015.json"))["results"][0]
    rec = ls.parse_openalex_work(hinton)
    assert rec["title"] == HINTON and rec["citationCount"] > 30000
    assert rec["abstract"].startswith("A very simple way to improve")
    assert rec["externalIds"] == {
        "ArXiv": "1503.02531",
        "DOI": "10.48550/arxiv.1503.02531",
    }
    assert rec["venueType"] == "preprint" and rec["citationCountSource"] == "openalex"

    review = json.loads(fixture("openalex_knowledge_review_cvpr.json"))["results"][0]
    rec = ls.parse_openalex_work(review)
    assert rec["venueType"] == "conference"
    assert "Computer Vision and Pattern Recognition" in rec["venue"]
    assert rec["externalIds"]["DOI"] == "10.1109/cvpr46437.2021.00497"


def test_openalex_lookup_found(http):
    queue, calls = http
    queue.append(Rsp(200, fixture("openalex_hinton2015.json")))
    result = ls.openalex_lookup(HINTON, 2015, "2024-11")
    assert result.reason == su.FOUND and result.paper["source"] == "openalex"
    assert calls[0][2]["search"] == HINTON


def test_openalex_daily_budget_is_not_retried_and_stops_further_calls(http):
    queue, calls = http
    # Body shape from the OpenAlex docs ("reason": "daily_budget").
    queue.append(Rsp(429, '{"error": "Too many requests", "reason": "daily_budget"}'))
    first = ls.openalex_lookup(HINTON)
    second = ls.openalex_lookup(HINTON)
    assert first.reason == second.reason == su.RATE_LIMITED
    assert "daily budget" in first.detail
    assert len(calls) == 1


def test_openalex_per_second_429_is_retried(http):
    queue, calls = http
    queue += [
        Rsp(429, '{"error": "rate limited"}'),
        Rsp(200, fixture("openalex_hinton2015.json")),
    ]
    assert ls.openalex_lookup(HINTON, 2015).reason == su.FOUND
    assert len(calls) == 2


# --- the chain ------------------------------------------------------------------


def _rec(title, source, **kw):
    rec = {
        "title": title,
        "year": 2015,
        "publicationDate": "2015-03-09",
        "abstract": "An abstract.",
        "authors": [{"name": "Geoffrey Hinton"}],
        "citationCount": 10,
        "externalIds": {},
        "source": source,
    }
    rec.update(kw)
    return rec


def test_default_order_depends_on_the_key(monkeypatch):
    assert ls.default_order() == ["arxiv", "openalex"]
    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", "dummy-test-value")
    assert ls.default_order() == ["semantic_scholar", "arxiv", "openalex"]
    assert ls.resolve_order(["openalex"]) == ["openalex"]


def _scripted(monkeypatch, answers):
    """answers: source -> S2Lookup (or callable); records calls in order."""
    calls = []
    for name in ls.SOURCE_NAMES:

        def lookup(title, year, cutoff, name=name):
            calls.append(name)
            answer = answers.get(name, su.S2Lookup(None, su.NO_MATCH))
            return answer() if callable(answer) else answer

        monkeypatch.setitem(ls.LOOKUPS, name, lookup)
    return calls


def test_chain_with_key_falls_back_from_rate_limited_semantic_scholar(monkeypatch):
    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", "dummy-test-value")
    calls = _scripted(
        monkeypatch,
        {
            "semantic_scholar": su.S2Lookup(None, su.RATE_LIMITED, "HTTP 429"),
            "arxiv": su.S2Lookup(_rec(HINTON, "arxiv"), su.FOUND),
        },
    )
    result = ls.SourceChain().find(HINTON, 2015, "2024-11")
    assert result.paper["source"] == "arxiv"
    assert calls == ["semantic_scholar", "arxiv"]
    assert [a[:2] for a in result.attempts] == [
        ("semantic_scholar", su.RATE_LIMITED),
        ("arxiv", su.FOUND),
    ]


def test_chain_without_key_never_asks_semantic_scholar(monkeypatch):
    calls = _scripted(
        monkeypatch,
        {"openalex": su.S2Lookup(_rec(HINTON, "openalex"), su.FOUND)},
    )
    chain = ls.SourceChain()
    assert chain.find(HINTON, 2015).paper["source"] == "openalex"
    assert calls == ["arxiv", "openalex"]
    assert chain.stats == {("arxiv", su.NO_MATCH): 1, ("openalex", su.FOUND): 1}


def test_chain_reason_prefers_transient_outcomes(monkeypatch):
    _scripted(
        monkeypatch,
        {
            "arxiv": su.S2Lookup(None, su.NO_MATCH),
            "openalex": su.S2Lookup(None, su.RATE_LIMITED),
        },
    )
    assert ls.SourceChain().find(HINTON).reason == su.RATE_LIMITED


def test_rejected_record_falls_through_to_the_next_source(monkeypatch):
    _scripted(
        monkeypatch,
        {
            "arxiv": su.S2Lookup(_rec(HINTON, "arxiv", abstract=""), su.FOUND),
            "openalex": su.S2Lookup(_rec(HINTON, "openalex"), su.FOUND),
        },
    )

    def accept(rec):
        return None if rec.get("abstract") else ls.NO_ABSTRACT

    result = ls.SourceChain().find(HINTON, accept=accept)
    assert result.paper["source"] == "openalex"
    assert result.attempts[0][:2] == ("arxiv", ls.NO_ABSTRACT)


def test_arxiv_record_gets_openalex_count_by_doi(monkeypatch, http):
    queue, calls = http
    _scripted(
        monkeypatch,
        {
            "arxiv": su.S2Lookup(
                _rec(
                    HINTON,
                    "arxiv",
                    citationCount=None,
                    externalIds={"ArXiv": "1503.02531"},
                ),
                su.FOUND,
            )
        },
    )
    queue.append(Rsp(200, '{"cited_by_count": 31803}'))
    paper = ls.SourceChain().find(HINTON).paper
    assert paper["citationCount"] == 31803
    assert paper["citationCountSource"] == "openalex"
    assert calls[0][1].endswith("/works/doi:10.48550/arxiv.1503.02531")


def test_missing_count_stays_unknown(monkeypatch, http):
    queue, _ = http
    _scripted(
        monkeypatch,
        {
            "arxiv": su.S2Lookup(
                _rec(HINTON, "arxiv", citationCount=None, externalIds={"ArXiv": "1"}),
                su.FOUND,
            )
        },
    )
    queue.append(Rsp(404, "{}"))
    paper = ls.SourceChain().find(HINTON).paper
    assert paper["citationCount"] is None and paper.get("citationCountSource") is None


def test_cache_keys_include_the_source(monkeypatch, tmp_path):
    monkeypatch.setenv(llm.CACHE_DIR_ENV_VAR, str(tmp_path / ".llm_cache"))
    calls = _scripted(
        monkeypatch,
        {
            "arxiv": su.S2Lookup(_rec(HINTON, "arxiv"), su.FOUND),
            "openalex": su.S2Lookup(_rec(HINTON, "openalex"), su.FOUND),
        },
    )
    assert ls.SourceChain(["arxiv"]).find(HINTON).paper["source"] == "arxiv"
    assert ls.SourceChain(["arxiv"]).find(HINTON).paper["source"] == "arxiv"
    assert calls == ["arxiv"]  # the second came from the cache
    # Another order does not replay the arXiv entry.
    assert ls.SourceChain(["openalex"]).find(HINTON).paper["source"] == "openalex"
    assert calls == ["arxiv", "openalex"]
    tags = sorted(os.listdir(tmp_path / ".llm_cache"))
    assert tags == ["semantic_scholar"]  # one namespace, keys tagged per source


def test_semantic_scholar_keeps_its_old_cache_key(monkeypatch, tmp_path):
    monkeypatch.setenv(llm.CACHE_DIR_ENV_VAR, str(tmp_path / ".llm_cache"))
    old = _rec(HINTON, None)
    del old["source"]
    llm.cache.memoize_json(
        "semantic_scholar", ["s2_title_search", HINTON, 2015, "2024-11"], lambda: old
    )
    calls = _scripted(monkeypatch, {})
    paper = ls.SourceChain(["semantic_scholar"]).find(HINTON, 2015, "2024-11").paper
    assert paper["source"] == "semantic_scholar" and calls == []


def test_source_is_switched_off_after_repeated_rate_limits(monkeypatch):
    calls = _scripted(monkeypatch, {"arxiv": su.S2Lookup(None, su.RATE_LIMITED)})
    chain = ls.SourceChain(["arxiv"], max_consecutive_rate_limited=2)
    reasons = [chain.find(f"T{i}").reason for i in range(4)]
    assert reasons == [su.RATE_LIMITED, su.RATE_LIMITED, ls.SKIPPED, ls.SKIPPED]
    assert calls == ["arxiv", "arxiv"]
    assert "arXiv" in chain.notices[0]


# --- the literature agent: provenance, duplicates, counts -------------------------


def _agent(tmp_path, order=None):
    import methods.agents.literature_review_agent as lit

    return lit.HybridLiteratureAgent(
        idea_path="none",
        experimental_log_path="none",
        latex_template_path="none",
        conference_guidelines_path="none",
        output_dir=str(tmp_path / "lit"),
        model_name="m",
        discovery_model_name="m",
        literature_sources=order,
    )


def test_preprint_and_published_versions_collapse(monkeypatch, tmp_path, capsys):
    review = "Distilling Knowledge via Knowledge Review"
    answers = {
        # The candidate list names the paper twice: the arXiv preprint, and
        # the CVPR version under a different (longer) candidate title.
        review: su.S2Lookup(
            _rec(
                review,
                "arxiv",
                externalIds={"ArXiv": "2104.09044"},
                venueType="preprint",
            ),
            su.FOUND,
        ),
        f"{review} (CVPR 2021)": su.S2Lookup(
            _rec(
                "Distilling Knowledge via Knowledge Review.",
                "openalex",
                externalIds={
                    "ArXiv": "2104.09044",
                    "DOI": "10.1109/cvpr46437.2021.00497",
                },
                venueType="conference",
                venue="CVPR",
            ),
            su.FOUND,
        ),
    }
    install_sources(monkeypatch, lambda title, year, cutoff: answers[title])
    agent = _agent(tmp_path, ["arxiv"])
    registry = {}
    task = {"section": "Related Work"}
    assert (
        agent._enrich_and_register_paper(
            {"title": review, "year": 2021}, task, registry, "2024-11"
        )
        == "added"
    )
    assert (
        agent._enrich_and_register_paper(
            {"title": f"{review} (CVPR 2021)", "year": 2021}, task, registry, "2024-11"
        )
        == "duplicate"
    )
    (paper,) = registry.values()
    assert paper.source == "arxiv" and paper.arxiv_id == "2104.09044"
    assert "[arXiv]" in capsys.readouterr().out


def test_drop_summary_counts_per_source(monkeypatch, tmp_path, capsys):
    answers = {
        "arxiv": {"A": su.S2Lookup(_rec("A paper", "arxiv"), su.FOUND)},
        "openalex": {"B": su.S2Lookup(_rec("B paper", "openalex"), su.FOUND)},
    }

    def make(name):
        return lambda title, year, cutoff: answers[name].get(
            title, su.S2Lookup(None, su.NO_MATCH)
        )

    for name in ("arxiv", "openalex"):
        monkeypatch.setitem(ls.LOOKUPS, name, make(name))
    agent = _agent(tmp_path, ["arxiv", "openalex"])
    candidates = [{"title": t, "year": 2015, "reason": "r"} for t in ("A", "B", "C")]
    monkeypatch.setattr(agent, "_process_search_task_google", lambda *a: candidates)
    agent._execute_tasks_in_parallel(
        [{"section": "Intro", "focus": "kd"}], {}, {}, set(), "2024-11"
    )
    out = capsys.readouterr().out
    assert "3 candidates, 2 added, 1 dropped" in out
    assert "per source: arXiv: no_match: 2, found: 1" in out
    assert "per source: OpenAlex: found: 1, no_match: 1" in out


def test_unknown_citation_count_reaches_the_writer_as_null(monkeypatch, tmp_path):
    install_sources(
        monkeypatch,
        lambda *a: su.S2Lookup(
            _rec(HINTON, "arxiv", citationCount=None, externalIds={}), su.FOUND
        ),
    )
    agent = _agent(tmp_path, ["arxiv"])
    registry = {}
    agent._enrich_and_register_paper(
        {"title": HINTON, "year": 2015}, {"section": "I"}, registry, None
    )
    (paper,) = registry.values()
    assert paper.citation_count is None
    payload = paper.model_dump(
        include=__import__(
            "methods.agents.literature_review_agent", fromlist=["_WRITER_FIELDS"]
        )._WRITER_FIELDS
    )
    assert payload["citation_count"] is None and "source" not in payload


# --- BibTeX ---------------------------------------------------------------------------


def _paper(**kw):
    from methods.agents.literature_review_agent import PaperData

    base = dict(
        citation_key="Hinton2015DistillingKnowledge",
        title=HINTON,
        authors=["Geoffrey Hinton", "Oriol Vinyals", "Jeff Dean"],
        venue="arXiv",
        year=2015,
        abstract="x",
        citation_count=None,
        found_in_section="Intro",
        reason="r",
    )
    base.update(kw)
    return PaperData(**base)


def test_bibtex_entry_types_and_escaping():
    from utils.bibtex import bibtex_entry, latex_escape

    assert latex_escape("Data & Models: 100% {fast} $x_1$ #1 ~") == (
        r"Data \& Models: 100\% fast \$x\_1\$ \#1 \textasciitilde{}"
    )
    preprint = bibtex_entry(
        _paper(
            source="arxiv",
            venue_type="preprint",
            arxiv_id="1503.02531",
            url="https://arxiv.org/abs/1503.02531",
        )
    )
    assert preprint.startswith("@misc{Hinton2015DistillingKnowledge,")
    assert "howpublished={arXiv preprint arXiv:1503.02531}" in preprint
    assert "eprint={1503.02531}" in preprint and "archivePrefix={arXiv}" in preprint
    conf = bibtex_entry(
        _paper(title="Training & testing", venue="CVPR", venue_type="conference")
    )
    assert conf.startswith("@inproceedings{") and "booktitle={CVPR}" in conf
    assert r"title={Training \& testing}" in conf
    journal = bibtex_entry(
        _paper(journal="JMLR", volume="15", pages="1--30", venue="JMLR")
    )
    assert journal.startswith("@article{") and "journal={JMLR}" in journal
    assert "volume={15}" in journal and "pages={1--30}" in journal
    unknown = bibtex_entry(_paper(venue="", source="openalex"))
    assert unknown.startswith("@misc{")


def test_bibtex_matches_the_old_format_for_semantic_scholar_records():
    """Without special characters, S2-style records give the same text the
    pre-refactor generator wrote."""
    from utils.bibtex import bibtex_entry

    p = _paper(venue="ICML", journal=None, volume=None, pages=None, citation_count=5)
    assert bibtex_entry(p) == (
        "@inproceedings{Hinton2015DistillingKnowledge,\n"
        f"  title={{{HINTON}}},\n"
        "  author={Geoffrey Hinton and Oriol Vinyals and Jeff Dean},\n"
        "  booktitle={ICML},\n"
        "  year={2015}\n"
        "}"
    )


@pytest.mark.skipif(
    not (shutil.which("pdflatex") and shutil.which("bibtex")),
    reason="needs pdflatex and bibtex",
)
@pytest.mark.parametrize(
    "template,bst",
    [("iclr2025", "iclr2025_conference"), ("cvpr2025", "ieeenat_fullname")],
)
def test_generated_bibtex_compiles_with_the_bundled_styles(tmp_path, template, bst):
    from utils.bibtex import bibtex_entry
    from utils.pdf_utils import compile_latex

    papers = [
        _paper(
            source="arxiv",
            venue_type="preprint",
            arxiv_id="1503.02531",
            url="https://arxiv.org/abs/1503.02531",
            journal_ref="NIPS 2014 Workshop",
        ),
        _paper(
            citation_key="Chen2021DistillingKnowledge",
            title="Distilling Knowledge via Knowledge Review & more: 100% #1 $x_1$",
            authors=["Pengguang Chen", "Shu Liu", "Hengshuang Zhao", "Jiaya Jia"],
            venue="IEEE/CVF Conference on Computer Vision and Pattern Recognition",
            venue_type="conference",
            year=2021,
        ),
        _paper(
            citation_key="Kornblith2019Similarity",
            title="Similarity of Neural Network Representations Revisited",
            authors=["Simon Kornblith"],
            venue="JMLR",
            journal="Journal of Machine Learning Research",
            volume="20",
            pages="1--30",
            year=2019,
        ),
        _paper(
            citation_key="Unknown2020Paper",
            title="A paper with no venue",
            venue="",
            source="openalex",
            year=2020,
        ),
    ]
    work = tmp_path / "tex"
    shutil.copytree(os.path.join(REPO_ROOT, "templates", template), work)
    (work / "refs.bib").write_text("\n\n".join(bibtex_entry(p) for p in papers))
    (work / "main.tex").write_text(
        "\\documentclass{article}\n\\usepackage[utf8]{inputenc}\n"
        "\\usepackage{natbib}\n\\usepackage{url}\n\\begin{document}\n"
        "\\nocite{*}\n"
        f"\\bibliographystyle{{{bst}}}\n\\bibliography{{refs}}\n\\end{{document}}\n"
    )
    compile_latex(str(work), str(work / "out.pdf"), texfile_name="main", timeout=60)
    blg = (work / "main.blg").read_text()
    assert "error message" not in blg, blg
    log = (work / "main.log").read_text(errors="replace")
    assert "! " not in log, log[-2000:]
    assert (work / "out.pdf").exists()
    bbl = (work / "main.bbl").read_text()
    assert "1503.02531" in bbl and "Kornblith" in bbl


# --- config -------------------------------------------------------------------------


def test_literature_config_section():
    from utils.config import ConfigError, parse_config

    cfg = parse_config({"literature": {"sources": ["openalex", "arxiv"]}})
    assert cfg.literature_sources == ["openalex", "arxiv"]
    assert parse_config({}).literature_sources is None
    for bad in (["crossref"], [], ["arxiv", "arxiv"], "arxiv"):
        with pytest.raises(ConfigError):
            parse_config({"literature": {"sources": bad}})
    with pytest.raises(ConfigError):
        parse_config({"literature": {"order": ["arxiv"]}})
    from utils.config import OrchestraConfig

    assert OrchestraConfig.from_dict(cfg.to_dict()).literature_sources == [
        "openalex",
        "arxiv",
    ]


def test_init_templates_document_the_literature_section():
    from utils.config_templates import TEMPLATE_BACKENDS, render_template
    from utils.config import parse_config
    import tomllib

    for backend in TEMPLATE_BACKENDS:
        text = render_template(backend)
        assert "[literature]" in text and '# sources = ["arxiv", "openalex"]' in text
        parse_config(tomllib.loads(text))  # still valid


# --- opt-in live check -------------------------------------------------------------

LIVE = os.environ.get("PAPER_ORCHESTRA_LIVE_TESTS") == "1"


@pytest.mark.skipif(not LIVE, reason="set PAPER_ORCHESTRA_LIVE_TESTS=1 (network)")
def test_live_keyless_chain(monkeypatch):
    import requests

    monkeypatch.setattr(su.requests, "get", requests.api.get)
    monkeypatch.setattr(su, "_sleep", __import__("time").sleep)
    chain = ls.SourceChain(["arxiv", "openalex"])
    for title, year in [
        (HINTON, 2015),
        ("Attention Is All You Need", 2017),
        ("Deep Residual Learning for Image Recognition", 2016),
    ]:
        result = chain.find(title, year, "2024-11")
        assert result.paper is not None, (title, result.attempts)
        assert result.paper["abstract"]
