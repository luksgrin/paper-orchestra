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

"""Bibliography quality: venue and author normalization, the optional
OpenAlex key, and citing the published version of an arXiv preprint.

OpenAlex responses are real by-DOI lookups recorded in
tests/fixtures/literature/; HTTP is mocked and the clock is fake.
"""

import json
import os

import pytest

from tests.conftest import REPO_ROOT, install_sources
from utils import literature_sources as ls
from utils import scholar_utils as su
from utils.venues import normalize_author, normalize_venue, venue_in_text

FIXTURES = os.path.join(REPO_ROOT, "tests", "fixtures", "literature")
CVPR = "IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)"
ICLR = "International Conference on Learning Representations (ICLR)"


def fixture(name):
    with open(os.path.join(FIXTURES, name), encoding="utf-8") as f:
        return f.read()


class Rsp:
    def __init__(self, status, text="", headers=None):
        self.status_code = status
        self.text = text
        self.headers = headers or {}

    def json(self):
        return json.loads(self.text)


@pytest.fixture
def http(monkeypatch):
    t = {"now": 1000.0}
    monkeypatch.setattr(su, "_now", lambda: t["now"])
    monkeypatch.setattr(su, "_sleep", lambda s: t.__setitem__("now", t["now"] + s))
    su.reset_throttles()
    queue, calls = [], []

    def get(url, headers=None, params=None, timeout=None):
        calls.append((url, dict(params or {}), dict(headers or {})))
        return queue.pop(0)

    monkeypatch.setattr(su.requests, "get", get)
    return queue, calls


# --- venues and authors --------------------------------------------------------


@pytest.mark.parametrize(
    "raw,canonical,kind",
    [
        (
            "IEEE Computer Society Conference on Computer Vision and Pattern "
            "Recognition/Proceedings - IEEE Computer Society Conference on "
            "Computer Vision and Pattern Recognition/Proceedings",
            CVPR,
            "conference",
        ),
        (
            "2021 IEEE/CVF International Conference on Computer Vision (ICCV)",
            "IEEE/CVF International Conference on Computer Vision (ICCV)",
            "conference",
        ),
        (
            "neural information processing systems",
            "Advances in Neural Information Processing Systems (NeurIPS)",
            "conference",
        ),
        ("International Conference on Learning Representations", ICLR, "conference"),
        (
            "Proceedings of the AAAI Conference on Artificial Intelligence",
            "AAAI Conference on Artificial Intelligence (AAAI)",
            "conference",
        ),
        (
            "Proceedings of the conference - Association for Computational Linguistics. Meeting",
            "Annual Meeting of the Association for Computational Linguistics (ACL)",
            "conference",
        ),
        (
            "IEEE Transactions on Pattern Analysis and Machine Intelligence",
            "IEEE Transactions on Pattern Analysis and Machine Intelligence",
            "journal",
        ),
        ("arXiv (Cornell University)", "arXiv", None),
        # Unknown venues keep their name; only doubling is cleaned up.
        (
            "International Conference on Machine Learning and Applications",
            "International Conference on Machine Learning and Applications",
            None,
        ),
        ("Some Venue/Some Venue", "Some Venue", None),
        ("ACM Computing Surveys", "ACM Computing Surveys", None),
    ],
)
def test_normalize_venue(raw, canonical, kind):
    assert normalize_venue(raw) == (canonical, kind)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Accepted at ICLR 2021", (ICLR, "conference", 2021)),
        ("CVPR'22", (CVPR, "conference", 2022)),
        ("NIPS 2014 Deep Learning Workshop", None),  # a workshop, not NeurIPS
        ("To appear in TPAMI", None),  # no year
        ("ICML 2019 and NeurIPS 2020", None),  # ambiguous
        (None, None),
    ],
)
def test_venue_in_text(text, expected):
    assert venue_in_text(text) == expected


def test_normalize_author():
    assert normalize_author("Lee, Seunghyun") == "Seunghyun Lee"
    assert normalize_author("Seung Hoon Lee") == "Seung Hoon Lee"
    assert normalize_author("King, Jr.") == "King, Jr."
    assert normalize_author("A, B, C") == "A, B, C"


# --- OpenAlex key ------------------------------------------------------------------


def test_openalex_key_is_sent_as_bearer_header_only(http, monkeypatch, capsys):
    queue, calls = http
    monkeypatch.setenv("OPENALEX_API_KEY", "dummy-test-value")
    queue.append(Rsp(200, fixture("openalex_hinton2015.json")))
    ls.openalex_lookup("Distilling the Knowledge in a Neural Network", 2015)
    url, params, headers = calls[0]
    assert headers["Authorization"] == "Bearer dummy-test-value"
    assert "dummy-test-value" not in url + json.dumps(params)
    assert "dummy-test-value" not in capsys.readouterr().out


def test_no_openalex_key_no_header(http):
    queue, calls = http
    queue.append(Rsp(200, fixture("openalex_hinton2015.json")))
    ls.openalex_lookup("Distilling the Knowledge in a Neural Network", 2015)
    assert "Authorization" not in calls[0][2]


def test_openalex_key_is_not_part_of_the_stage_hash(monkeypatch):
    monkeypatch.setenv("OPENALEX_API_KEY", "dummy-test-value")
    assert ls.resolve_order(None) == ["arxiv", "openalex"]


# --- published versions -----------------------------------------------------------


def _arxiv_rec(title, arxiv_id, year, **kw):
    rec = {
        "title": title,
        "authors": [{"name": "A Author"}],
        "year": year,
        "publicationDate": f"{year}-02-24",
        "venue": "arXiv",
        "abstract": "An abstract.",
        "citationCount": None,
        "journal": None,
        "externalIds": {"ArXiv": arxiv_id, "DOI": None},
        "url": f"https://arxiv.org/abs/{arxiv_id}",
        "source": "arxiv",
        "venueType": "preprint",
        "journalRef": None,
    }
    rec.update(kw)
    return rec


def _found(monkeypatch, rec):
    install_sources(monkeypatch, lambda *a: su.S2Lookup(rec, su.FOUND), ["arxiv"])


def test_published_version_from_openalex_merged_work(http, monkeypatch):
    queue, calls = http
    _found(
        monkeypatch,
        _arxiv_rec("The Early Phase of Neural Network Training", "2002.10365", 2020),
    )
    queue.append(Rsp(200, fixture("openalex_work_early_phase_iclr.json")))
    paper = (
        ls.SourceChain(["arxiv", "openalex"])
        .find("The Early Phase", 2020, "2024-11")
        .paper
    )
    assert paper["venue"] == ICLR and paper["venueType"] == "conference"
    assert paper["year"] == 2020 and paper["publishedVia"] == "openalex"
    assert paper["externalIds"]["ArXiv"] == "2002.10365"
    # The cutoff filter keeps the earliest public date: the arXiv v1.
    assert paper["publicationDate"] == "2020-02-24"
    assert paper["citationCount"] > 0
    assert calls[0][0].endswith("/works/doi:10.48550/arxiv.2002.10365")


def test_published_version_with_publisher_doi(http, monkeypatch):
    queue, _ = http
    _found(
        monkeypatch,
        _arxiv_rec("Distilling Knowledge via Knowledge Review", "2104.09044", 2021),
    )
    queue.append(Rsp(200, fixture("openalex_work_knowledge_review_cvpr.json")))
    paper = ls.SourceChain(["arxiv", "openalex"]).find("x", 2021, "2024-11").paper
    assert paper["venue"] == CVPR
    assert paper["externalIds"]["DOI"] == "10.1109/cvpr46437.2021.00497"


def test_preprint_stays_preprint_without_a_published_location(http, monkeypatch):
    queue, _ = http
    _found(
        monkeypatch,
        _arxiv_rec(
            "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale",
            "2010.11929",
            2020,
        ),
    )
    queue.append(Rsp(200, fixture("openalex_work_vit_preprint_only.json")))
    paper = ls.SourceChain(["arxiv", "openalex"]).find("x", 2020, "2024-11").paper
    assert paper["venueType"] == "preprint" and paper["venue"] == "arXiv"
    assert "publishedVia" not in paper


def test_published_after_the_cutoff_keeps_the_preprint(http, monkeypatch):
    queue, _ = http
    _found(
        monkeypatch,
        _arxiv_rec("The Early Phase of Neural Network Training", "2002.10365", 2020),
    )
    queue.append(Rsp(200, fixture("openalex_work_early_phase_iclr.json")))
    # Published 2020-04-26: a cutoff of 2020-03 predates it.
    paper = ls.SourceChain(["arxiv", "openalex"]).find("x", 2020, "2020-03").paper
    assert paper["venueType"] == "preprint"


def test_published_version_needs_the_same_title(http, monkeypatch):
    queue, _ = http
    _found(
        monkeypatch,
        _arxiv_rec("A Completely Different Paper Title Here", "2002.10365", 2020),
    )
    queue.append(Rsp(200, fixture("openalex_work_early_phase_iclr.json")))
    paper = ls.SourceChain(["arxiv", "openalex"]).find("x", 2020, "2024-11").paper
    assert paper["venueType"] == "preprint"


def test_journal_ref_names_the_venue_when_openalex_does_not(http, monkeypatch):
    queue, _ = http
    _found(
        monkeypatch,
        _arxiv_rec(
            "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale",
            "2010.11929",
            2020,
            journalRef="Accepted at ICLR 2021",
        ),
    )
    queue.append(Rsp(200, fixture("openalex_work_vit_preprint_only.json")))
    paper = ls.SourceChain(["arxiv", "openalex"]).find("x", 2020, "2024-11").paper
    assert paper["venue"] == ICLR and paper["year"] == 2021
    assert paper["publishedVia"] == "arXiv journal-ref"


def test_openalex_search_record_prefers_its_published_location():
    work = json.loads(fixture("openalex_work_early_phase_iclr.json"))
    work = dict(work, primary_location=work["locations"][-1])  # the arXiv copy
    rec = ls.parse_openalex_work(work)
    assert rec["venue"] == ICLR and rec["venueType"] == "conference"


def test_parse_openalex_work_normalizes_venue_and_authors():
    review = json.loads(fixture("openalex_knowledge_review_cvpr.json"))["results"][0]
    rec = ls.parse_openalex_work(review)
    assert rec["venue"] == CVPR
    w = {
        "display_name": "T",
        "authorships": [{"author": {"display_name": "Lee, Seunghyun"}}],
    }
    assert ls.parse_openalex_work(w)["authors"] == [{"name": "Seunghyun Lee"}]


def test_bibtex_for_a_published_version_keeps_the_eprint():
    from methods.agents.literature_review_agent import PaperData
    from utils.bibtex import bibtex_entry

    p = PaperData(
        citation_key="Chen2021DistillingKnowledge",
        title="Distilling Knowledge via Knowledge Review",
        authors=["Pengguang Chen"],
        venue=CVPR,
        year=2021,
        abstract="x",
        citation_count=1,
        found_in_section="Intro",
        reason="r",
        source="arxiv",
        venue_type="conference",
        arxiv_id="2104.09044",
        doi="10.1109/cvpr46437.2021.00497",
        published_via="openalex",
    )
    entry = bibtex_entry(p)
    assert entry.startswith("@inproceedings{Chen2021DistillingKnowledge,")
    assert f"booktitle={{{CVPR}}}" in entry
    assert "doi={10.1109/cvpr46437.2021.00497}" in entry
    assert "eprint={2104.09044}" in entry and "archivePrefix={arXiv}" in entry


def test_agent_records_published_version(http, monkeypatch, tmp_path):
    import methods.agents.literature_review_agent as lit

    queue, _ = http
    _found(
        monkeypatch,
        _arxiv_rec("The Early Phase of Neural Network Training", "2002.10365", 2020),
    )
    queue.append(Rsp(200, fixture("openalex_work_early_phase_iclr.json")))
    agent = lit.HybridLiteratureAgent(
        idea_path="none",
        experimental_log_path="none",
        latex_template_path="none",
        conference_guidelines_path="none",
        output_dir=str(tmp_path / "lit"),
        model_name="m",
        discovery_model_name="m",
        literature_sources=["arxiv", "openalex"],
    )
    registry = {}
    title = "The Early Phase of Neural Network Training"
    assert (
        agent._enrich_and_register_paper(
            {"title": title, "year": 2020}, {"section": "I"}, registry, "2024-11"
        )
        == "added"
    )
    (paper,) = registry.values()
    assert paper.venue == ICLR and paper.venue_type == "conference"
    assert paper.published_via == "openalex" and paper.arxiv_id == "2002.10365"
    assert paper.publication_date == "2020-02-24"


def test_repeated_title_without_abstract_is_not_looked_up_again(monkeypatch, tmp_path):
    import methods.agents.literature_review_agent as lit

    calls = []

    def lookup(title, year, cutoff):
        calls.append(title)
        return su.S2Lookup(_arxiv_rec(title, "1", 2017, abstract=""), su.FOUND)

    install_sources(monkeypatch, lookup)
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
    cand = {"title": "Critical Learning Periods in Deep Networks", "year": 2017}
    reasons = [
        agent._enrich_and_register_paper(cand, {"section": "I"}, {}, "2024-11")
        for _ in range(3)
    ]
    assert reasons == [ls.NO_ABSTRACT, "duplicate", "duplicate"]
    assert len(calls) == 1
