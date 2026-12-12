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

"""Published venues for papers still cited as preprints (Crossref, then an
OpenAlex title search), the rule that picks one version among several, and
BibTeX titles that keep their capitalization.

Responses are real ones recorded in tests/fixtures/literature/; HTTP is
mocked and the clock is fake.
"""

import json
import os
import shutil

import pytest

from tests.conftest import REPO_ROOT
from utils import literature_sources as ls
from utils import llm
from utils import scholar_utils as su
from utils.bibtex import bibtex_title

FIXTURES = os.path.join(REPO_ROOT, "tests", "fixtures", "literature")
ICML = "International Conference on Machine Learning (ICML)"
NEURIPS = "Advances in Neural Information Processing Systems (NeurIPS)"
CVPRW = (
    "IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (CVPRW)"
)
ECCV = "European Conference on Computer Vision (ECCV)"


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
        calls.append((t["now"], url, dict(params or {}), dict(headers or {})))
        return queue.pop(0)

    monkeypatch.setattr(su.requests, "get", get)
    return queue, calls


@pytest.fixture
def real_venue_lookups(monkeypatch):
    """Undo conftest's default (no venue found) for this test."""
    monkeypatch.setitem(ls.VENUE_LOOKUPS, "crossref_versions", ls.crossref_versions)
    monkeypatch.setitem(
        ls.VENUE_LOOKUPS, "openalex_title_versions", ls.openalex_title_versions
    )


def _v(venue, year, kind="conference", date=None):
    return {
        "venue": venue,
        "venueType": kind,
        "year": year,
        "date": date,
        "doi": None,
        "workshop": ls.is_workshop(venue),
    }


# --- the rule -------------------------------------------------------------------


def test_rule_prefers_the_earliest_peer_reviewed_version():
    """ConViT: ICML 2021, republished in J. Stat. Mech. 2022."""
    jstat = _v(
        "Journal of Statistical Mechanics Theory and Experiment", 2022, "journal"
    )
    assert ls.choose_published([jstat, _v(ICML, 2021)])["venue"] == ICML


def test_rule_prefers_the_main_conference_over_a_workshop_of_the_same_year():
    """RandAugment: CVPR Workshops 2020 and NeurIPS 2020."""
    assert ls.choose_published([_v(CVPRW, 2020), _v(NEURIPS, 2020)])["venue"] == NEURIPS


def test_rule_ignores_versions_after_the_cutoff_and_empty_lists():
    late = _v(ICML, 2025)
    assert ls.choose_published([late], "2024-11") is None
    assert ls.choose_published([late, _v(CVPRW, 2023)], "2024-11")["venue"] == CVPRW
    # Without a date, a version from the cutoff year counts as after it.
    assert ls.choose_published([_v(CVPRW, 2024)], "2024-11") is None
    assert ls.choose_published([], None) is None
    assert ls.choose_published(None, None) is None


def test_openalex_work_lists_every_published_version():
    work = json.loads(fixture("openalex_work_randaugment_cvprw_neurips.json"))
    versions = ls.published_versions(work)
    by_venue = {v["venue"]: v for v in versions}
    assert by_venue[CVPRW]["year"] == 2020
    assert by_venue[CVPRW]["doi"] == "10.1109/cvprw50498.2020.00359"
    # The NeurIPS copy: year from its proceedings URL; the work's DOI is the
    # CVPRW one, so it is not attached to the NeurIPS version.
    assert by_venue[NEURIPS]["year"] == 2020 and by_venue[NEURIPS]["doi"] is None
    assert ls.published_version(work)["venue"] == NEURIPS


def test_convit_keeps_the_only_known_published_version():
    """OpenAlex knows only the J. Stat. Mech. republication of ConViT; with
    no evidence of the ICML version, that is what is cited."""
    work = json.loads(fixture("openalex_work_convit_jstat.json"))
    assert ls.published_version(work)["venueType"] == "journal"


# --- Crossref and OpenAlex title search ---------------------------------------------


def test_crossref_candidate_from_an_eccv_chapter():
    data = json.loads(fixture("crossref_tinyvit_eccv.json"))
    item = data["message"]["items"][0]
    cand = ls.crossref_candidate(item)
    assert cand["venue"] == ECCV and cand["year"] == 2022
    assert cand["doi"] == "10.1007/978-3-031-19803-8_5"


def test_crossref_book_chapter_without_a_known_venue_is_not_used():
    item = {
        "type": "book-chapter",
        "title": ["X"],
        "container-title": ["Lecture Notes in Computer Science"],
        "issued": {"date-parts": [[2022]]},
    }
    assert ls.crossref_candidate(item) is None
    assert ls.crossref_candidate({"type": "posted-content", "title": ["X"]}) is None


def test_crossref_versions_matches_titles_and_paces_requests(http):
    queue, calls = http
    queue += [
        Rsp(200, fixture("crossref_tinyvit_eccv.json")),
        Rsp(200, fixture("crossref_vit_none.json")),
    ]
    tinyvit = ls.crossref_versions(
        "TinyViT: Fast Pretraining Distillation for Small Vision Transformers"
    )
    assert [v["venue"] for v in tinyvit] == [ECCV]
    vit = ls.crossref_versions(
        "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale"
    )
    assert vit == []
    assert calls[1][0] - calls[0][0] == pytest.approx(ls.CROSSREF_INTERVAL)
    for _, url, params, headers in calls:
        assert url == ls.CROSSREF_URL and "mailto" not in params
        assert "@" not in headers["User-Agent"]


def test_crossref_failure_is_none(http):
    queue, _ = http
    queue.append(Rsp(404, "{}"))
    assert ls.crossref_versions("Anything") is None


def test_openalex_title_search_finds_deit_at_icml(http):
    queue, calls = http
    queue.append(Rsp(200, fixture("openalex_search_deit_icml.json")))
    versions = ls.openalex_title_versions(
        "Training data-efficient image transformers & distillation through attention"
    )
    assert ls.choose_published(versions)["venue"] == ICML
    assert "search" in calls[0][2]


# --- the venue step in the chain ---------------------------------------------------


def _preprint(title, arxiv_id="2207.10666", year=2022):
    return {
        "title": title,
        "authors": [{"name": "A Author"}],
        "year": year,
        "publicationDate": f"{year}-07-21",
        "venue": "arXiv",
        "abstract": "An abstract.",
        "citationCount": 5,
        "journal": None,
        "externalIds": {"ArXiv": arxiv_id, "DOI": None},
        "source": "arxiv",
        "venueType": "preprint",
        "journalRef": None,
    }


def test_venue_step_tries_crossref_then_openalex(monkeypatch, tmp_path):
    monkeypatch.setenv(llm.CACHE_DIR_ENV_VAR, str(tmp_path / ".llm_cache"))
    calls = []

    def crossref(title):
        calls.append("crossref")
        return []

    def openalex(title):
        calls.append("openalex")
        return [_v(ICML, 2021)]

    monkeypatch.setitem(ls.VENUE_LOOKUPS, "crossref_versions", crossref)
    monkeypatch.setitem(ls.VENUE_LOOKUPS, "openalex_title_versions", openalex)
    chain = ls.SourceChain(["arxiv", "openalex"])
    monkeypatch.setattr(chain, "_work", lambda doi: None)
    paper = chain._complete(_preprint("DeiT", "2012.12877", 2020), "2024-11")
    assert paper["venue"] == ICML and paper["publishedVia"] == "openalex title search"
    assert paper["year"] == 2021 and paper["publicationDate"] == "2020-07-21"
    assert calls == ["crossref", "openalex"]
    # Cached, including Crossref's empty answer: a second run asks nobody.
    chain._complete(_preprint("DeiT", "2012.12877", 2020), "2024-11")
    assert calls == ["crossref", "openalex"]
    assert any("venue lookup" in line for line in chain.summary_lines())


def test_venue_step_stops_at_crossref_when_it_finds_one(monkeypatch):
    calls = []

    def crossref(title):
        calls.append("crossref")
        return [_v(ECCV, 2022)]

    monkeypatch.setitem(ls.VENUE_LOOKUPS, "crossref_versions", crossref)
    chain = ls.SourceChain(["arxiv", "openalex"])
    monkeypatch.setattr(chain, "_work", lambda doi: None)
    paper = chain._complete(_preprint("TinyViT"), "2024-11")
    assert paper["venue"] == ECCV and paper["publishedVia"] == "crossref title search"
    assert calls == ["crossref"]


def test_failed_lookups_are_not_cached(monkeypatch, tmp_path):
    monkeypatch.setenv(llm.CACHE_DIR_ENV_VAR, str(tmp_path / ".llm_cache"))
    answers = [None, [_v(ECCV, 2022)]]
    monkeypatch.setitem(ls.VENUE_LOOKUPS, "crossref_versions", lambda t: answers.pop(0))
    chain = ls.SourceChain(["arxiv"])  # no OpenAlex step
    monkeypatch.setattr(chain, "_work", lambda doi: None)
    assert chain._complete(_preprint("TinyViT"), None)["venueType"] == "preprint"
    assert chain._complete(_preprint("TinyViT"), None)["venue"] == ECCV


def test_venue_step_can_be_switched_off(monkeypatch):
    monkeypatch.setitem(
        ls.VENUE_LOOKUPS, "crossref_versions", lambda t: pytest.fail("looked up")
    )
    chain = ls.SourceChain(["arxiv", "openalex"], resolve_venues=False)
    monkeypatch.setattr(chain, "_work", lambda doi: None)
    assert chain._complete(_preprint("TinyViT"), None)["venueType"] == "preprint"


def test_venue_step_respects_the_cutoff(monkeypatch):
    monkeypatch.setitem(
        ls.VENUE_LOOKUPS, "crossref_versions", lambda t: [_v(ECCV, 2025)]
    )
    chain = ls.SourceChain(["arxiv"])
    monkeypatch.setattr(chain, "_work", lambda doi: None)
    assert chain._complete(_preprint("TinyViT"), "2024-11")["venueType"] == "preprint"


def test_end_to_end_with_recorded_crossref(http, real_venue_lookups):
    queue, _ = http
    queue.append(Rsp(200, fixture("crossref_tinyvit_eccv.json")))
    chain = ls.SourceChain(["arxiv"])
    chain._work = lambda doi: None
    paper = chain._complete(
        _preprint(
            "TinyViT: Fast Pretraining Distillation for Small Vision Transformers"
        ),
        "2024-11",
    )
    assert paper["venue"] == ECCV and paper["externalIds"]["ArXiv"] == "2207.10666"
    assert paper["externalIds"]["DOI"] == "10.1007/978-3-031-19803-8_5"


def test_literature_config_switch():
    from utils.config import ConfigError, OrchestraConfig, parse_config

    assert parse_config({}).resolve_venues is True
    cfg = parse_config({"literature": {"resolve_venues": False}})
    assert cfg.resolve_venues is False
    assert OrchestraConfig.from_dict(cfg.to_dict()).resolve_venues is False
    with pytest.raises(ConfigError):
        parse_config({"literature": {"resolve_venues": "no"}})


# --- title capitalization --------------------------------------------------------------


@pytest.mark.parametrize(
    "title,expected",
    [
        (
            "How to train your ViT? Data, Augmentation, and Regularization",
            "How to train your {ViT}? {Data}, Augmentation, and Regularization",
        ),
        (
            "BAM! Born-Again Multi-Task Networks",
            "{BAM}! {Born}-Again Multi-Task Networks",
        ),
        ("bert2BERT: Towards Reusable Models", "{bert2BERT}: Towards Reusable Models"),
        ("PHI-S: Label-Free Distillation", "{PHI}-{S}: Label-Free Distillation"),
        ("Results on CIFAR-100 & ImageNet", r"Results on {CIFAR}-100 \& {ImageNet}"),
        (
            "Decoupled Weight Decay (AdamW) in 3D",
            "Decoupled Weight Decay ({AdamW}) in {3D}",
        ),
        # Sources sometimes shout or whisper: those are left to the style.
        ("UTILIZING DEEP LEARNING FOR CT", "UTILIZING DEEP LEARNING FOR CT"),
        (
            "mixup: beyond empirical risk minimization",
            "mixup: beyond empirical risk minimization",
        ),
        (
            "Distilling the Knowledge in a Neural Network",
            "Distilling the Knowledge in a Neural Network",
        ),
    ],
)
def test_bibtex_title_protects_what_the_style_would_lowercase(title, expected):
    assert bibtex_title(title) == expected


@pytest.mark.skipif(
    not (shutil.which("pdflatex") and shutil.which("bibtex")),
    reason="needs pdflatex and bibtex",
)
@pytest.mark.parametrize(
    "template,bst",
    [("iclr2025", "iclr2025_conference"), ("cvpr2025", "ieeenat_fullname")],
)
def test_protected_titles_render_with_both_styles(tmp_path, template, bst):
    from utils.pdf_utils import compile_latex

    titles = {
        "a": "How to train your ViT? Data, Augmentation, and Regularization",
        "b": "BAM! Born-Again Multi-Task Networks",
        "c": "Results on CIFAR-100 & ImageNet with DeiT",
    }
    bib = "\n\n".join(
        f"@misc{{{k},\n  title={{{bibtex_title(t)}}},\n  author={{A Author}},\n"
        f"  howpublished={{arXiv preprint}},\n  year={{2021}}\n}}"
        for k, t in titles.items()
    )
    work = tmp_path / "tex"
    shutil.copytree(os.path.join(REPO_ROOT, "templates", template), work)
    (work / "refs.bib").write_text(bib)
    (work / "main.tex").write_text(
        "\\documentclass{article}\n\\usepackage{natbib}\n\\usepackage{url}\n"
        "\\begin{document}\n\\nocite{*}\n"
        f"\\bibliographystyle{{{bst}}}\n\\bibliography{{refs}}\n\\end{{document}}\n"
    )
    compile_latex(str(work), str(work / "out.pdf"), texfile_name="main", timeout=60)
    bbl = (work / "main.bbl").read_text()
    for kept in ("{ViT}", "{Data}", "{BAM}", "{CIFAR}", "{ImageNet}", "{DeiT}"):
        assert kept in bbl, (kept, bbl)
    assert "error message" not in (work / "main.blg").read_text()
