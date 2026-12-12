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

"""Paper metadata sources for the literature stage, and the chain that tries
them in order.

Each source maps a candidate title to one normalized record (the shape of a
Semantic Scholar search result, plus ``source`` and a few identifiers) or to
the reason there is none, using the same acceptance rule
(``scholar_utils.match_results``) and the per-host pacing and retries of
``scholar_utils.http_get``.

Sources:
- ``semantic_scholar``: needs SEMANTIC_SCHOLAR_API_KEY in practice; without a
  key almost every request is rejected with 429.
- ``arxiv``: export.arxiv.org API, keyless, one request every 3 s. Abstracts
  always; no citation counts (filled in from OpenAlex by DOI, which is free).
- ``openalex``: api.openalex.org, keyless, but a search costs $0.001 of a
  $0.10/day keyless budget (about 100 searches a day per IP address).

Record fields: title, authors [{"name"}], year, publicationDate, venue,
abstract, citationCount (None when unknown), journal ({"name", "volume",
"pages"} or None), externalIds ({"ArXiv", "DOI"}), url, source, venueType
("journal", "conference", "preprint" or None), citationCountSource,
journalRef.
"""

import os
import re
import threading
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from utils import llm
from utils import scholar_utils as su
from utils.scholar_utils import S2Lookup, fuzz_ratio, match_results
from utils.venues import normalize_author, normalize_venue, venue_in_text

SEMANTIC_SCHOLAR = "semantic_scholar"
ARXIV = "arxiv"
OPENALEX = "openalex"
SOURCE_NAMES = (SEMANTIC_SCHOLAR, ARXIV, OPENALEX)
SOURCE_LABELS = {
    SEMANTIC_SCHOLAR: "Semantic Scholar",
    ARXIV: "arXiv",
    OPENALEX: "OpenAlex",
}

# Not found because the source was switched off for the run (see SourceChain).
SKIPPED = "skipped"
# Found, but the record has no abstract (the literature agent needs one).
NO_ABSTRACT = "no_abstract"


def default_order() -> List[str]:
    """With a Semantic Scholar key: Semantic Scholar, then the keyless
    sources. Without one: the keyless sources only (unauthenticated Semantic
    Scholar requests are almost always rate limited)."""
    keyless = [ARXIV, OPENALEX]
    return [SEMANTIC_SCHOLAR] + keyless if su._api_key() else keyless


def resolve_order(configured: Optional[List[str]]) -> List[str]:
    return list(configured) if configured else default_order()


# --- query cleanup ------------------------------------------------------------

_ARXIV_ID = re.compile(r"(?<![\d.])(\d{4}\.\d{4,5})(?:v\d+)?(?![\d])")


def clean_title(title: str) -> str:
    """Drops parenthetical asides that candidate lists append to titles,
    such as "(LiGO)" or "(arXiv 1904.05068)"."""
    cleaned = re.sub(r"\s*\([^)]*\)", " ", title)
    cleaned = " ".join(cleaned.split())
    return cleaned or title


def _query_words(title: str) -> str:
    return " ".join(re.sub(r"[^\w\s-]", " ", title).split())


def _norm_doi(doi: Optional[str]) -> Optional[str]:
    if not doi:
        return None
    doi = re.sub(r"^https?://(dx\.)?doi\.org/", "", doi.strip(), flags=re.I)
    return doi.lower() or None


def arxiv_id_of(text: Optional[str]) -> Optional[str]:
    if not text:
        return None
    m = re.search(r"arxiv[./:](?:abs/)?(\d{4}\.\d{4,5})", text, re.I)
    if m:
        return m.group(1)
    m = re.search(r"arxiv\.org/abs/([\w.-]+/\d{7})", text, re.I)  # old-style ids
    return m.group(1) if m else None


# --- arXiv --------------------------------------------------------------------

ARXIV_URL = "https://export.arxiv.org/api/query"
ARXIV_HOST = "export.arxiv.org"
# https://info.arxiv.org/help/api/tou.html: no more than one request every
# three seconds, one connection at a time.
ARXIV_INTERVAL = 3.1
ARXIV_MAX_WAIT = 60.0
_NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


def _arxiv_get(params) -> su.S2Response:
    return su.http_get(
        ARXIV_URL,
        params,
        host=ARXIV_HOST,
        interval=ARXIV_INTERVAL,
        max_total_wait=ARXIV_MAX_WAIT,
        timeout=30,
        parse="text",
    )


def parse_arxiv_feed(xml_text: str) -> List[Dict]:
    """Normalized records from an arXiv API Atom feed."""
    root = ET.fromstring(xml_text)
    records = []
    for e in root.findall("a:entry", _NS):
        entry_id = e.findtext("a:id", "", _NS)
        if "/api/errors" in entry_id:
            continue
        m = re.search(r"arxiv\.org/abs/(.+?)(v\d+)?$", entry_id)
        arxiv_id = m.group(1) if m else None
        published = (e.findtext("a:published", "", _NS) or "")[:10]
        doi = e.findtext("arxiv:doi", None, _NS)
        primary = e.find("arxiv:primary_category", _NS)
        records.append(
            {
                "title": " ".join(e.findtext("a:title", "", _NS).split()),
                "authors": [
                    {"name": " ".join(a.findtext("a:name", "", _NS).split())}
                    for a in e.findall("a:author", _NS)
                ],
                "year": int(published[:4]) if published[:4].isdigit() else None,
                # The first version's date: when the work became available.
                "publicationDate": published or None,
                "venue": "arXiv",
                "abstract": " ".join(e.findtext("a:summary", "", _NS).split()),
                "citationCount": None,
                "journal": None,
                "externalIds": {"ArXiv": arxiv_id, "DOI": _norm_doi(doi)},
                "url": f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else entry_id,
                "source": ARXIV,
                "venueType": "preprint",
                "citationCountSource": None,
                "journalRef": e.findtext("arxiv:journal_ref", None, _NS),
                "primaryCategory": (
                    primary.get("term") if primary is not None else None
                ),
            }
        )
    return records


def arxiv_lookup(title: str, year_hint=None, cutoff_date=None) -> S2Lookup:
    """Title search on arXiv: an arXiv id in the candidate title is looked up
    directly; else a title phrase search, then (only if that finds nothing)
    a search for all title words."""
    try:
        cleaned = clean_title(title)
        id_match = _ARXIV_ID.search(title)
        queries = []
        if id_match:
            queries.append({"id_list": id_match.group(1), "max_results": 1})
        words = _query_words(cleaned)
        queries.append({"search_query": f'ti:"{words}"', "max_results": 5})
        terms = [w for w in words.split() if len(w) > 2][:12]
        if len(terms) > 1:
            queries.append(
                {
                    "search_query": " AND ".join(f"ti:{w}" for w in terms),
                    "max_results": 5,
                }
            )
        last = S2Lookup(None, su.NO_MATCH, "no search results")
        for params in queries:
            rsp = _arxiv_get(params)
            if rsp.status != "ok":
                return S2Lookup(None, rsp.status, rsp.detail)
            records = parse_arxiv_feed(rsp.data)
            if not records:
                continue
            last = match_results(cleaned, year_hint, cutoff_date, records)
            if last.paper is not None:
                return last
            if last.reason != su.NO_MATCH:
                return last
        return last
    except Exception as e:  # malformed feed and the like: a miss, not a crash
        return S2Lookup(None, su.ERROR, f"arXiv: {e}")


# --- OpenAlex -------------------------------------------------------------------

OPENALEX_URL = "https://api.openalex.org/works"
OPENALEX_HOST = "api.openalex.org"
# https://help.openalex.org/how-to-use-the-api/rate-limits-and-authentication:
# keyless, at most 10 requests/second per IP; searches cost against a small
# daily budget (https://help.openalex.org/access/example-costs/).
OPENALEX_INTERVAL = 0.2
OPENALEX_MAX_WAIT = 30.0
OPENALEX_SELECT = (
    "id,doi,display_name,publication_year,publication_date,cited_by_count,"
    "abstract_inverted_index,primary_location,locations,type,ids,authorships,"
    "biblio"
)
# Optional free key (10x the keyless daily budget). Sent as a bearer token,
# one of the two ways the OpenAlex docs specify ("Authorization: Bearer"),
# so it never appears in a URL; never printed, logged or hashed.
OPENALEX_KEY_ENV = "OPENALEX_API_KEY"


def _openalex_key() -> Optional[str]:
    return os.environ.get(OPENALEX_KEY_ENV) or None


print(f"OpenAlex API key: {'set' if _openalex_key() else 'not set'}")
_openalex_budget_spent = threading.Event()


def _openalex_give_up(rsp) -> Optional[str]:
    if "daily_budget" in (getattr(rsp, "text", "") or ""):
        _openalex_budget_spent.set()
        return "OpenAlex daily budget spent (resets at midnight UTC)"
    return None


def _openalex_get(url, params) -> su.S2Response:
    if _openalex_budget_spent.is_set():
        return su.S2Response(
            su.RATE_LIMITED,
            None,
            "OpenAlex daily budget spent (resets at midnight UTC)",
        )
    return su.http_get(
        url,
        params,
        host=OPENALEX_HOST,
        interval=OPENALEX_INTERVAL,
        max_total_wait=OPENALEX_MAX_WAIT,
        headers=(
            {"Authorization": f"Bearer {_openalex_key()}"} if _openalex_key() else {}
        ),
        timeout=30,
        give_up=_openalex_give_up,
    )


def reconstruct_abstract(inverted: Optional[Dict[str, List[int]]]) -> str:
    """OpenAlex abstracts come as {word: [positions]}."""
    if not inverted:
        return ""
    positions = {}
    for word, places in inverted.items():
        for p in places:
            positions[p] = word
    return " ".join(positions[p] for p in sorted(positions))


def is_workshop(venue: Optional[str]) -> bool:
    return "workshop" in (venue or "").lower()


def choose_published(candidates, cutoff: Optional[str] = None) -> Optional[Dict]:
    """The version to cite among a paper's published (peer-reviewed) versions:
    only those published before the cutoff count; the earliest year wins (a
    conference paper over its later journal republication); in the same
    year a main-conference or journal version beats a workshop version, and
    a conference version beats a journal version. None if there is none."""
    ok = [
        c
        for c in candidates or []
        if c.get("venue")
        and c.get("year")
        and (
            not cutoff
            or su._is_date_valid(c.get("date") or f"{c['year']}-12-31", None, cutoff)
        )
    ]
    if not ok:
        return None
    return min(
        ok,
        key=lambda c: (
            c["year"],
            is_workshop(c["venue"]),
            0 if c.get("venueType") == "conference" else 1,
        ),
    )


def published_versions(w: Dict) -> List[Dict]:
    """The journal or conference versions an OpenAlex work lists, each as
    {"venue", "venueType", "year", "date", "doi", "workshop"}.

    The primary location counts when OpenAlex marks it as the published
    version; it takes the work's date and DOI. Another location counts when
    it is marked published or unmarked, and only with a year: from its
    landing-page URL (e.g. proceedings.neurips.cc/paper/2020/...), else the
    work's year when it is marked published. A work typed as a preprint has
    none (its year would be the preprint's)."""
    if w.get("type") == "preprint":
        return []
    primary = w.get("primary_location") or {}
    doi = _norm_doi(w.get("doi"))
    if doi and doi.startswith("10.48550/"):  # arXiv's own DOI
        doi = None
    out, seen = [], set()
    for loc in [primary] + list(w.get("locations") or []):
        src = (loc or {}).get("source") or {}
        if src.get("type") not in ("journal", "conference") or not src.get(
            "display_name"
        ):
            continue
        version = loc.get("version")
        venue, kind = normalize_venue(src["display_name"])
        landing = loc.get("landing_page_url") or ""
        if loc is primary or (loc == primary and primary):
            if version != "publishedVersion":
                continue
            year, date, loc_doi = (
                w.get("publication_year"),
                w.get("publication_date"),
                doi,
            )
        else:
            if version not in ("publishedVersion", None):
                continue
            m = re.search(r"(?<!\d)(?:19|20)\d\d(?!\d)", landing)
            if m:
                year = int(m.group(0))
            elif version == "publishedVersion":
                year = w.get("publication_year")
            else:
                continue
            date = None
            loc_doi = doi if doi and doi in landing.lower() else None
        if (venue, year) in seen:
            continue
        seen.add((venue, year))
        out.append(
            {
                "venue": venue,
                "venueType": kind or src["type"],
                "year": year,
                "date": date,
                "doi": loc_doi,
                "workshop": is_workshop(venue),
            }
        )
    return out


def published_version(w: Dict) -> Optional[Dict]:
    """The version of an OpenAlex work to cite (see choose_published)."""
    return choose_published(published_versions(w))


def parse_openalex_work(w: Dict) -> Dict:
    loc = w.get("primary_location") or {}
    src = loc.get("source") or {}
    src_type = src.get("type")
    doi = _norm_doi(w.get("doi"))
    arxiv_id = (
        arxiv_id_of(doi)
        or arxiv_id_of((w.get("ids") or {}).get("arxiv"))
        or arxiv_id_of(loc.get("landing_page_url"))
    )
    published = published_version(w)
    if published is not None:
        # Cite the published version even when the primary location is a
        # repository.
        venue_type = published["venueType"]
        venue = published["venue"]
    else:
        if src_type == "repository" or w.get("type") == "preprint":
            venue_type = "preprint"
        elif src_type in ("journal", "conference"):
            venue_type = src_type
        else:
            venue_type = None
        venue = normalize_venue(src.get("display_name"))[0] or (
            "arXiv" if arxiv_id else None
        )
    biblio = w.get("biblio") or {}
    pages = None
    if biblio.get("first_page"):
        pages = biblio["first_page"]
        if biblio.get("last_page") and biblio["last_page"] != biblio["first_page"]:
            pages = f"{pages}--{biblio['last_page']}"
    return {
        "title": " ".join((w.get("display_name") or "").split()),
        "authors": [
            {"name": normalize_author((a.get("author") or {}).get("display_name"))}
            for a in w.get("authorships") or []
            if (a.get("author") or {}).get("display_name")
        ],
        "year": w.get("publication_year"),
        "publicationDate": w.get("publication_date"),
        "venue": venue,
        "abstract": reconstruct_abstract(w.get("abstract_inverted_index")),
        "citationCount": w.get("cited_by_count"),
        "journal": (
            {"name": venue, "volume": biblio.get("volume"), "pages": pages}
            if venue_type == "journal" and venue
            else None
        ),
        "externalIds": {"ArXiv": arxiv_id, "DOI": doi},
        # The publisher's page when known, else the OpenAlex record.
        "url": f"https://doi.org/{doi}"
        if doi
        else (loc.get("landing_page_url") or w.get("id")),
        "source": OPENALEX,
        "venueType": venue_type,
        "citationCountSource": OPENALEX
        if w.get("cited_by_count") is not None
        else None,
        "journalRef": None,
    }


def openalex_lookup(title: str, year_hint=None, cutoff_date=None) -> S2Lookup:
    try:
        cleaned = clean_title(title)
        rsp = _openalex_get(
            OPENALEX_URL,
            {"search": _query_words(cleaned), "per_page": 5, "select": OPENALEX_SELECT},
        )
        if rsp.status != "ok":
            return S2Lookup(None, rsp.status, rsp.detail)
        records = [parse_openalex_work(w) for w in (rsp.data or {}).get("results", [])]
        return match_results(cleaned, year_hint, cutoff_date, records)
    except Exception as e:
        return S2Lookup(None, su.ERROR, f"OpenAlex: {e}")


OPENALEX_WORK_SELECT = (
    "id,doi,display_name,type,publication_year,publication_date,"
    "cited_by_count,primary_location,locations"
)


def openalex_work_by_doi(doi: str) -> Optional[Dict]:
    """The OpenAlex work with this DOI (a singleton lookup: free, not counted
    against the daily budget) as {"title", "citationCount", "versions"},
    or None. OpenAlex merges a preprint with its published version, so an
    arXiv DOI often leads to the conference or journal paper."""
    rsp = _openalex_get(f"{OPENALEX_URL}/doi:{doi}", {"select": OPENALEX_WORK_SELECT})
    if rsp.status != "ok" or not isinstance(rsp.data, dict):
        return None
    w = rsp.data
    count = w.get("cited_by_count")
    return {
        "title": " ".join((w.get("display_name") or "").split()),
        "citationCount": count if isinstance(count, int) else None,
        "versions": published_versions(w),
    }


# --- venue resolution by title (for papers still cited as preprints) ----------

CROSSREF_URL = "https://api.crossref.org/works"
CROSSREF_HOST = "api.crossref.org"
# https://www.crossref.org/documentation/retrieve-metadata/rest-api/access-and-authentication/:
# the public pool allows 1 query per second, one at a time. No contact
# details are sent, so requests stay in the public pool.
CROSSREF_INTERVAL = 1.1
CROSSREF_MAX_WAIT = 60.0
_CROSSREF_TYPES = ("proceedings-article", "journal-article", "book-chapter")


def _titles_match(a: str, b: str) -> bool:
    return fuzz_ratio(a.lower(), b.lower()) >= 90 and su.titles_agree(a, b)


def crossref_candidate(item: Dict) -> Optional[Dict]:
    """A published version from a Crossref work, or None. The venue comes
    from the event name or a container title naming a known venue; an
    unknown venue is accepted only for a journal article or a proceedings
    article (named after its container), never for a book chapter."""
    kind = item.get("type")
    if kind not in _CROSSREF_TYPES:
        return None
    names = [(item.get("event") or {}).get("name")] + list(
        item.get("container-title") or []
    )
    venue = venue_kind = None
    for name in names:
        if name:
            canonical, k = normalize_venue(name)
            if k:
                venue, venue_kind = canonical, k
                break
    if venue is None:
        container = (item.get("container-title") or [None])[0]
        if kind == "book-chapter" or not container:
            return None
        venue = normalize_venue(container)[0]
        venue_kind = "journal" if kind == "journal-article" else "conference"
    parts = ((item.get("issued") or {}).get("date-parts") or [[None]])[0]
    year = parts[0] if parts and isinstance(parts[0], int) else None
    date = (
        f"{parts[0]:04d}-{parts[1]:02d}-{parts[2]:02d}"
        if len(parts) == 3 and all(isinstance(x, int) for x in parts)
        else None
    )
    return {
        "venue": venue,
        "venueType": venue_kind,
        "year": year,
        "date": date,
        "doi": _norm_doi(item.get("DOI")),
        "workshop": is_workshop(venue),
    }


def crossref_versions(title: str) -> Optional[List[Dict]]:
    """Published versions of a title found on Crossref (titles must match),
    or None when the lookup failed."""
    rsp = su.http_get(
        CROSSREF_URL,
        {
            "query.bibliographic": title,
            "rows": 10,
            "select": "DOI,title,type,container-title,issued,event",
        },
        host=CROSSREF_HOST,
        interval=CROSSREF_INTERVAL,
        max_total_wait=CROSSREF_MAX_WAIT,
        timeout=30,
    )
    if rsp.status != "ok" or not isinstance(rsp.data, dict):
        return None
    out = []
    for item in (rsp.data.get("message") or {}).get("items") or []:
        found = (item.get("title") or [""])[0]
        if found and _titles_match(title, found):
            cand = crossref_candidate(item)
            if cand:
                out.append(cand)
    return out


def openalex_title_versions(title: str) -> Optional[List[Dict]]:
    """Published versions of a title found by an OpenAlex search (one search
    from the daily budget), or None when the lookup failed."""
    rsp = _openalex_get(
        OPENALEX_URL,
        {"search": _query_words(title), "per_page": 10, "select": OPENALEX_SELECT},
    )
    if rsp.status != "ok" or not isinstance(rsp.data, dict):
        return None
    out = []
    for w in rsp.data.get("results") or []:
        found = " ".join((w.get("display_name") or "").split())
        if found and _titles_match(title, found):
            out.extend(published_versions(w))
    return out


# Looked up by name at call time, so tests can replace them.
VENUE_LOOKUPS: Dict[str, Callable[[str], Optional[List[Dict]]]] = {
    "crossref_versions": lambda title: crossref_versions(title),
    "openalex_title_versions": lambda title: openalex_title_versions(title),
}


# --- the chain --------------------------------------------------------------------

# Looked up by name at call time, so tests can replace a source.
LOOKUPS: Dict[str, Callable[..., S2Lookup]] = {
    SEMANTIC_SCHOLAR: lambda *a: su.s2_lookup(*a),
    ARXIV: lambda *a: arxiv_lookup(*a),
    OPENALEX: lambda *a: openalex_lookup(*a),
}
# Cache tags; Semantic Scholar keeps the tag earlier runs cached under.
CACHE_TAGS = {
    SEMANTIC_SCHOLAR: "s2_title_search",
    ARXIV: "arxiv_title_search",
    OPENALEX: "openalex_title_search",
}

# Outcomes that another try could change.
TRANSIENT = (su.RATE_LIMITED, su.UNAVAILABLE, SKIPPED, su.ERROR)
# The reason reported when no source has the paper: a transient one first
# (a re-run may still find the paper), else the most specific answer.
_REASON_ORDER = TRANSIENT + (
    su.AFTER_CUTOFF,
    NO_ABSTRACT,
    su.BELOW_THRESHOLD,
    su.NO_MATCH,
)


@dataclass
class ChainResult:
    paper: Optional[Dict]
    reason: str
    # (source, reason, detail, queried: whether a request was made)
    attempts: List[tuple] = field(default_factory=list)

    @property
    def queried(self) -> bool:
        return any(a[3] for a in self.attempts)


class SourceChain:
    """Tries the sources in order for each candidate. A source that stays
    rate limited after all retries for ``max_consecutive_rate_limited``
    lookups in a row is switched off for the rest of the run (its cached
    results are still used)."""

    def __init__(
        self,
        order: Optional[List[str]] = None,
        max_consecutive_rate_limited: int = 5,
        resolve_venues: bool = True,
    ):
        self.order = resolve_order(order)
        # Look up the published venue of papers still cited as preprints
        # (Crossref, then an OpenAlex search; see resolve_venue).
        self.resolve_venues = resolve_venues
        unknown = [s for s in self.order if s not in SOURCE_NAMES]
        if unknown:
            raise ValueError(
                f"Unknown literature source(s) {unknown}; known: {list(SOURCE_NAMES)}"
            )
        self.max_consecutive = max_consecutive_rate_limited
        self.consecutive = Counter()
        self.disabled = set()
        self.stats = Counter()  # (source, outcome) -> count
        self.notices: List[str] = []

    def _lookup(self, source, title, year, cutoff):
        """(S2Lookup, queried): a cached success, else a live lookup unless
        the source is switched off."""
        state = {"queried": False}

        def compute():
            if source in self.disabled:
                state["result"] = S2Lookup(None, SKIPPED)
                return None
            state["queried"] = True
            result = LOOKUPS[source](title, year, cutoff)
            state["result"] = result
            return result.paper

        paper = llm.cache.memoize_json(
            "semantic_scholar", [CACHE_TAGS[source], title, year, cutoff], compute
        )
        if paper is not None:
            paper.setdefault("source", source)
            return S2Lookup(paper, su.FOUND), state["queried"]
        return state.get("result") or S2Lookup(None, su.NO_MATCH), state["queried"]

    def _note_rate_limit(self, source, result, queried):
        if not queried:
            return
        if result.reason != su.RATE_LIMITED:
            self.consecutive[source] = 0
            return
        self.consecutive[source] += 1
        spent = "daily budget" in (result.detail or "")
        if source not in self.disabled and (
            spent or self.consecutive[source] >= self.max_consecutive
        ):
            self.disabled.add(source)
            why = (
                result.detail
                if spent
                else f"{self.consecutive[source]} lookups in a row were rate "
                f"limited after retries (last: {result.detail or 'no detail'})"
            )
            self.notices.append(
                f"{SOURCE_LABELS[source]}: {why}; skipping its remaining "
                "uncached lookups for this run."
            )

    def find(
        self,
        title: str,
        year=None,
        cutoff=None,
        accept: Optional[Callable[[Dict], Optional[str]]] = None,
    ) -> ChainResult:
        """The first acceptable record. ``accept(record)`` returns None to
        accept or a drop reason (the chain then tries the next source)."""
        attempts = []
        for source in self.order:
            result, queried = self._lookup(source, title, year, cutoff)
            self._note_rate_limit(source, result, queried)
            if result.paper is not None:
                problem = accept(result.paper) if accept else None
                if problem is None:
                    paper = self._complete(result.paper, cutoff)
                    attempts.append((source, su.FOUND, "", queried))
                    self.stats[(source, su.FOUND)] += 1
                    return ChainResult(paper, su.FOUND, attempts)
                result = S2Lookup(None, problem)
            attempts.append((source, result.reason, result.detail, queried))
            self.stats[(source, result.reason)] += 1
        reasons = [a[1] for a in attempts]
        reason = next((r for r in _REASON_ORDER if r in reasons), su.NO_MATCH)
        return ChainResult(None, reason, attempts)

    def _work(self, doi: str) -> Optional[Dict]:
        if OPENALEX not in self.order or OPENALEX in self.disabled:
            return None
        return llm.cache.memoize_json(
            "openalex_works", ["work_versions", doi], lambda: openalex_work_by_doi(doi)
        )

    def _complete(self, paper: Dict, cutoff: Optional[str] = None) -> Dict:
        """For a preprint record (e.g. from arXiv): the citation count from
        OpenAlex by DOI (free), and the published version when one can be
        established, cited instead of the preprint (see published_for)."""
        if (
            paper.get("citationCount") is not None
            and paper.get("venueType") != "preprint"
        ):
            return paper
        ids = paper.get("externalIds") or {}
        arxiv_doi = f"10.48550/arxiv.{ids['ArXiv']}" if ids.get("ArXiv") else None
        key_doi = arxiv_doi or ids.get("DOI")
        work = self._work(key_doi) if key_doi else None
        if (
            paper.get("citationCount") is None
            and work
            and work["citationCount"] is not None
        ):
            paper = dict(
                paper,
                citationCount=work["citationCount"],
                citationCountSource=OPENALEX,
            )
        if paper.get("venueType") == "preprint":
            published = self.published_for(paper, work, cutoff)
            if published is None and self.resolve_venues:
                published = self.resolve_venue(paper, cutoff)
            if published is not None:
                paper = apply_published(paper, published)
        return paper

    def resolve_venue(self, paper: Dict, cutoff: Optional[str]) -> Optional[Dict]:
        """For a paper no free lookup could place: its published version from
        a title search on Crossref (free), then, if Crossref has none, on
        OpenAlex (one search from the daily budget). Titles must match and
        the choice follows choose_published. Results, including "no published
        version", are cached; failed lookups are not."""
        title = paper.get("title") or ""
        if not title:
            return None
        steps = [("crossref title search", "crossref_versions", crossref_versions)]
        if OPENALEX in self.order and OPENALEX not in self.disabled:
            steps.append(
                (
                    "openalex title search",
                    "openalex_title_versions",
                    openalex_title_versions,
                )
            )
        for via, tag, lookup in steps:
            versions = llm.cache.memoize_json(
                "venue_lookup", [tag, title], lambda: VENUE_LOOKUPS[tag](title)
            )
            self.stats[
                ("venues", via if versions is not None else f"{via} failed")
            ] += 1
            chosen = choose_published(versions, cutoff)
            if chosen is not None:
                self.stats[("venues", f"{via}: venue found")] += 1
                return dict(chosen, via=via)
        return None

    def published_for(self, paper, work, cutoff) -> Optional[Dict]:
        """The published version of a preprint record from the free
        lookups, or None. Candidates, each only when the titles agree
        (score >= 90): the published versions of the OpenAlex work behind the
        arXiv DOI (OpenAlex merges versions) and behind the journal DOI that
        arXiv lists, and a known venue and year named in arXiv's journal-ref.
        choose_published picks one; a version published after the cutoff is
        ignored (the preprint was what existed then)."""
        title = (paper.get("title") or "").lower()

        def same_title(other):
            return fuzz_ratio(title, (other or "").lower()) >= 90

        candidates = []
        if work and same_title(work["title"]):
            candidates += [dict(v, via="openalex") for v in work.get("versions") or []]
        doi = (paper.get("externalIds") or {}).get("DOI")
        if doi and not doi.startswith("10.48550/"):
            other = self._work(doi)
            if other and same_title(other["title"]):
                candidates += [
                    dict(v, via="openalex (arXiv DOI)")
                    for v in other.get("versions") or []
                ]
        named = venue_in_text(paper.get("journalRef"))
        if named:
            venue, kind, year = named
            candidates.append(
                {
                    "venue": venue,
                    "venueType": kind,
                    "year": year,
                    "date": None,
                    "doi": doi if doi and not doi.startswith("10.48550/") else None,
                    "workshop": is_workshop(venue),
                    "via": "arXiv journal-ref",
                }
            )
        return choose_published(candidates, cutoff)

    def summary_lines(self) -> List[str]:
        """Per-source outcome counts, one line per source in chain order."""
        lines = []
        for source in self.order:
            counts = {r: n for (s, r), n in self.stats.items() if s == source}
            if not counts:
                continue
            parts = ", ".join(
                f"{r}: {n}" for r, n in sorted(counts.items(), key=lambda kv: -kv[1])
            )
            lines.append(f"{SOURCE_LABELS[source]}: {parts}")
        venues = {r: n for (s, r), n in self.stats.items() if s == "venues"}
        if venues:
            lines.append(
                "venue lookup for remaining preprints: "
                + ", ".join(f"{r}: {n}" for r, n in sorted(venues.items()))
            )
        return lines


def apply_published(paper: Dict, published: Dict) -> Dict:
    """The record cited as its published version. publicationDate keeps the
    earliest public (preprint) date, which the cutoff filter uses; year,
    venue and entry type follow the published version; the arXiv id stays."""
    ids = dict(paper.get("externalIds") or {})
    if published.get("doi"):
        ids["DOI"] = published["doi"]
    kind = published["venueType"]
    return dict(
        paper,
        venue=published["venue"],
        venueType=kind,
        year=published["year"],
        journal=(
            {"name": published["venue"], "volume": None, "pages": None}
            if kind == "journal"
            else None
        ),
        externalIds=ids,
        publishedVia=published.get("via"),
        preprintYear=paper.get("year"),
    )


def reset_state() -> None:
    """Forgets a spent OpenAlex budget (for tests and long-lived processes)."""
    _openalex_budget_spent.clear()
