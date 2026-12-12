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

"""BibTeX entries for the literature agent's papers."""

import re

# LaTeX special characters in field text. Braces are dropped rather than
# escaped: BibTeX counts \\{ as a brace too, so a lone one unbalances the entry.
_ESCAPES = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
    "{": "",
    "}": "",
}
_ESCAPE_RE = re.compile("|".join(re.escape(c) for c in _ESCAPES))


def latex_escape(text) -> str:
    """Field text safe for BibTeX and LaTeX: special characters escaped,
    whitespace collapsed."""
    if text is None:
        return ""
    text = " ".join(str(text).split())
    return _ESCAPE_RE.sub(lambda m: _ESCAPES[m.group(0)], text)


_WORD_RE = re.compile(r"[^\W_]+")


def _escape_chars(text: str) -> str:
    return _ESCAPE_RE.sub(lambda m: _ESCAPES[m.group(0)], text)


def _needs_protection(word: str, prev: str) -> bool:
    """Whether BibTeX must keep this word's capitalization: mixed case after
    the first letter (ViT, DeiT, AdamW, ImageNet, bert2BERT), an acronym of
    two or more capitals (BERT, CIFAR), capitals with digits (3D), or a
    single capital after a hyphen (PHI-S)."""
    upper = sum(c.isupper() for c in word)
    lower = sum(c.islower() for c in word)
    if upper == 0:
        return False
    if lower and any(c.isupper() for c in word[1:]):
        return True
    if not lower and upper >= 2:
        return True
    if not lower and any(c.isdigit() for c in word):
        return True
    return not lower and len(word) == 1 and prev.endswith("-")


def bibtex_title(title) -> str:
    """The title escaped for BibTeX, with braces around the words whose
    capitalization the bibliography style must not change (see
    _needs_protection), and around a capitalized word that starts a new
    sentence after "?" or "!" (styles already keep the word after a colon).
    A title from a source in all capitals or all lowercase is left to the
    style: protecting it would keep the shouting, and there is nothing to
    protect in lowercase."""
    if title is None:
        return ""
    text = " ".join(str(title).split())
    if not any(c.islower() for c in text) or not any(c.isupper() for c in text):
        return latex_escape(text)
    out, pos = [], 0
    for m in _WORD_RE.finditer(text):
        prev = text[pos : m.start()]
        out.append(_escape_chars(prev))
        word = m.group(0)
        sentence_start = re.search(r"[?!]\s+$", text[: m.start()]) is not None
        if _needs_protection(word, prev) or (sentence_start and word[0].isupper()):
            out.append("{" + word + "}")
        else:
            out.append(word)
        pos = m.end()
    out.append(_escape_chars(text[pos:]))
    return "".join(out)


def bibtex_entry(p) -> str:
    """One entry for a PaperData-like object.

    - A preprint (arXiv, or a repository in OpenAlex), or a paper with no
      known venue, without a journal: @misc, with "arXiv preprint arXiv:ID"
      as howpublished plus eprint and archivePrefix when there is an arXiv
      id; an arXiv journal-ref goes into note.
    - With a journal: @article (journal, volume, pages).
    - Otherwise: @inproceedings with the venue as booktitle.
    """
    authors = " and ".join(latex_escape(a) for a in p.authors) if p.authors else ""
    fields = [("title", bibtex_title(p.title)), ("author", authors or "Unknown")]
    preprint = getattr(p, "venue_type", None) == "preprint"
    if (preprint or not p.venue) and not p.journal:
        entry_type = "misc"
        arxiv_id = getattr(p, "arxiv_id", None)
        if arxiv_id:
            fields.append(("howpublished", f"arXiv preprint arXiv:{arxiv_id}"))
        elif p.venue:
            fields.append(("howpublished", latex_escape(p.venue)))
        fields.append(("year", str(p.year)))
        if arxiv_id:
            fields += [("eprint", arxiv_id), ("archivePrefix", "arXiv")]
        if getattr(p, "journal_ref", None):
            fields.append(("note", latex_escape(p.journal_ref)))
        if getattr(p, "url", None):
            fields.append(("url", p.url))
    elif p.journal:
        entry_type = "article"
        fields.append(("journal", latex_escape(p.journal)))
        fields.append(("year", str(p.year)))
    else:
        entry_type = "inproceedings"
        fields.append(("booktitle", latex_escape(p.venue)))
        fields.append(("year", str(p.year)))
    if entry_type != "misc":
        if p.volume:
            fields.append(("volume", latex_escape(p.volume)))
        if p.pages:
            fields.append(("pages", latex_escape(p.pages)))
        # A published version found from its preprint keeps the arXiv id and
        # gets the publisher DOI.
        if getattr(p, "published_via", None):
            doi = getattr(p, "doi", None)
            if doi and not doi.startswith("10.48550/"):
                fields.append(("doi", doi))
            if getattr(p, "arxiv_id", None):
                fields += [("eprint", p.arxiv_id), ("archivePrefix", "arXiv")]
    body = ",\n".join(f"  {name}={{{value}}}" for name, value in fields)
    return f"@{entry_type}{{{p.citation_key},\n{body}\n}}"
