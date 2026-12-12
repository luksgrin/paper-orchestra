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

"""Venue names and author names as they should appear in a bibliography.

``normalize_venue`` maps the verbose or doubled venue strings that metadata
services return ("IEEE Computer Society Conference on Computer Vision and
Pattern Recognition/Proceedings - IEEE Computer ...") to one canonical name
per well-known ML/CV/NLP venue, and otherwise only cleans up doubling;
unknown venues keep their name. ``venue_in_text`` recognizes a known venue
and year in free text such as an arXiv journal-ref ("Accepted at ICLR 2021").
"""

import re
from typing import List, Optional, Tuple

# (canonical name, kind, patterns on the cleaned lowercase venue string,
#  abbreviations recognized in free text). Order matters: workshops first.
VENUES: List[Tuple[str, str, List[str], List[str]]] = [
    (
        "IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (CVPRW)",
        "conference",
        [
            r"computer vision and pattern recognition workshops?\b",
            r"^cvprw?\s*workshops?$",
        ],
        ["CVPRW"],
    ),
    (
        "IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)",
        "conference",
        [r"computer vision and pattern recognition", r"^cvpr$"],
        ["CVPR"],
    ),
    (
        "IEEE/CVF International Conference on Computer Vision (ICCV)",
        "conference",
        [r"^(ieee(/cvf)? )?international conference on computer vision$", r"^iccv$"],
        ["ICCV"],
    ),
    (
        "European Conference on Computer Vision (ECCV)",
        "conference",
        [
            r"^european conference on computer vision$",
            r"^eccv$",
            r"^computer vision\W+eccv\b",  # Springer's "Computer Vision – ECCV 2022"
        ],
        ["ECCV"],
    ),
    (
        "IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)",
        "conference",
        [r"winter conference on applications of computer vision", r"^wacv$"],
        ["WACV"],
    ),
    (
        "British Machine Vision Conference (BMVC)",
        "conference",
        [r"^british machine vision conference$", r"^bmvc$"],
        ["BMVC"],
    ),
    (
        "Advances in Neural Information Processing Systems (NeurIPS)",
        "conference",
        [r"neural information processing systems", r"^neurips$", r"^nips$"],
        ["NeurIPS", "NIPS"],
    ),
    (
        "International Conference on Machine Learning (ICML)",
        "conference",
        [r"^international conference on machine learning$", r"^icml$"],
        ["ICML"],
    ),
    (
        "International Conference on Learning Representations (ICLR)",
        "conference",
        [r"^international conference on learning representations$", r"^iclr$"],
        ["ICLR"],
    ),
    (
        "International Conference on Artificial Intelligence and Statistics (AISTATS)",
        "conference",
        [r"artificial intelligence and statistics", r"^aistats$"],
        ["AISTATS"],
    ),
    (
        "AAAI Conference on Artificial Intelligence (AAAI)",
        "conference",
        [
            r"^(proceedings of the )?aaai conference on artificial intelligence$",
            r"^aaai$",
        ],
        ["AAAI"],
    ),
    (
        "International Joint Conference on Artificial Intelligence (IJCAI)",
        "conference",
        [r"^international joint conference on artificial intelligence$", r"^ijcai$"],
        ["IJCAI"],
    ),
    (
        "Annual Meeting of the Association for Computational Linguistics (ACL)",
        "conference",
        [
            r"annual meeting of the association for computational linguistics",
            # OpenAlex's name for the ACL meeting proceedings
            r"association for computational linguistics\. meeting$",
            r"^acl$",
        ],
        ["ACL"],
    ),
    (
        "Conference on Empirical Methods in Natural Language Processing (EMNLP)",
        "conference",
        [r"empirical methods in natural language processing", r"^emnlp$"],
        ["EMNLP"],
    ),
    (
        "Conference of the North American Chapter of the Association for "
        "Computational Linguistics (NAACL)",
        "conference",
        [
            r"north american chapter of the association for computational linguistics",
            r"^naacl",
        ],
        ["NAACL"],
    ),
    (
        "Conference of the European Chapter of the Association for "
        "Computational Linguistics (EACL)",
        "conference",
        [
            r"european chapter of the association for computational linguistics",
            r"^eacl$",
        ],
        ["EACL"],
    ),
    (
        "Transactions of the Association for Computational Linguistics",
        "journal",
        [r"^transactions of the association for computational linguistics$", r"^tacl$"],
        ["TACL"],
    ),
    (
        "IEEE Transactions on Pattern Analysis and Machine Intelligence",
        "journal",
        [r"transactions on pattern analysis and machine intelligence", r"^tpami$"],
        ["TPAMI"],
    ),
    (
        "International Journal of Computer Vision",
        "journal",
        [r"^international journal of computer vision$", r"^ijcv$"],
        ["IJCV"],
    ),
    (
        "IEEE Transactions on Image Processing",
        "journal",
        [r"^ieee transactions on image processing$"],
        [],
    ),
    (
        "IEEE Transactions on Neural Networks and Learning Systems",
        "journal",
        [r"transactions on neural networks and learning systems"],
        [],
    ),
    (
        "Journal of Machine Learning Research",
        "journal",
        [r"^journal of machine learning research$", r"^jmlr$"],
        ["JMLR"],
    ),
    (
        "Transactions on Machine Learning Research",
        "journal",
        [r"^transactions on machine learning research$", r"^tmlr$"],
        ["TMLR"],
    ),
]


def _clean(name: str) -> str:
    """Collapses doubled and slash-joined names: "A/Proceedings - A/Proceedings"
    -> "A"; drops a leading "Proceedings of (the)" and a trailing year."""
    name = " ".join(name.split())
    parts = [p.strip() for p in name.split(" - ")]
    if len(parts) == 2 and parts[0].lower() == parts[1].lower():
        name = parts[0]
    name = re.sub(r"/proceedings$", "", name, flags=re.I)
    pieces = [p.strip() for p in name.split("/")]
    if len(pieces) == 2 and pieces[0].lower() == pieces[1].lower():
        name = pieces[0]
    return name.strip(" .,")


def normalize_venue(name: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    """(canonical name, kind) for a known venue, else (cleaned name, None)."""
    if not name:
        return name, None
    cleaned = _clean(name)
    key = cleaned.lower()
    if re.match(r"^arxiv\b", key):  # "arXiv (Cornell University)", "arXiv.org"
        return "arXiv", None
    key = re.sub(r"^(proceedings of (the )?)", "", key)
    key = re.sub(r"^\d{4} ", "", key)  # "2021 IEEE/CVF Conference ..."
    key = re.sub(r"\s*\(\w+\)$", "", key)  # a trailing "(CVPR)"
    key = re.sub(r",? ?\d{4}$", "", key).strip()
    for canonical, kind, patterns, _ in VENUES:
        if any(re.search(p, key) for p in patterns):
            return canonical, kind
    return cleaned, None


def venue_in_text(text: Optional[str]) -> Optional[Tuple[str, str, int]]:
    """(canonical name, kind, year) when free text names exactly one known
    venue by its abbreviation together with a year, e.g. "ICLR 2021" or
    "Accepted at CVPR'22"; None otherwise (no guessing)."""
    if not text:
        return None
    found = []
    for canonical, kind, _, abbrevs in VENUES:
        for abbrev in abbrevs:
            m = re.search(
                rf"(?<![A-Za-z]){re.escape(abbrev)}(?![A-Za-z])\s*(?:'|’)?\s*((?:19|20)?\d\d)\b",
                text,
            )
            if m:
                year = int(m.group(1))
                year = year + 2000 if year < 100 else year
                found.append((canonical, kind, year))
                break
    if "workshop" in text.lower():  # a workshop is not the main venue
        found = [f for f in found if "Workshop" in f[0]]
    unique = set(found)
    if len(unique) == 1:
        return unique.pop()
    return None


_SUFFIXES = {"jr", "jr.", "sr", "sr.", "ii", "iii", "iv"}


def normalize_author(name: Optional[str]) -> Optional[str]:
    """ "Last, First" -> "First Last"; anything else unchanged."""
    if not name or name.count(",") != 1:
        return name
    last, first = (p.strip() for p in name.split(","))
    if not last or not first or first.lower() in _SUFFIXES:
        return name
    return f"{first} {last}"
