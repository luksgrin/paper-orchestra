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

"""Cheap checks on model-written LaTeX, and what the template defines.

* ``find_latex_problems``: brace and environment balance, document
  envelope. Run before compiling a full paper a model wrote, so a dropped
  ``}`` is reported with its line instead of as a pdflatex emergency stop.
* ``latex_log_errors``: the first errors of a pdflatex log, short enough to
  send back to the model.
* ``apply_edits``: applies ``{"find", "replace"}`` edits from a repair call.
* ``template_macros_summary``: the packages and macros a template loads, for
  prompts, so the model does not assume macros that are not defined (an
  ``\\mathbb{1}`` indicator printed a wrong glyph in an early run).
"""

import json
import os
import re
from typing import Dict, List, Optional, Sequence, Tuple

_COMMENT = re.compile(r"(?<!\\)%.*")
_VERB = re.compile(r"\\verb\*?(.).*?\1")
# Environments whose body is not LaTeX (braces inside do not count).
_RAW_ENVS = ("verbatim", "lstlisting", "minted", "comment")


def _strip(tex: str) -> List[str]:
    """Lines with comments, \\verb and raw environments blanked out."""
    lines, raw = [], None
    for line in tex.splitlines():
        if raw is not None:
            if re.search(r"\\end\{%s\}" % re.escape(raw), line):
                raw = None
            lines.append("")
            continue
        m = re.search(r"\\begin\{(%s)\*?\}" % "|".join(_RAW_ENVS), line)
        if m:
            raw = m.group(1)
            lines.append(line[: m.start()])
            continue
        line = _VERB.sub("", line)
        line = _COMMENT.sub("", line)
        lines.append(
            line.replace("\\\\", "  ").replace("\\{", "  ").replace("\\}", "  ")
        )
    return lines


def _snippet(line: str, col: int, width: int = 60) -> str:
    start = max(0, col - 15)
    return line[start : start + width].strip()


def find_latex_problems(tex: str, full_document: bool = True) -> List[str]:
    """Human-readable problems, each naming a line; empty if none found.

    Checks: every ``{`` closed by a ``}`` (an unclosed one is reported at
    the line where it opened), no stray ``}``, ``\\begin``/``\\end`` pairs
    matching, and (for a full document) ``\\documentclass``,
    ``\\begin{document}`` and ``\\end{document}`` present once.
    """
    raw_lines = tex.splitlines()
    lines = _strip(tex)
    problems: List[str] = []

    opens: List[Tuple[int, int]] = []
    for n, line in enumerate(lines, 1):
        for col, ch in enumerate(line):
            if ch == "{":
                opens.append((n, col))
            elif ch == "}":
                if opens:
                    opens.pop()
                else:
                    problems.append(
                        f"line {n}: a '}}' closes nothing: "
                        f'"{_snippet(raw_lines[n - 1], col)}"'
                    )
    for n, col in opens[:5]:
        problems.append(
            f"line {n}: a '{{' is never closed: \"{_snippet(raw_lines[n - 1], col)}\""
        )

    stack: List[Tuple[str, int]] = []
    for n, line in enumerate(lines, 1):
        for m in re.finditer(r"\\(begin|end)\s*\{([^}]*)\}", line):
            kind, name = m.groups()
            if kind == "begin":
                stack.append((name, n))
            elif stack and stack[-1][0] == name:
                stack.pop()
            elif any(s[0] == name for s in stack):
                while stack and stack[-1][0] != name:
                    open_name, open_line = stack.pop()
                    problems.append(
                        f"line {open_line}: \\begin{{{open_name}}} is closed by "
                        f"\\end{{{name}}} on line {n} (expected \\end{{{open_name}}})"
                    )
                stack.pop()
            elif stack and stack[-1][0].rstrip("*") == name.rstrip("*"):
                # figure* closed by \end{figure} (or the reverse)
                open_name, open_line = stack.pop()
                problems.append(
                    f"line {n}: \\end{{{name}}} closes \\begin{{{open_name}}} from "
                    f"line {open_line} (expected \\end{{{open_name}}})"
                )
            else:
                problems.append(f"line {n}: \\end{{{name}}} without \\begin{{{name}}}")
    for name, n in stack:
        problems.append(f"line {n}: \\begin{{{name}}} is never closed")

    if full_document:
        body = "\n".join(lines)
        for token in ("\\documentclass", "\\begin{document}", "\\end{document}"):
            count = body.count(token)
            if count != 1:
                problems.append(
                    f"{token} appears {count} times (expected once)"
                    + (
                        " - the document may be cut off"
                        if token.startswith("\\end")
                        else ""
                    )
                )
    return problems


def latex_log_errors(log_text: str, max_errors: int = 3, context: int = 6) -> str:
    """The first pdflatex errors of a log (lines starting with '!') with the
    lines that follow them (which name the source line, ``l.123``)."""
    lines = log_text.splitlines()
    out, found = [], 0
    for i, line in enumerate(lines):
        if line.startswith("!") or line.startswith("Runaway argument"):
            out.extend(lines[i : i + context])
            out.append("...")
            found += 1
            if found >= max_errors:
                break
    return "\n".join(out).strip()


def read_log_errors(work_dir: str, texfile_name: str) -> str:
    path = os.path.join(work_dir, f"{texfile_name}.log")
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return latex_log_errors(f.read())
    except OSError:
        return ""


def apply_edits(tex: str, edits: Sequence[Dict[str, str]]) -> Tuple[str, List[str]]:
    """Applies exact find/replace edits; returns (new text, failures).

    An edit applies only if its ``find`` text occurs exactly once in the
    current text; otherwise it is skipped and reported.
    """
    failures = []
    for i, edit in enumerate(edits or [], 1):
        if not isinstance(edit, dict):
            failures.append(f"edit {i}: not an object")
            continue
        find, replace = edit.get("find"), edit.get("replace")
        if not isinstance(find, str) or not find or not isinstance(replace, str):
            failures.append(f"edit {i}: needs non-empty 'find' and a 'replace' string")
            continue
        count = tex.count(find)
        if count != 1:
            failures.append(
                f"edit {i}: 'find' text occurs {count} times (must be exactly once): "
                f"{find[:80]!r}"
            )
            continue
        tex = tex.replace(find, replace, 1)
    return tex, failures


def numbered(tex: str, lines: Optional[Sequence[int]] = None, radius: int = 2) -> str:
    """Excerpts of ``tex`` with line numbers around the given lines."""
    all_lines = tex.splitlines()
    wanted = set()
    for n in lines or []:
        wanted.update(range(max(1, n - radius), min(len(all_lines), n + radius) + 1))
    out, prev = [], None
    for n in sorted(wanted):
        if prev is not None and n != prev + 1:
            out.append("...")
        out.append(f"{n:5d}| {all_lines[n - 1]}")
        prev = n
    return "\n".join(out)


def problem_lines(text: str) -> List[int]:
    """Source line numbers mentioned in problems or a pdflatex log excerpt."""
    nums = [int(n) for n in re.findall(r"\bline (\d+)", text)]
    nums += [int(n) for n in re.findall(r"\bl\.(\d+)", text)]
    return sorted(set(nums))


# --- what a template defines --------------------------------------------------------

_DEF_RE = re.compile(
    r"\\(?:newcommand|renewcommand|providecommand|DeclareMathOperator)\*?\s*"
    r"\{?\\([A-Za-z]+|.)\}?(?:\[(\d)\])?(?:\[[^\]]*\])?\s*(\{.*)?$"
    r"|\\def\\([A-Za-z]+|.)((?:#\d)*)\s*(\{.*)?$"
)
_PKG_RE = re.compile(r"\\(?:usepackage|RequirePackage)(?:\[[^\]]*\])?\{([^}]*)\}")
_INPUT_RE = re.compile(r"\\(?:input|include)\{([^}]*)\}")
# Commands models often assume; their definitions are shown when the
# template defines them, since the template's meaning may differ.
_NOTABLE = {"1", "E", "R", "N", "eps", "KL", "Var", "Cov", "argmin", "argmax"}


def _source_files(tex: str, base_dir: str, seen=None) -> List[Tuple[str, str]]:
    seen = seen if seen is not None else set()
    files = []
    for name in _INPUT_RE.findall("\n".join(_strip(tex))):
        name = name.strip()
        candidates = [name, name + ".tex"]
        for cand in candidates:
            path = os.path.join(base_dir, cand)
            if os.path.isfile(path) and path not in seen:
                seen.add(path)
                with open(path, encoding="utf-8", errors="replace") as f:
                    text = f.read()
                files.append((cand, text))
                files += _source_files(text, base_dir, seen)
                break
    return files


def template_macros_summary(tex: str, base_dir: Optional[str] = None) -> str:
    """Packages and macros available to ``tex`` (its preamble plus the files
    it \\input s from ``base_dir``), for a prompt."""
    preamble = tex.split("\\begin{document}")[0]
    sources = [("the document preamble", preamble)]
    if base_dir:
        sources += _source_files(preamble, base_dir)

    packages, macros, shown = [], [], []
    for _, text in sources:
        for line in _strip(text):
            for group in _PKG_RE.findall(line):
                packages += [p.strip() for p in group.split(",") if p.strip()]
            m = _DEF_RE.search(line.strip())
            if not m:
                continue
            name = m.group(1) or m.group(4)
            body = (m.group(3) or m.group(6) or "").strip()
            if name and name not in macros:
                macros.append(name)
                if name in _NOTABLE or "\\ref" in body:
                    shown.append(f"\\{name}{m.group(5) or ''} = {body[:80]}")
    out = []
    out.append(
        "Packages loaded: "
        + (", ".join(dict.fromkeys(packages)) or "(none found)")
        + " (plus whatever the document class and style files load)."
    )
    if macros:
        out.append("Macros the template defines: " + " ".join("\\" + n for n in macros))
    if shown:
        out.append(
            "Definitions to note (they may differ from what you expect):\n  "
            + "\n  ".join(shown)
        )
    return "\n".join(out)


MACRO_RULES = (
    "Use only commands that LaTeX itself, the loaded packages and the template's "
    "own macros provide (listed under TEMPLATE PACKAGES AND MACROS). If you need "
    "any other command, define it with \\newcommand in the preamble, or add the "
    "\\usepackage it needs, before using it. Do not assume a macro means what it "
    "means elsewhere: check the listed definitions (for example, a template's "
    "\\eqref may already print the word 'equation'). For an indicator function "
    "do not write \\mathbb{1} (\\mathbb has no digits and prints a wrong glyph); "
    "use the template's \\1 if it defines one, otherwise \\mathbf{1}."
)


# --- figures drawn at their printed size ----------------------------------------------

_INCLUDE_RE = re.compile(r"\\includegraphics\s*(\[[^\]]*\])?\s*\{([^}]*)\}")
_SCALING_KEYS = ("width", "height", "totalheight", "scale")


def sized_figure_names(info_path: str) -> List[str]:
    """File names of the figures in ``figures/info.json`` that were drawn at
    their printed size (entries with a numeric ``width_cm``)."""
    try:
        with open(info_path, encoding="utf-8") as f:
            entries = json.load(f)
    except (OSError, ValueError):
        return []
    names = []
    for entry in entries if isinstance(entries, list) else []:
        if not isinstance(entry, dict):
            continue
        width = entry.get("width_cm")
        if isinstance(width, (int, float)) and not isinstance(width, bool):
            name = entry.get("name") or ""
            if name:
                names.append(name)
    return names


def _stem(path: str) -> str:
    return os.path.splitext(os.path.basename(path.strip()))[0]


def strip_figure_scaling(tex: str, names: Sequence[str]) -> Tuple[str, List[str]]:
    """Removes width/height/scale options from ``\\includegraphics`` of the
    named figures (they are drawn at their printed size; scaling them shrinks
    their text). Returns (new text, names that were changed)."""
    stems = {_stem(n) for n in names}
    changed: List[str] = []
    if not stems:
        return tex, changed

    def fix(m):
        opts, path = m.group(1), m.group(2)
        if not opts or _stem(path) not in stems:
            return m.group(0)
        kept = [
            o
            for o in opts[1:-1].split(",")
            if o.strip() and o.split("=")[0].strip() not in _SCALING_KEYS
        ]
        if len(kept) == len([o for o in opts[1:-1].split(",") if o.strip()]):
            return m.group(0)
        changed.append(os.path.basename(path.strip()))
        new_opts = "[" + ",".join(o.strip() for o in kept) + "]" if kept else ""
        return "\\includegraphics" + new_opts + "{" + path + "}"

    return _INCLUDE_RE.sub(fix, tex), changed
