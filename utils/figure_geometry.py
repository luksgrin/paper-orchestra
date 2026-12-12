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

"""Printed figure sizes, derived from the paper's LaTeX template.

Figures are designed for the size they are printed at: the template's text
width (full-width figures) or column width (two-column templates). The
widths are read by compiling the template's preamble once (``\\the\\textwidth``,
``\\the\\columnwidth``), with a default when that is not possible.
"""

import os
import re
import shutil
import tempfile
import threading
from dataclasses import asdict, dataclass
from typing import Dict, Optional

from utils.figure_metrics import MIN_FONT_PT, TARGET_FONT_PT

CM_PER_PT = 2.54 / 72.27  # TeX points

# Used when the template cannot be probed: ICLR-like single column.
DEFAULT_TEXTWIDTH_CM = 13.97

# Aspect-ratio (width / height) bounds per figure kind: a plan's ratio is
# clamped into these, so a 21:9 request becomes 2:1 at most.
ASPECT_BOUNDS = {"diagram": (1.3, 2.0), "plot": (1.2, 1.8)}
# In a single-column template a plot is printed at this fraction of the text
# width (a full-width plot is oversized); diagrams use the full width.
SINGLE_COLUMN_PLOT_FRACTION = 0.75
# Labelled elements a figure can carry: about one per this many cm^2.
CM2_PER_LABEL = 6.0


@dataclass(frozen=True)
class PageGeometry:
    textwidth_cm: float = DEFAULT_TEXTWIDTH_CM
    columnwidth_cm: float = DEFAULT_TEXTWIDTH_CM
    font: str = "times"  # "times" or "cm" (Computer Modern)
    base_font_pt: int = 10
    probed: bool = False

    @property
    def two_column(self) -> bool:
        return self.textwidth_cm - self.columnwidth_cm > 1.0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class FigureSize:
    width_cm: float
    height_cm: float
    placement: str  # "full" (text width) or "column"
    min_font_pt: float = MIN_FONT_PT
    target_font_pt: float = TARGET_FONT_PT

    @property
    def width_in(self) -> float:
        return self.width_cm / 2.54

    @property
    def height_in(self) -> float:
        return self.height_cm / 2.54

    @property
    def max_labels(self) -> int:
        return max(6, min(30, round(self.width_cm * self.height_cm / CM2_PER_LABEL)))

    def spec(self) -> str:
        """The print-size requirements, for figure prompts."""
        where = "the full text width" if self.placement == "full" else "column width"
        return (
            f"Printed size: {self.width_cm:.1f} cm wide x {self.height_cm:.1f} cm "
            f"tall ({where} of the paper); the figure is printed at this size, "
            f"without scaling. Smallest text: {self.min_font_pt:.0f} pt at this "
            f"size (aim for {self.target_font_pt:.1f} pt; tick labels, legends and "
            f"annotations included). At this size the figure can carry about "
            f"{self.max_labels} labelled elements (boxes, annotations, value "
            "labels; axis tick labels not counted): merge, abbreviate or leave "
            "out secondary details to stay within that."
        )


def _parse_aspect(aspect_ratio: str) -> Optional[float]:
    try:
        w, h = str(aspect_ratio).split(":")
        value = float(w) / float(h)
        return value if value > 0 else None
    except (ValueError, ZeroDivisionError):
        return None


def figure_size(
    geometry: PageGeometry, task_name: str, aspect_ratio: str = "16:9"
) -> FigureSize:
    """Printed size of a figure: width from the template, height from the
    plan's aspect ratio clamped to sensible bounds for the figure kind."""
    low, high = ASPECT_BOUNDS.get(task_name, ASPECT_BOUNDS["plot"])
    aspect = min(max(_parse_aspect(aspect_ratio) or 1.6, low), high)
    if task_name == "diagram" or (geometry.two_column and aspect >= 1.8):
        placement, width = "full", geometry.textwidth_cm
    elif geometry.two_column:
        placement, width = "column", geometry.columnwidth_cm
    else:
        placement = "column"
        width = geometry.textwidth_cm * SINGLE_COLUMN_PLOT_FRACTION
    return FigureSize(round(width, 2), round(width / aspect, 2), placement)


# --- probing the template -------------------------------------------------------------

_lock = threading.Lock()
_cache: Dict[str, PageGeometry] = {}

_PROBE = (
    "\\typeout{PO-TEXTWIDTH=\\the\\textwidth}"
    "\\typeout{PO-COLUMNWIDTH=\\the\\columnwidth}"
    "\\end{document}\n"
)


def _font_and_size(preamble: str, styles: str = ""):
    times = (
        r"\\(usepackage|RequirePackage)(\[[^]]*\])?\{[^}]*(times|mathptmx|newtx|ptm)"
    )
    font = "times" if re.search(times, preamble + styles) else "cm"
    match = re.search(r"\\documentclass\[([^]]*)\]", preamble)
    size = 10
    if match:
        found = re.search(r"\b(10|11|12)pt\b", match.group(1))
        if found:
            size = int(found.group(1))
    return font, size


def probe_page_geometry(template_dir: Optional[str]) -> PageGeometry:
    """The template's text and column widths (cached per template)."""
    key = os.path.abspath(template_dir) if template_dir else ""
    with _lock:
        if key in _cache:
            return _cache[key]
    geometry = _probe(template_dir) if template_dir else None
    geometry = geometry or PageGeometry()
    with _lock:
        _cache[key] = geometry
    return geometry


def _probe(template_dir: str) -> Optional[PageGeometry]:
    template = os.path.join(template_dir, "template.tex")
    if not os.path.isfile(template):
        return None
    with open(template, encoding="utf-8", errors="replace") as f:
        source = f.read()
    styles = ""
    for name in sorted(os.listdir(template_dir)):
        if name.endswith((".sty", ".cls")):
            with open(
                os.path.join(template_dir, name), encoding="utf-8", errors="replace"
            ) as f:
                styles += f.read()
    font, size = _font_and_size(source.split("\\begin{document}")[0], styles)
    if "\\begin{document}" not in source:
        return PageGeometry(font=font, base_font_pt=size)
    from utils import os_sandbox
    from utils.plot_sandbox import (
        configured_isolation_level,
        find_pdflatex,
        run_sandboxed,
        sandbox_env,
    )

    pdflatex = find_pdflatex()
    if pdflatex is None:
        return PageGeometry(font=font, base_font_pt=size)
    scratch = os.path.realpath(tempfile.mkdtemp(prefix="po-geom-"))
    try:
        for name in os.listdir(template_dir):
            src = os.path.join(template_dir, name)
            if os.path.isfile(src):
                shutil.copy(src, scratch)
        head = source.split("\\begin{document}")[0]
        with open(os.path.join(scratch, "probe.tex"), "w", encoding="utf-8") as f:
            f.write(head + "\\begin{document}\n" + _PROBE)
        env = sandbox_env(
            scratch,
            {
                "PATH": os.path.dirname(pdflatex) + ":/usr/bin:/bin",
                "openin_any": "p",
                "openout_any": "p",
                "shell_escape": "f",
            },
        )
        try:
            kind = os_sandbox.resolve_isolation(configured_isolation_level())
        except os_sandbox.SandboxUnavailableError:
            kind = "process"
        run = run_sandboxed(
            [pdflatex, "-no-shell-escape", "-interaction=nonstopmode", "probe.tex"],
            cwd=scratch,
            env=env,
            timeout=60,
            isolation=kind,
            read_paths=os_sandbox.tex_read_paths(pdflatex),
        )
        text = run.stdout
        log_path = os.path.join(scratch, "probe.log")
        if os.path.exists(log_path):
            with open(log_path, encoding="utf-8", errors="replace") as f:
                text += f.read()
        tw = re.search(r"PO-TEXTWIDTH=([0-9.]+)pt", text)
        cw = re.search(r"PO-COLUMNWIDTH=([0-9.]+)pt", text)
        if not tw:
            return PageGeometry(font=font, base_font_pt=size)
        textwidth = float(tw.group(1)) * CM_PER_PT
        columnwidth = float(cw.group(1)) * CM_PER_PT if cw else textwidth
        return PageGeometry(
            textwidth_cm=round(textwidth, 2),
            columnwidth_cm=round(columnwidth, 2),
            font=font,
            base_font_pt=size,
            probed=True,
        )
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
