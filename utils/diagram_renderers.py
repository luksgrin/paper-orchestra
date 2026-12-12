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

"""Code-rendered diagrams: the model writes code, a sandbox draws it.

Used for figures planned as diagrams when no image-generation model is
configured. Two renderers share one interface so they can be compared:

* ``matplotlib``: Python code (patches, arrows, text) run by
  ``utils.plot_sandbox.run_matplotlib``; JPEG for the critic plus a PDF.
* ``tikz``: one ``tikzpicture`` environment, placed by us into a fixed
  ``standalone`` preamble (paper font and size, a colour palette, ready-made
  styles), compiled by pdflatex in the same sandbox; PDF plus a JPEG.

Both draw at the figure's printed size (``utils.figure_geometry``), so the
PDF goes into the paper without scaling, and both return a ``RenderResult``
with a vector PDF for the paper and a JPEG raster for the critic and the
section writer.
"""

import re
from typing import Dict, Optional

from utils.figure_geometry import FigureSize, PageGeometry
from utils.plot_sandbox import (
    DEFAULT_TIMEOUT_SEC,
    RenderResult,
    extract_code,
    run_matplotlib,
    run_tikz,
)

RENDERER_NAMES = ("matplotlib", "tikz")

OUTPUT_CONTRACT = "Return exactly one fenced code block and nothing else."


class DiagramRenderer:
    name = ""
    languages = ()
    system_prompt = ""
    # (text found in an error, hint added to the repair request)
    error_hints = ()

    def instructions(self, size: FigureSize, geometry: PageGeometry) -> str:
        raise NotImplementedError

    def code_prompt(
        self,
        description: str,
        size: FigureSize,
        geometry: PageGeometry,
        previous_code: Optional[str] = None,
        previous_problem: Optional[str] = None,
    ) -> str:
        prompt = (
            f"{self.instructions(size, geometry)}\n\n"
            f"{size.spec()}\n\n"
            f"Detailed description of the diagram:\n{description}\n"
        )
        if previous_code and previous_problem:
            prompt += (
                "\nThe previous code for this diagram has a problem. Fix it and "
                "return the complete corrected code.\n"
                f"Previous code:\n```\n{previous_code}\n```\n"
                f"Problem:\n{previous_problem}\n"
            )
            prompt += "".join(
                f"Hint: {hint}\n"
                for pattern, hint in self.error_hints
                if pattern in previous_problem
            )
        return prompt + f"\n{OUTPUT_CONTRACT}"

    def render(
        self,
        answer: str,
        size: Optional[FigureSize] = None,
        geometry: Optional[PageGeometry] = None,
        timeout: float = DEFAULT_TIMEOUT_SEC,
    ) -> RenderResult:
        raise NotImplementedError


class MatplotlibDiagramRenderer(DiagramRenderer):
    name = "matplotlib"
    languages = ("python", "py")
    system_prompt = (
        "You are an expert scientific illustrator who draws publication-quality "
        "method diagrams with Python and matplotlib. " + OUTPUT_CONTRACT
    )

    def instructions(self, size, geometry):
        family = "serif" if geometry.font == "times" else "sans-serif"
        return f"""Write a self-contained Python script that draws the diagram described below with matplotlib.

Requirements:
- Use only matplotlib and numpy. Draw with patches (FancyBboxPatch, Rectangle, Circle, Polygon), arrows (FancyArrowPatch or ax.annotate with arrowprops) and ax.text. Do not load images, do not read or write files, and do not call plt.show() or plt.savefig(); the figure is saved for you.
- Create the figure with fig = plt.figure(figsize=({size.width_in:.2f}, {size.height_in:.2f})), the printed size in inches, and one axes covering it: ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, {size.width_cm:.1f}); ax.set_ylim(0, {size.height_cm:.1f}); ax.axis("off"). One data unit is then one centimetre on paper; place every element at explicit coordinates in cm.
- Give every text an explicit fontsize in points, at least {size.min_font_pt:.0f} (8 to 9 for labels), with plt.rcParams["font.family"] = "{family}".
- Make every box large enough for its text at that size and keep at least 0.2 cm between elements so nothing overlaps.
- White background, a restrained colour palette, consistent line widths (0.8 to 1.2 pt). No figure title or caption."""

    def render(self, answer, size=None, geometry=None, timeout=DEFAULT_TIMEOUT_SEC):
        code = extract_code(answer, self.languages)
        return run_matplotlib(code, timeout=timeout, want_pdf=True)


# --- TikZ ---------------------------------------------------------------------------

TIKZ_LIBRARIES = (
    "arrows.meta,positioning,fit,backgrounds,calc,shapes.geometric,"
    "shapes.misc,decorations.pathreplacing"
)

# The palette and styles every TikZ diagram gets; the model uses them by name.
TIKZ_COLOURS = {
    "figblue": "4C72B0",
    "figorange": "DD8452",
    "figgreen": "55A868",
    "figred": "C44E52",
    "figpurple": "8172B3",
    "figgray": "8C8C8C",
}
TIKZ_STYLES = r"""\tikzset{
  every node/.style={font=\small},
  fig box/.style={draw, rounded corners=2pt, align=center, inner sep=3pt, line width=0.6pt, font=\small},
  fig label/.style={font=\footnotesize, align=center, inner sep=1pt},
  fig note/.style={font=\footnotesize\itshape, align=center, inner sep=1pt},
  fig arrow/.style={-{Stealth[length=1.8mm]}, line width=0.6pt},
  fig group/.style={draw, dashed, rounded corners=3pt, inner sep=4pt, line width=0.5pt},
}"""


def tikz_preamble(geometry: PageGeometry) -> str:
    font = "\\usepackage{mathptmx}\n" if geometry.font == "times" else ""
    colours = "".join(
        f"\\definecolor{{{name}}}{{HTML}}{{{hex_}}}\n"
        for name, hex_ in TIKZ_COLOURS.items()
    )
    return (
        f"\\documentclass[tikz,border=1pt,{geometry.base_font_pt}pt]{{standalone}}\n"
        "\\usepackage[T1]{fontenc}\n"
        f"{font}"
        # The paper's text font throughout: a sans-serif switch in the
        # model's code still gives the paper's font.
        "\\renewcommand{\\sfdefault}{\\rmdefault}\n"
        "\\usepackage{amsmath,amssymb}\n"
        f"\\usetikzlibrary{{{TIKZ_LIBRARIES}}}\n"
        f"{colours}{TIKZ_STYLES}\n"
    )


_DEFINITION_COMMANDS = {"definecolor": 3, "colorlet": 2, "tikzset": 1}


def _definitions(text: str):
    """\\definecolor / \\colorlet / \\tikzset commands (with balanced braces)."""
    found = []
    for match in re.finditer(r"\\(definecolor|colorlet|tikzset)\b", text):
        pos, args = match.end(), _DEFINITION_COMMANDS[match.group(1)]
        for _ in range(args):
            while pos < len(text) and text[pos].isspace():
                pos += 1
            if pos >= len(text) or text[pos] != "{":
                break
            depth = 0
            for i in range(pos, len(text)):
                depth += {"{": 1, "}": -1}.get(text[i], 0)
                if depth == 0:
                    pos = i + 1
                    break
            else:
                break
        else:
            found.append(text[match.start() : pos])
    return found


def tikz_body(code: str) -> str:
    """The tikzpicture environment from a model answer, with any colour or
    style definitions found outside it moved inside; the rest of a full
    document (its preamble) is dropped in favour of the fixed preamble."""
    match = re.search(r"\\begin\{tikzpicture\}.*\\end\{tikzpicture\}", code, re.DOTALL)
    if not match:
        return "\\begin{tikzpicture}\n" + code.strip() + "\n\\end{tikzpicture}"
    picture = match.group(0)
    outside = code[: match.start()] + code[match.end() :]
    # Our own preamble, if the model echoed it back, is not copied in again.
    definitions = "\n".join(
        d
        for d in _definitions(outside)
        if "fig box/.style" not in d
        and not any(f"{{{name}}}" in d.split("}", 1)[0] + "}" for name in TIKZ_COLOURS)
    )
    if definitions:
        head = re.match(r"\\begin\{tikzpicture\}(\[[^\]]*\])?", picture).group(0)
        picture = head + "\n" + definitions + picture[len(head) :]
    return picture


def tikz_document(code: str, geometry: PageGeometry) -> str:
    return (
        tikz_preamble(geometry)
        + "\\begin{document}\n"
        + tikz_body(code)
        + "\n\\end{document}\n"
    )


class TikzDiagramRenderer(DiagramRenderer):
    name = "tikz"
    languages = ("latex", "tex", "tikz")
    system_prompt = (
        "You are an expert scientific illustrator who draws publication-quality "
        "method diagrams with TikZ. " + OUTPUT_CONTRACT
    )

    def instructions(self, size, geometry):
        colours = ", ".join(TIKZ_COLOURS)
        return rf"""Write one TikZ picture (a single tikzpicture environment) that draws the diagram described below.

The picture is placed into a fixed standalone document that already loads the paper's font at {geometry.base_font_pt} pt, amsmath, amssymb and these TikZ libraries: {TIKZ_LIBRARIES}. Write only the tikzpicture environment: no \documentclass, \usepackage, \usetikzlibrary or \begin{{document}}, and no \newcommand (write things out instead).

Ready to use:
- Colours: {colours}, plus mixes such as figblue!15 for fills. Define any other colour with \definecolor inside the tikzpicture.
- Styles: "fig box" (rounded box, \small), "fig label" and "fig note" (\footnotesize text), "fig arrow" (arrow), "fig group" (dashed outline for grouping). Nodes default to \small (9 pt); \footnotesize is 8 pt and \scriptsize 7 pt, the smallest allowed; never use \tiny. Keep the document's font family (no \sffamily or \ttfamily) so the figure matches the paper's text.

Coordinates: lengths are in cm at print size and the picture is printed without scaling, so the whole drawing must fit in x from 0 to {size.width_cm:.1f} and y from 0 to {size.height_cm:.1f}. Place nodes with the positioning library (right=0.4cm of ...) or explicit coordinates, set text width or minimum width for boxes so each label fits, and keep elements from overlapping.

Curves and charts: draw them from a short list of precomputed points in cm, e.g. \draw[smooth] plot coordinates {{(0,0.2) (1,0.9) (2,1.3)}}, at most 30 points. Do not evaluate functions with plot[domain=...] or in coordinates, and keep every number in a coordinate or calculation below 1000: TeX cannot handle values above 16383 and stops with "Dimension too large".

White background, restrained use of colour, consistent line widths. No figure title or caption."""

    error_hints = (
        (
            "Dimension too large",
            "a coordinate or intermediate value exceeded TeX's limit (16383). "
            "Replace function plots and computed coordinates with a short list "
            "of precomputed points in cm, and keep all numbers below 1000.",
        ),
        (
            "already defined",
            "remove the \\newcommand definitions and write the text out.",
        ),
        (
            "Undefined control sequence",
            "use only commands from LaTeX, amsmath, amssymb and TikZ with the "
            "listed libraries.",
        ),
    )

    def render(self, answer, size=None, geometry=None, timeout=DEFAULT_TIMEOUT_SEC):
        code = extract_code(answer, self.languages)
        return run_tikz(
            tikz_document(code, geometry or PageGeometry()), timeout=timeout
        )


_RENDERERS: Dict[str, DiagramRenderer] = {
    "matplotlib": MatplotlibDiagramRenderer(),
    "tikz": TikzDiagramRenderer(),
}


def get_renderer(name: str) -> DiagramRenderer:
    try:
        return _RENDERERS[name]
    except KeyError:
        raise ValueError(
            f"Unknown diagram renderer {name!r}. Choose one of: "
            f"{', '.join(RENDERER_NAMES)}."
        ) from None
