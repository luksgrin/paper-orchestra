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
* ``tikz``: a TikZ picture compiled by pdflatex (``standalone`` class,
  stock TeX Live) in the same sandbox; PDF plus a JPEG rendered from it.

Both return a ``RenderResult`` with a vector PDF for the paper and a JPEG
raster for the critic and the section writer.
"""

from typing import Dict, Optional

from utils.plot_sandbox import (
    DEFAULT_TIMEOUT_SEC,
    RenderResult,
    extract_code,
    run_matplotlib,
    run_tikz,
)

RENDERER_NAMES = ("matplotlib", "tikz")


class DiagramRenderer:
    name = ""
    languages = ()
    system_prompt = ""
    instructions = ""
    # (text found in an error, hint added to the repair request)
    error_hints = ()

    def code_prompt(
        self,
        description: str,
        aspect_ratio: str = "16:9",
        previous_code: Optional[str] = None,
        previous_error: Optional[str] = None,
    ) -> str:
        prompt = (
            f"{self.instructions}\n\n"
            f"Target aspect ratio (width:height): {aspect_ratio}.\n\n"
            f"Detailed description of the diagram:\n{description}\n"
        )
        if previous_code and previous_error:
            prompt += (
                "\nThe previous code for this diagram failed. Fix the problem "
                "and return the complete corrected code.\n"
                f"Previous code:\n```\n{previous_code}\n```\n"
                f"Error:\n{previous_error}\n"
            )
            prompt += "".join(
                f"Hint: {hint}\n"
                for pattern, hint in self.error_hints
                if pattern in previous_error
            )
        return prompt + "\nCode:"

    def render(self, answer: str, timeout: float = DEFAULT_TIMEOUT_SEC) -> RenderResult:
        raise NotImplementedError


class MatplotlibDiagramRenderer(DiagramRenderer):
    name = "matplotlib"
    languages = ("python", "py")
    system_prompt = (
        "You are an expert scientific illustrator who draws publication-quality "
        "method diagrams with Python and matplotlib."
    )
    instructions = """Write a self-contained Python script that draws the diagram described below with matplotlib.

Requirements:
- Use only matplotlib and numpy. Draw with patches (FancyBboxPatch, Rectangle, Circle, Polygon), arrows (FancyArrowPatch or ax.annotate with arrowprops) and ax.text. Do not load images or read or write any files, and do not call plt.show() or plt.savefig(); the figure is saved for you.
- Create one figure with plt.subplots and a figsize matching the aspect ratio (e.g. 10 inches wide), set explicit axis limits, use ax.set_aspect("equal") if shapes must not be distorted, and hide the axes with ax.axis("off").
- Lay out every element at explicit coordinates so that nothing overlaps and every label fits inside its box; use fontsize 9 to 12.
- Use a white background, a restrained colour palette and consistent line widths. Do not draw a figure title or caption.
- Return only the code in a single ```python code block."""

    def render(self, answer, timeout=DEFAULT_TIMEOUT_SEC):
        code = extract_code(answer, self.languages)
        return run_matplotlib(code, timeout=timeout, want_pdf=True)


class TikzDiagramRenderer(DiagramRenderer):
    name = "tikz"
    languages = ("latex", "tex", "tikz")
    system_prompt = (
        "You are an expert scientific illustrator who draws publication-quality "
        "method diagrams with LaTeX and TikZ."
    )
    instructions = r"""Write a TikZ picture that draws the diagram described below.

Requirements:
- Return a complete standalone LaTeX document: \documentclass[tikz,border=6pt]{standalone}, then only these packages and libraries as needed: \usetikzlibrary{arrows.meta,positioning,fit,backgrounds,calc,shapes.geometric,shapes.misc,decorations.pathreplacing} and \usepackage{amsmath,amssymb}, then one tikzpicture.
- It is compiled with pdflatex and no shell escape: do not use \write18, \input or \include of other files, external images, fontspec or any package not listed above.
- Place nodes with the positioning library (e.g. right=of, below=of) or explicit coordinates so that nothing overlaps; size boxes with minimum width/height and text width so every label fits; connect them with -{Stealth} arrows.
- Define colours with \definecolor (HTML hex values) and use a white background, a restrained palette and consistent line widths. Do not draw a figure title or caption.
- Keep every coordinate within a few tens of centimetres (TeX fails with "Dimension too large" beyond about 5.7 m). Draw curves in scaled units, e.g. map 300 epochs to 10 cm, or from a few precomputed points; never use a plot domain or \foreach values in the hundreds.
- Do not redefine existing commands: give any \newcommand a distinctive name (e.g. \lg already exists).
- Return only the code in a single ```latex code block."""

    error_hints = (
        (
            "Dimension too large",
            "a coordinate or intermediate value exceeded TeX's limit (about "
            "16000pt). Compute positions in scaled units (e.g. x in cm = "
            "epoch/30), keep plot domains small or use precomputed coordinates, "
            "and avoid values in the hundreds inside pgfmath expressions.",
        ),
        (
            "already defined",
            "a \\newcommand reused an existing name; rename it.",
        ),
    )

    def render(self, answer, timeout=DEFAULT_TIMEOUT_SEC):
        code = extract_code(answer, self.languages)
        return run_tikz(code, timeout=timeout)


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
