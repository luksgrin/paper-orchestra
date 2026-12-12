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

"""Print-size checks for rendered figures, without a model.

A figure is included in the paper scaled to its printed width, so a text
span of ``s`` points in a PDF that is ``w`` points wide prints at
``s * printed_width / w`` points. ``measure_pdf`` reads every text span of
the figure's PDF with pymupdf and reports the smallest printed size, the
figure's own size, and how many spans fall below the minimum. Text drawn as
outlines (not as text) is not seen; matplotlib with TrueType fonts and
pdfLaTeX both write real text.
"""

from dataclasses import dataclass, field
from typing import List, Optional

CM_PER_PT = 2.54 / 72.0

# The smallest text allowed at print size, and the size to aim for.
MIN_FONT_PT = 7.0
TARGET_FONT_PT = 8.5


@dataclass
class FigureMetrics:
    width_cm: float  # the figure's own size, as rendered
    height_cm: float
    printed_width_cm: float  # its width in the paper
    scale: float  # printed / rendered
    min_font_pt: Optional[float]  # smallest text span at print size
    small_spans: int  # spans below the minimum
    total_spans: int
    smallest_texts: List[str] = field(default_factory=list)

    @property
    def printed_height_cm(self) -> float:
        return self.height_cm * self.scale

    def legible(self, min_pt: float = MIN_FONT_PT) -> bool:
        return self.min_font_pt is None or self.min_font_pt >= min_pt - 0.05


def measure_pdf(
    pdf_bytes: bytes,
    printed_width_cm: Optional[float] = None,
    max_width_cm: Optional[float] = None,
) -> FigureMetrics:
    """Text sizes of a one-page figure PDF at print size.

    ``printed_width_cm``: the figure is scaled to exactly this width (as
    ``\\includegraphics[width=...]`` does). ``max_width_cm``: the figure is
    printed at its own size, scaled down only if wider than this (figures
    drawn at their printed size, included at natural size).
    """
    import pymupdf

    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        page = doc[0]
        width_pt, height_pt = page.rect.width, page.rect.height
        spans = []
        for block in page.get_text("dict").get("blocks", []):
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    text = span.get("text", "").strip()
                    if text:
                        spans.append((span.get("size", 0.0), text))
    if printed_width_cm is None:
        natural_cm = width_pt * CM_PER_PT
        printed_width_cm = min(natural_cm, max_width_cm or natural_cm)
    scale = (printed_width_cm / CM_PER_PT) / width_pt if width_pt else 1.0
    sizes = sorted((size * scale, text) for size, text in spans)
    return FigureMetrics(
        width_cm=width_pt * CM_PER_PT,
        height_cm=height_pt * CM_PER_PT,
        printed_width_cm=printed_width_cm,
        scale=scale,
        min_font_pt=round(sizes[0][0], 2) if sizes else None,
        small_spans=sum(1 for s, _ in sizes if s < MIN_FONT_PT - 0.05),
        total_spans=len(sizes),
        smallest_texts=[t for _, t in sizes[:3]],
    )


def legibility_defects(
    metrics: FigureMetrics, min_pt: float = MIN_FONT_PT
) -> List[str]:
    """Defects to report to the model (empty when the figure is fine)."""
    defects = []
    if metrics.min_font_pt is not None and not metrics.legible(min_pt):
        examples = ", ".join(repr(t[:30]) for t in metrics.smallest_texts)
        defects.append(
            f"The smallest text is {metrics.min_font_pt:.1f} pt at print size "
            f"({metrics.small_spans} of {metrics.total_spans} text items are below "
            f"the minimum of {min_pt:.0f} pt; smallest: {examples}). The figure "
            f"is drawn {metrics.width_cm:.1f} cm wide and printed "
            f"{metrics.printed_width_cm:.1f} cm wide."
        )
    return defects
