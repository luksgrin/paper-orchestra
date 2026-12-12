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

"""Before/after figures side by side, both rasterized at their printed size.

Each PDF is rendered at the same pixels per centimetre of paper, scaled to
the width it is printed at (before: scaled to the full text width, as the
section writer included it; after: its own size, capped at its target), so
text sizes compare as they would on the page.

    python spikes/figure_eval/side_by_side.py OUT_DIR
"""

import json
import os
import sys

import pymupdf
from PIL import Image, ImageDraw

PX_PER_CM = 80  # about 200 dpi
CM_PER_PT = 2.54 / 72.0


def render_printed(pdf_path, printed_width_cm=None, max_width_cm=None):
    with pymupdf.open(pdf_path) as doc:
        page = doc[0]
        width_cm = page.rect.width * CM_PER_PT
        if printed_width_cm is None:
            printed_width_cm = min(width_cm, max_width_cm or width_cm)
        zoom = printed_width_cm * PX_PER_CM / page.rect.width
        pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
        return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def main(out):
    before = json.load(open(os.path.join(out, "before", "report.json")))
    after = json.load(open(os.path.join(out, "after", "report.json")))
    after_by = {f["job"]: f for f in after["figures"]}
    dst = os.path.join(out, "side_by_side")
    os.makedirs(dst, exist_ok=True)
    for fig in before["figures"]:
        job = fig["job"]
        if job not in after_by:
            continue
        a = after_by[job]
        left = render_printed(
            os.path.join(out, "before", job + ".pdf"),
            printed_width_cm=fig["printed_width_cm"],
        )
        right = render_printed(
            os.path.join(out, "after", job + ".pdf"),
            max_width_cm=a["printed_width_cm"],
        )
        gap, header = 40, 60
        canvas = Image.new(
            "RGB",
            (left.width + right.width + gap, max(left.height, right.height) + header),
            "white",
        )
        canvas.paste(left, (0, header))
        canvas.paste(right, (left.width + gap, header))
        draw = ImageDraw.Draw(canvas)
        draw.text(
            (10, 10),
            f"BEFORE: printed {fig['printed_width_cm']} cm wide, smallest text "
            f"{fig['min_font_pt']} pt",
            fill="black",
        )
        draw.text(
            (left.width + gap + 10, 10),
            f"AFTER: printed {a['printed_width_cm']} cm wide, smallest text "
            f"{a['min_font_pt']} pt",
            fill="black",
        )
        canvas.save(os.path.join(dst, job + "__before_vs_after.png"))
        print("wrote", job)


if __name__ == "__main__":
    main(sys.argv[1])
