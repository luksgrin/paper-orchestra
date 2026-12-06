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

"""pdf_to_grid_images writes its 2x2 page grids with pymupdf (formerly cv2):
8-bit RGB PNGs whose pixels are exactly the rendered pages, in RGB order,
padded with white."""

import math
import struct

import numpy as np
import pymupdf
import pytest

from utils.pdf_utils import pdf_to_grid_images

RED, GREEN, BLUE, YELLOW, GRAY = (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (0.5,) * 3
PAGE_COLORS = [RED, GREEN, BLUE, YELLOW, GRAY]
W, H, SCALE = 100, 150, 2.0


def _make_pdf(path):
    doc = pymupdf.open()
    for color in PAGE_COLORS:
        page = doc.new_page(width=W, height=H)
        page.draw_rect(page.rect, color=None, fill=color)
        page.insert_text((10, 20), "text", fontsize=8, color=(1, 1, 1))
    doc.save(path)


def _read_png(path):
    pix = pymupdf.Pixmap(path)
    return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)


def _png_header(path):
    data = open(path, "rb").read(26)
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    return struct.unpack(">IIBB", data[16:26])  # width, height, depth, color type


def test_grid_images_are_rgb_pngs_of_the_pages(tmp_path):
    pdf = tmp_path / "paper.pdf"
    _make_pdf(str(pdf))
    paths = pdf_to_grid_images(str(pdf), str(tmp_path / "grids"), scale=SCALE)

    assert [p.rsplit("/", 1)[-1] for p in paths] == ["grid_1.png", "grid_2.png"]
    pw, ph = int(W * SCALE), int(H * SCALE)
    for p in paths:
        assert _png_header(p) == (2 * pw, 2 * ph, 8, 2)  # 8-bit RGB, no alpha

    # Pixel-exact: the grid is the four rendered pages, left-to-right, top-down.
    doc = pymupdf.open(str(pdf))
    pages = []
    for page in doc:
        pix = page.get_pixmap(matrix=pymupdf.Matrix(SCALE, SCALE))
        pages.append(
            np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
        )
    grid1 = _read_png(paths[0])
    expected = np.vstack(
        (np.hstack((pages[0], pages[1])), np.hstack((pages[2], pages[3])))
    )
    assert np.array_equal(grid1, expected)

    # Channel order is RGB (cv2 needed an explicit RGB->BGR swap before imwrite).
    centre = (ph // 2, pw // 2)
    assert tuple(grid1[centre]) == (255, 0, 0)  # red page, top-left
    assert tuple(grid1[centre[0], pw + centre[1]]) == (0, 255, 0)  # green
    assert tuple(grid1[ph + centre[0], centre[1]]) == (0, 0, 255)  # blue

    # The last grid holds page 5 and three white pages.
    grid2 = _read_png(paths[1])
    assert np.array_equal(grid2[:ph, :pw], pages[4])
    assert (grid2[:ph, pw:] == 255).all() and (grid2[ph:] == 255).all()


# --- the other pymupdf call sites -------------------------------------------
# (Checked against the pinned pymupdf<2: open, slicing, get_text, get_pixmap
# with matrix= and dpi=, Pixmap.save, Pixmap.tobytes("jpeg").)

PAGE_TEXTS = [f"Page {i} says warm start distillation number {i}." for i in (1, 2, 3)]


def _make_text_pdf(path):
    doc = pymupdf.open()
    for text in PAGE_TEXTS:
        doc.new_page().insert_text((72, 72), text, fontsize=9)
    doc.save(str(path))
    return str(path)


def test_load_paper_extracts_text_and_honours_num_pages(tmp_path, capsys):
    from utils.pdf_utils import load_paper

    pdf = _make_text_pdf(tmp_path / "p.pdf")
    full = load_paper(pdf, min_size=10)
    first_two = load_paper(pdf, num_pages=2, min_size=10)
    assert all(t in full for t in PAGE_TEXTS)
    assert PAGE_TEXTS[1] in first_two and PAGE_TEXTS[2] not in first_two
    assert "falling back to pypdf" not in capsys.readouterr().out


def test_load_paper_too_short_tries_pypdf_then_raises(tmp_path, capsys):
    from utils.pdf_utils import load_paper

    pdf = _make_text_pdf(tmp_path / "p.pdf")
    with pytest.raises(Exception, match="Text too short"):
        load_paper(pdf, min_size=10_000)
    assert "falling back to pypdf" in capsys.readouterr().out


def test_sxs_page_images_are_jpegs_of_each_page(tmp_path):
    import base64

    from autoraters.sxs_paper_quality import get_pdf_page_images_base64

    pdf = _make_text_pdf(tmp_path / "p.pdf")
    images = get_pdf_page_images_base64(pdf, max_pages=2)
    assert len(images) == 2
    for b64 in images:
        data = base64.b64decode(b64)
        assert data[:3] == b"\xff\xd8\xff"  # JPEG
        pix = pymupdf.Pixmap(data)
        assert (pix.w, pix.h) == (595, 842)  # A4 at 72 dpi


def test_agent_cli_renders_pdf_pages_and_text(tmp_path):
    import shutil

    from utils.llm import Part
    from utils.llm.backends import agent_cli

    pdf = _make_text_pdf(tmp_path / "src.pdf")
    work = tmp_path / "work"
    work.mkdir()
    shutil.copy(pdf, work / "doc.pdf")
    att = agent_cli.Attachment(part=Part.pdf(pdf), name="doc.pdf", kind="pdf")
    stub = type("Stub", (), {"name": "stub"})()
    agent_cli.AgentCLIBackend._render_pdf(stub, att, str(work))

    assert att.page_count == 3
    assert att.page_images == [f"doc_page{i:02d}.png" for i in (1, 2, 3)]
    dpi = agent_cli.PDF_RENDER_DPI
    w, h = _png_header(str(work / "doc_page01.png"))[:2]
    rect = pymupdf.open(pdf)[0].rect  # A4: 595.28 x 841.89 pt
    assert (w, h) == (
        math.ceil(rect.width * dpi / 72),
        math.ceil(rect.height * dpi / 72),
    )
    text = (work / att.text_name).read_text()
    assert "--- page 3 ---" in text and PAGE_TEXTS[2] in text
