"""Copy figures 1-4 of the first edition of the research note into report/figures/ as SVG.

    python report/extract_v1_figures.py PATH/TO/first_edition.pdf

The first edition (December 2026, branch v1.0-original) drew figures 1-4 in a note-specific design. The
second edition keeps them unchanged: each figure is cut from its page as vector graphics, between its
title rule and its caption, and converted with pdftocairo (poppler). Needs pdfplumber, pypdf and pdftocairo.
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import pdfplumber
from pypdf import PdfReader, PdfWriter

OUT = Path(__file__).resolve().parent / "figures"
# figure number -> (page index in the first edition, first word of its caption, output name)
FIGURES = {
    1: (2, "Pairwise", "fig1_correlation_heatmap"),
    2: (4, "Panel", "fig2_eigenvalues"),
    3: (4, "Growth", "fig3_pc1_vs_hsi"),
    4: (5, "Average", "fig4_sector_loadings"),
}


def figure_box(page, number: int, caption_word: str):
    """Bounding box (x0, top, x1, bottom; points from the top-left) of the figure's graphics."""
    words = page.extract_words(extra_attrs=["size", "fontname"])
    title = [w for i, w in enumerate(words[:-1]) if w["text"] == "Figure" and words[i + 1]["text"] == str(number)
             and "Inter" in w["fontname"]]  # the figure title, not a mention in the serif body text
    if len(title) != 1:
        raise ValueError(f"title of figure {number} not found once")
    t_bottom = max(w["bottom"] for w in words if abs(w["top"] - title[0]["top"]) < 2)
    rules = [ln for ln in page.lines + page.rects
             if ln["bottom"] - ln["top"] < 1.5 and ln["x1"] - ln["x0"] > 300 and t_bottom <= ln["top"] <= t_bottom + 14]
    start = max([r["bottom"] for r in rules], default=t_bottom) + 0.5
    caps = [w for w in words if w["text"] == caption_word and w["top"] > start and w["upright"] and w["size"] < 8]
    if not caps:
        raise ValueError(f"caption of figure {number} not found")
    end = min(w["top"] for w in caps) - 0.5
    objs = [o for o in page.chars + page.lines + page.rects + page.curves + page.images
            if o["top"] >= start and o["bottom"] <= end]
    x0 = min(o["x0"] for o in objs) - 1.5
    x1 = max(o["x1"] for o in objs) + 1.5
    top = min(o["top"] for o in objs) - 1.5
    bottom = max(o["bottom"] for o in objs) + 1.5
    return x0, top, x1, bottom


def main(pdf_path: Path) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    reader = PdfReader(pdf_path)
    with pdfplumber.open(pdf_path) as pdf, tempfile.TemporaryDirectory() as tmp:
        for number, (index, caption_word, name) in FIGURES.items():
            page = pdf.pages[index]
            x0, top, x1, bottom = figure_box(page, number, caption_word)
            height = float(reader.pages[index].mediabox.height)
            writer = PdfWriter()
            writer.add_page(reader.pages[index])
            box = (x0, height - bottom, x1, height - top)
            writer.pages[0].mediabox.lower_left, writer.pages[0].mediabox.upper_right = box[:2], box[2:]
            writer.pages[0].cropbox.lower_left, writer.pages[0].cropbox.upper_right = box[:2], box[2:]
            cut = Path(tmp) / f"{name}.pdf"
            with open(cut, "wb") as fh:
                writer.write(fh)
            svg = OUT / f"{name}.svg"
            subprocess.run(["pdftocairo", "-svg", str(cut), str(svg)], check=True)
            print(f"figure {number}: page {index + 1}, {x1 - x0:.1f} x {bottom - top:.1f} pt -> {svg.name} "
                  f"({svg.stat().st_size / 1024:.0f} kB)")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
