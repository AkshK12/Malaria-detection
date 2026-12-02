"""Build the two PDFs (project report + study guide) from HTML templates.

    uv run --no-project --with jinja2 --with pymupdf python report/build_reports.py

Numbers are pulled from the executed notebook and experiments/results/*.json
via nb_results.py — nothing is typed in by hand. Rendering uses headless
Microsoft Edge (or Chrome). A second pass fills the table of contents with the
real page numbers.
"""

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pymupdf
from jinja2 import Environment, FileSystemLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nb_results  # noqa: E402

ROOT = HERE.parent
BUILD = HERE / "build"

AUTHORS = [
    {"name": "Aksh Kaushik", "roll": "1024030660"},
    {"name": "Chinmay", "roll": "1024030664"},
]
BATCH = "3C75"
# Fill these in, then rebuild:
COURSE = "MACHINE LEARNING LAB"
FACULTY = "Harjot Singh"
SESSION = "2025-26"

BROWSERS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
]


def pct(x, d=2):
    return "—" if x is None else f"{x * 100:.{d}f}%"


def f4(x):
    return "—" if x is None else f"{x:.4f}"


def comma(x):
    return "—" if x is None else f"{x:,}"


def html_to_pdf(html_path, pdf_path):
    exe = next(b for b in BROWSERS if Path(b).exists())
    with tempfile.TemporaryDirectory() as prof:
        subprocess.run([exe, "--headless=new", "--disable-gpu", "--no-first-run",
                        f"--user-data-dir={prof}", "--no-pdf-header-footer",
                        "--run-all-compositor-stages-before-draw",
                        "--virtual-time-budget=10000",
                        f"--print-to-pdf={pdf_path}", html_path.as_uri()],
                       check=True, capture_output=True, timeout=180)


def toc_pages(pdf_path, entries):
    """Find the page each heading starts on (searching from the page after the TOC)."""
    doc = pymupdf.open(pdf_path)
    texts = [re.sub(r"\s+", " ", p.get_text()) for p in doc]
    pages = {}
    # start searching on the page after the table of contents itself
    toc_idx = next((i for i, t in enumerate(texts) if "Contents" in t), 1)
    start = toc_idx + 1
    for e in entries:
        needle = re.sub(r"\s+", " ", e["search"])
        for i in range(start, len(texts)):
            if needle in texts[i]:
                pages[e["id"]] = i + 1
                start = i
                break
    doc.close()
    return pages


def build(template_name, out_name, R):
    env = Environment(loader=FileSystemLoader(HERE / "templates"), autoescape=False)
    env.filters.update(pct=pct, f4=f4, comma=comma)
    tpl = env.get_template(template_name)
    ctx = dict(R=R, authors=AUTHORS, batch=BATCH, course=COURSE, faculty=FACULTY,
               session=SESSION, fig=(ROOT / "docs" / "assets").as_uri(),
               asset=(HERE / "assets").as_uri(), pages={})

    BUILD.mkdir(exist_ok=True)
    html_path = BUILD / out_name.replace(".pdf", ".html")
    pdf_path = BUILD / out_name

    # Pass 1: render without page numbers, collect headings
    html = tpl.render(**ctx)
    entries = [{"id": m.group(1), "search": re.sub(r"<[^>]+>", "", m.group(2)).strip()}
               for m in re.finditer(r'<h[23][^>]*id="([^"]+)"[^>]*>(.*?)</h[23]>', html, re.S)]
    for e in entries:
        e["search"] = (e["search"].replace("&amp;", "&").replace("&lt;", "<")
                       .replace("&gt;", ">").replace("&nbsp;", " "))[:45]
    html_path.write_text(html, encoding="utf-8")
    html_to_pdf(html_path, pdf_path)

    # Pass 2: put the real page numbers into the TOC
    ctx["pages"] = toc_pages(pdf_path, entries)
    missing = [e["id"] for e in entries if e["id"] not in ctx["pages"]]
    if missing:
        print("  TOC: could not locate", missing)
    html_path.write_text(tpl.render(**ctx), encoding="utf-8")
    html_to_pdf(html_path, pdf_path)
    final = HERE / out_name
    shutil.copy(pdf_path, final)
    n = pymupdf.open(final).page_count
    print(f"  {final.name}: {n} pages")


if __name__ == "__main__":
    R = nb_results.load()
    if not (R["classical"] and R["patient"]):
        sys.exit("Run the experiments first (experiments/results/*.json missing).")
    which = sys.argv[1:] or ["report", "guide"]
    if "report" in which:
        build("report.html.j2", "MalariaVision_Project_Report.pdf", R)
    if "guide" in which:
        build("guide.html.j2", "MalariaVision_Study_Guide.pdf", R)
