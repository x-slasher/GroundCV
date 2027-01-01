"""Stage 19: layouts that went wrong when the reader met them for the first time, in CVs printed
by a browser. Each is drawn again here in a few lines."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from core.config import Settings
from core.ingest import pdf as pdf_module
from core.ingest.safe_unzip import UnsafeDocument
from tests.stage19 import pdfs
from tests.stage19.reading import convert

ABOUT = (
    "Mechanical engineer with nine years in wind power who designs gearboxes, tests them in the "
    "field and likes to explain difficult results to people who decide on them."
)


def texts(pdf: pdfs.Pdf, folder: Path) -> list[str]:
    _, lines = convert(pdf.save(folder / "cv.pdf"), folder)
    return [("* " if line.is_bullet else "# " if line.is_heading else "") + line.text
            for line in lines]  # fmt: skip


def start(name: str = "Ingrid Solberg") -> tuple[pdfs.Pdf, pdfs.Page, pdfs.Col]:
    pdf = pdfs.Pdf()
    page = pdf.page()
    col = pdfs.Col(page, 50, 40, 495)
    col.title(name)
    return pdf, page, col


@pytest.mark.parametrize("cut", [False, True])
def test_s19_t01_dates_in_the_left_margin(tmp_path: Path, cut: bool) -> None:
    """S19-T01: a date left of its job stays with that job, also when it is set on two lines."""
    pdf, page, col = start()
    col.text(ABOUT)
    col.heading("Experience")
    jobs = [
        ("Jan 2020 -", "Present", "Lead Engineer", "Nordwind Turbines", "Cut failures by 35%."),
        ("May 2015 -", "Dec 2019", "Design Engineer", "Fjord Machines", "Drew 40 housings."),
    ]
    for begin, end, title, company, bullet in jobs:
        right = pdfs.Col(page, 165, col.y, 380)
        y = col.y + 12.5
        page.text(50, y, begin if cut else f"{begin} {end}", size=10)
        if cut:
            page.text(50, y + 12.5, end, size=10)
        right.text(title, bold=True, gap=0)
        right.text(company, gap=0)
        right.bullet(bullet)
        col.y = right.y + 6
    assert texts(pdf, tmp_path) == [
        "# Ingrid Solberg", ABOUT, "# Experience",
        "Lead Engineer\tJan 2020 - Present", "Nordwind Turbines", "* Cut failures by 35%.",
        "Design Engineer\tMay 2015 - Dec 2019", "Fjord Machines", "* Drew 40 housings.",
    ]  # fmt: skip


def test_s19_t02_headings_in_the_left_margin(tmp_path: Path) -> None:
    """S19-T02: a heading left of its text comes right before it."""
    pdf, page, col = start()
    want = ["# Ingrid Solberg"]
    for heading, lines in (
        ("Profile", [ABOUT]),
        ("Experience", ["Group Leader, Rhine Therapeutics, 2018 to present", "Leads a group."]),
        ("Education", ["PhD Organic Chemistry, University of Tannberg, 2013"]),
        ("Skills", ["NMR, HPLC, project planning"]),
    ):  # fmt: skip
        page.text(50, col.y + 12.5, heading, "Helvetica-Bold", 11)
        right = pdfs.Col(page, 170, col.y, 375)
        for line in lines:
            right.text(line)
        col.y = right.y + 8
        want += [f"# {heading}", *lines]
    assert texts(pdf, tmp_path) == want


def test_s19_t02_lists_next_to_each_other(tmp_path: Path) -> None:
    """S19-T02: bullets in a grid stay one skill each."""
    pdf, page, col = start()
    col.text(ABOUT)
    col.heading("Skills")
    grid = [
        ["Budget planning", "Supplier contracts", "Team leadership"],
        ["Risk assessment", "Venue search", "Ticket sales"],
        ["Excel", "Eventbrite", "Public speaking"],
    ]
    top = col.y
    for i, names in enumerate(grid):
        part = pdfs.Col(page, 50 + 170 * i, top, 150)
        for name in names:
            part.bullet(name)
        col.y = part.y
    col.heading("Education")
    col.text("BA Event Management, Westbrook University, 2016")
    assert texts(pdf, tmp_path)[3:-2] == [f"* {name}" for names in grid for name in names]


def test_s19_t01_small_capitals_icons_and_tags(tmp_path: Path) -> None:
    """S19-T01: a name in small capitals is whole, contact lines stay apart, and skills that are
    set apart only by space stay separate."""
    pdf = pdfs.Pdf()
    page = pdf.page()
    x = 50.0
    for big, small in (("D", "ANIEL"), ("O", "SEI")):
        x = page.text(x, 62, big, "Times-Bold", 22)
        x = page.text(x, 62, small, "Times-Bold", 17) + 5
    col = pdfs.Col(page, 50, 72, 495)
    col.text("daniel.osei@example.com", gap=0)
    col.text("+44 7700 900222", gap=0)
    col.heading("Summary")
    col.text(ABOUT)
    col.heading("Skills")
    x = 50.0
    for name in ("SolidWorks", "ANSYS", "Vibration analysis", "Python"):
        x = page.text(x, col.y + 12, name) + 16
    assert texts(pdf, tmp_path) == [
        "# DANIEL OSEI", "daniel.osei@example.com", "+44 7700 900222", "# Summary", ABOUT,
        "# Skills", "SolidWorks | ANSYS | Vibration analysis | Python",
    ]  # fmt: skip


def test_s19_t01_bullet_wrapped_to_the_margin(tmp_path: Path) -> None:
    """S19-T01: the second line of a bullet may start under its sign; an email address cut at the
    edge of its column is whole again."""
    pdf, page, col = start()
    col.text(ABOUT)
    col.heading("Experience")
    col.text("Electrician, Volta Installations, 2016-2025", gap=2)
    long = "Wired 60 houses and two schools, and found faults in old cabling that other firms had missed for many years."  # noqa: E501
    col.text(f"- {long}", gap=2)
    col.text("- Trained three apprentices.")
    assert texts(pdf, tmp_path)[-2:] == [f"* {long}", "* Trained three apprentices."]


def test_s19_t01_cut_email(tmp_path: Path) -> None:
    pdf, page, col = start()
    page.text(50, col.y + 12, "ingrid.solberg@example.co")
    page.text(50, col.y + 24, "m")
    page.text(50, col.y + 36, "python")
    col.y += 50
    col.text(ABOUT)
    col.heading("Skills")
    col.text("SolidWorks, ANSYS")
    assert texts(pdf, tmp_path)[1:3] == ["ingrid.solberg@example.com", "python"]


def test_s19_t08_second_reader(tmp_path: Path) -> None:
    """S19-T08: letters that only one of the two readers finds refuse the file."""
    found = pdf_module.read_pdf(pdfs.one_column(tmp_path / "cv.pdf").path, Settings())
    shown = pdf_module.document_texts(pdf_module.write_document(found))
    pdf_module.check_words(found, shown)
    for change in (40, -40):
        other = copy.deepcopy(found)
        other["second"]["e"] += change
        with pytest.raises(UnsafeDocument):
            pdf_module.check_words(other, shown)
