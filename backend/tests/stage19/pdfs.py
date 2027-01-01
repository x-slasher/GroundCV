"""Synthetic PDF CVs for stage 19, written object by object (no PDF library needed).

Every CV function writes one PDF and returns a `Cv`: what a reader should find in it. All
people, companies and contact details are made up.

    python -m tests.stage19.pdfs <folder>      # write them all, to look at them
"""

from __future__ import annotations

import zlib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from pdfminer.fontmetrics import FONT_METRICS

A4 = (595.0, 842.0)
LETTER = (612.0, 792.0)

BLACK = (0.0, 0.0, 0.0)
GREY = (0.35, 0.35, 0.35)
WHITE = (1.0, 1.0, 1.0)
NAVY = (0.12, 0.2, 0.34)
TEAL = (0.0, 0.42, 0.45)
LINK = (0.02, 0.3, 0.7)

FONTS = {
    "Helvetica": "F1",
    "Helvetica-Bold": "F2",
    "Helvetica-Oblique": "F3",
    "Times-Roman": "F4",
    "Times-Bold": "F5",
    "Times-Italic": "F6",
}
BOLD = {"Helvetica": "Helvetica-Bold", "Times-Roman": "Times-Bold"}
BULLET = "\u2022"

Para = tuple[str, str]  # (kind, text): title, heading, bullet, text, row (cells joined by a tab)
Seg = tuple[str, str]  # (text, font)


@dataclass
class Cv:
    """What the PDF holds, as a person reads it."""

    path: Path
    paras: list[Para] = field(default_factory=list)  # reading order, hidden text left out
    columns: list[list[Para]] = field(default_factory=list)  # the same paragraphs, per column
    hidden: list[str] = field(default_factory=list)  # text nobody can see
    header: list[str] = field(default_factory=list)  # repeated on every page
    footer: list[str] = field(default_factory=list)  # repeated on every page, and page numbers
    pages: int = 1

    @property
    def texts(self) -> list[str]:
        return [text for _, text in self.paras]


# ---- the writer ---------------------------------------------------------------------------


def width(text: str, font: str, size: float, spacing: float = 0.0) -> float:
    table = FONT_METRICS[font][1]
    return sum(table.get(c, 500) for c in text) * size / 1000 + spacing * len(text)


def _hex(text: str) -> str:
    return "<" + text.encode("cp1252").hex() + ">"


def _rgb(color: tuple[float, float, float]) -> str:
    return " ".join(f"{c:g}" for c in color)


def _stream(data: bytes, extra: str = "") -> bytes:
    packed = zlib.compress(data, 9)
    head = f"<< /Length {len(packed)} /Filter /FlateDecode {extra}>>\nstream\n"
    return head.encode() + packed + b"\nendstream"


class Page:
    """One page. `y` is measured from the top, to the baseline of the text."""

    def __init__(self, size: tuple[float, float]) -> None:
        self.w, self.h = size
        self.ops: list[str] = []
        self.links: list[tuple[float, float, float, float, str]] = []
        self.picture: tuple[int, int, bytes] | None = None  # grey pixels, over the whole page

    def text(
        self,
        x: float,
        y: float,
        text: str,
        font: str = "Helvetica",
        size: float = 10,
        color=BLACK,
        *,
        mode: int = 0,
        spacing: float = 0.0,
        word_spacing: float = 0.0,
    ) -> float:
        """Draw `text` and return the x where it ends."""
        self.ops.append(
            f"BT {_rgb(color)} rg /{FONTS[font]} {size:g} Tf {mode} Tr {spacing:g} Tc "
            f"{word_spacing:.4f} Tw {x:.2f} {self.h - y:.2f} Td {_hex(text)} Tj ET"
        )
        return x + width(text, font, size, spacing) + word_spacing * text.count(" ")

    def right(self, x: float, y: float, text: str, font="Helvetica", size=10.0, color=BLACK):
        """Draw `text` so that it ends at `x`."""
        self.text(x - width(text, font, size), y, text, font, size, color)

    def centre(self, y: float, text: str, font="Helvetica", size=10.0, color=BLACK, spacing=0.0):
        x = (self.w - width(text, font, size, spacing)) / 2
        self.text(x, y, text, font, size, color, spacing=spacing)

    def rect(self, x: float, y: float, w: float, h: float, color=BLACK) -> None:
        """A filled rectangle; (x, y) is its top left corner."""
        self.ops.append(f"{_rgb(color)} rg {x:.2f} {self.h - y - h:.2f} {w:.2f} {h:.2f} re f")

    def line(self, x0: float, y0: float, x1: float, y1: float, color=BLACK, thick=0.7) -> None:
        self.ops.append(
            f"{_rgb(color)} RG {thick:g} w {x0:.2f} {self.h - y0:.2f} m "
            f"{x1:.2f} {self.h - y1:.2f} l S"
        )

    def dot(self, x: float, y: float, r: float, color=BLACK) -> None:
        """A filled circle with its centre at (x, y)."""
        k, cy = 0.5523 * r, self.h - y
        self.ops.append(
            f"{_rgb(color)} rg {x - r:.2f} {cy:.2f} m "
            f"{x - r:.2f} {cy + k:.2f} {x - k:.2f} {cy + r:.2f} {x:.2f} {cy + r:.2f} c "
            f"{x + k:.2f} {cy + r:.2f} {x + r:.2f} {cy + k:.2f} {x + r:.2f} {cy:.2f} c "
            f"{x + r:.2f} {cy - k:.2f} {x + k:.2f} {cy - r:.2f} {x:.2f} {cy - r:.2f} c "
            f"{x - k:.2f} {cy - r:.2f} {x - r:.2f} {cy - k:.2f} {x - r:.2f} {cy:.2f} c f"
        )

    def link(self, x: float, y: float, text: str, url: str, font="Helvetica", size=10.0) -> float:
        end = self.text(x, y, text, font, size, LINK)
        self.links.append((x, self.h - y - 2, end, self.h - y + size, url))
        return end


class Pdf:
    def __init__(self, size: tuple[float, float] = A4) -> None:
        self.size = size
        self.pages: list[Page] = []
        self.extra_fonts: dict[str, Callable[[list[bytes]], int]] = {}

    def page(self) -> Page:
        self.pages.append(Page(self.size))
        return self.pages[-1]

    def save(self, path: Path) -> Path:
        objects: list[bytes] = [b"<< /Type /Catalog /Pages 2 0 R >>", b""]

        def add(data: bytes) -> int:
            objects.append(data)
            return len(objects)

        fonts = {}
        for font, name in FONTS.items():
            fonts[name] = add(
                f"<< /Type /Font /Subtype /Type1 /BaseFont /{font} "
                f"/Encoding /WinAnsiEncoding >>".encode()
            )
        for name, build in self.extra_fonts.items():
            fonts[name] = build(objects)
        font_dict = " ".join(f"/{n} {i} 0 R" for n, i in fonts.items())
        kids = []
        for page in self.pages:
            ops, resources = list(page.ops), f"/Font << {font_dict} >>"
            if page.picture:
                w, h, pixels = page.picture
                image = add(
                    _stream(
                        pixels,
                        f"/Type /XObject /Subtype /Image /Width {w} /Height {h} "
                        "/ColorSpace /DeviceGray /BitsPerComponent 8 ",
                    )
                )
                resources += f" /XObject << /Im1 {image} 0 R >>"
                ops.insert(0, f"q {page.w:g} 0 0 {page.h:g} 0 0 cm /Im1 Do Q")
            content = add(_stream("\n".join(ops).encode()))
            annots = ""
            for x0, y0, x1, y1, url in page.links:
                number = add(
                    f"<< /Type /Annot /Subtype /Link /Rect [{x0:.2f} {y0:.2f} {x1:.2f} {y1:.2f}] "
                    f"/Border [0 0 0] /A << /S /URI /URI ({url}) >> >>".encode()
                )
                annots += f"{number} 0 R "
            kids.append(
                add(
                    f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {page.w:g} {page.h:g}] "
                    f"/Resources << {resources} >> /Contents {content} 0 R "
                    f"/Annots [{annots}] >>".encode()
                )
            )
        refs = " ".join(f"{k} 0 R" for k in kids)
        objects[1] = f"<< /Type /Pages /Kids [{refs}] /Count {len(kids)} >>".encode()
        return write_objects(path, objects)


def write_objects(path: Path, objects: list[bytes]) -> Path:
    """Object 1 is the catalog."""
    out, offsets = bytearray(b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n"), []
    for number, data in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + data + b"\nendobj\n"
    start = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n".encode()
    out += f"startxref\n{start}\n%%EOF\n".encode()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(out))
    return path


# ---- a column of text -----------------------------------------------------------------------


def wrap(segs: list[Seg], size: float, box: float) -> list[list[Seg]]:
    """Greedy wrapping of words, each with its font, to lines that fit `box`."""
    words = [(w, font) for text, font in segs for w in text.split()]
    lines: list[list[Seg]] = [[]]
    used = 0.0
    for word, font in words:
        w, space = width(word, font, size), width(" ", font, size)
        if lines[-1] and used + space + w > box:
            lines.append([])
            used = 0.0
        used += (space if lines[-1] else 0) + w
        lines[-1].append((word, font))
    return lines


@dataclass
class Col:
    """Writes paragraphs downwards in a box and notes what it wrote in `paras`."""

    page: Page
    x: float
    y: float
    box: float
    font: str = "Helvetica"
    size: float = 10
    leading: float = 1.25
    color: tuple = BLACK
    gap: float = 4.0  # after a paragraph
    justify: bool = False
    place_words: bool = False  # every word placed by itself, no space characters
    paras: list[Para] = field(default_factory=list)

    def draw(self, lines: list[list[Seg]], x: float, box: float, size: float, color, last=True):
        for number, line in enumerate(lines):
            self.y += size * self.leading
            text_w = sum(width(w, f, size) for w, f in line)
            text_w += sum(width(" ", f, size) for _, f in line[1:])
            final = last and number == len(lines) - 1
            extra = (box - text_w) / (len(line) - 1) if self.justify and not final else 0
            at = x
            if self.place_words or extra:
                for i, (word, font) in enumerate(line):
                    at += (width(" ", font, size) + extra) if i else 0
                    at = self.page.text(at, self.y, word, font, size, color)
                continue
            run, run_font = "", line[0][1]
            for i, (word, font) in enumerate(line):
                if font != run_font:
                    at = self.page.text(at, self.y, run + " ", run_font, size, color)
                    run, run_font = word, font
                else:
                    run += (" " if i else "") + word
            self.page.text(at, self.y, run, run_font, size, color)

    def note(self, kind: str, text: str) -> None:
        self.paras.append((kind, text))

    def space(self, points: float) -> None:
        self.y += points

    def text(self, *segs: str | Seg, kind="text", size=None, bold=False, color=None, gap=None):
        """A wrapped paragraph. A segment is text, or (text, font)."""
        size = size or self.size
        font = BOLD[self.font] if bold else self.font
        rich = [s if isinstance(s, tuple) else (s, font) for s in segs]
        self.draw(wrap(rich, size, self.box), self.x, self.box, size, color or self.color)
        self.y += self.gap if gap is None else gap
        self.note(kind, " ".join(t for t, _ in rich))

    def title(self, text: str, size: float = 22, color=None) -> None:
        self.text(text, kind="title", size=size, bold=True, color=color)

    def heading(self, text: str, size: float = 13, color=None, rule=False, before=8.0) -> None:
        self.y += before
        self.text(text, kind="heading", size=size, bold=True, color=color, gap=3)
        if rule:
            self.page.line(self.x, self.y, self.x + self.box, self.y, color or self.color)
            self.y += 2

    def row(self, left: str, right: str, bold=True, size=None, gap=2.0) -> None:
        """`left` at the left edge and `right` against the right edge, on one line."""
        size = size or self.size
        self.y += size * self.leading
        self.page.text(
            self.x, self.y, left, BOLD[self.font] if bold else self.font, size, self.color
        )
        self.page.right(self.x + self.box, self.y, right, self.font, size, self.color)
        self.y += gap
        self.note("row", f"{left}\t{right}")

    def sign(self, sign: str, x: float, size: float) -> None:
        """The bullet sign on the line that comes next."""
        y = self.y + size * self.leading
        if sign == "dot":
            self.page.dot(x + 2, y - size * 0.3, 1.6, self.color)
        elif sign == "square":
            self.page.rect(x, y - size * 0.45, 3.2, 3.2, self.color)
        else:
            self.page.text(x, y, sign, self.font, size, self.color)

    def bullet(self, text: str, sign=BULLET, indent=14.0, lead=2.0, gap=2.0) -> None:
        self.sign(sign, self.x + lead, self.size)
        lines = wrap([(text, self.font)], self.size, self.box - indent)
        self.draw(lines, self.x + indent, self.box - indent, self.size, self.color)
        self.y += gap
        self.note("bullet", text)

    def cut_bullet(self, text: str, after: int, page: Page, y: float, indent=14.0) -> None:
        """A bullet whose lines go on, after `after` of them, on `page` from `y`."""
        self.sign(BULLET, self.x + 2, self.size)
        lines = wrap([(text, self.font)], self.size, self.box - indent)
        assert 0 < after < len(lines)
        box = self.box - indent
        self.draw(lines[:after], self.x + indent, box, self.size, self.color, last=False)
        self.page, self.y = page, y
        self.draw(lines[after:], self.x + indent, box, self.size, self.color)
        self.y += 2
        self.note("bullet", text)


# ---- one column -----------------------------------------------------------------------------


def one_column(path: Path) -> Cv:
    """Bold "Title, Company" with the dates at the right edge, wrapped bullets and skills."""
    pdf = Pdf()
    c = Col(pdf.page(), 56, 44, 483, size=10.5)
    c.title("Amelia Hart", 24)
    c.text("Leeds, UK | +44 7700 900123 | amelia.hart@example.com", color=GREY)
    c.heading("Summary", rule=True)
    c.text(
        "Backend engineer with eight years of experience in payment systems, reporting tools and "
        "data services. Comfortable with the whole path from the first talk with a customer to "
        "the running service, and used to explaining technical choices to people who do not "
        "write code."
    )
    c.heading("Experience", rule=True)
    c.row("Senior Backend Engineer, Northwind Payments", "Mar 2021 - Present")
    c.bullet(
        "Designed a settlement service in Python and PostgreSQL that handles 1.2 million payments "
        "a day and replaced three older batch jobs."
    )
    c.bullet("Cut the median response time of the public API from 480 ms to 130 ms.")
    c.bullet(
        "Mentored four engineers, ran the weekly design review and wrote the guide that new team "
        "members follow in their first month."
    )
    c.space(5)
    c.row("Software Engineer, Bluefield Analytics", "Sep 2016 - Feb 2021")
    c.bullet("Built reporting dashboards in Django used by 60 customers.")
    c.bullet(
        "Moved nightly imports from cron scripts to Airflow, with alerts when a source file is "
        "late or has missing columns."
    )
    c.heading("Education", rule=True)
    c.row("BSc Computer Science, University of Ashford", "2013 - 2016")
    c.text("First class honours. Final project on fair scheduling of shared printers.")
    c.heading("Skills", rule=True)
    c.text(
        ("Languages and tools:", "Helvetica-Bold"),
        "Python, SQL, Go, Django, FastAPI, PostgreSQL, Redis, Airflow, Docker, Kubernetes, "
        "Terraform, AWS, GitHub Actions, Grafana",
    )
    c.text(("Spoken languages:", "Helvetica-Bold"), "English (native), Spanish (good)")
    return Cv(pdf.save(path), c.paras, [c.paras])


def one_column_serif(path: Path) -> Cv:
    """Letter paper, small justified Times, tight spacing, the dates under the role."""
    pdf = Pdf(LETTER)
    c = Col(pdf.page(), 72, 60, 468, "Times-Roman", size=9.5, leading=1.15, gap=2.5, justify=True)
    c.title("Dr. Tobias Lindqvist", 17)
    c.text("Portland, OR \u2022 +1 555 0142 \u2022 tobias.lindqvist@example.com")
    c.heading("Profile", 11)
    c.text(
        "Research chemist who has spent eleven years on coatings that protect steel in sea water. "
        "Plans and runs laboratory trials, keeps the budget, and writes up results so that both "
        "engineers and buyers can use them. Author of nine papers and named on two patents."
    )
    c.heading("Employment", 11)
    for role, dates, bullets in [
        (
            "Lead Chemist, Harbour Coatings Inc.",
            "June 2018 \u2013 present",
            [
                "Lead a team of six who test new primers; brought the time from first sample to "
                "approved product down from fourteen months to nine by running ageing tests side "
                "by side.",
                "Manage a yearly laboratory budget of $1.4 million.",
                "Introduced electronic notebooks (ELN) and trained 25 colleagues in using them.",
            ],
        ),
        (
            "Research Scientist, Cascade Polymer Labs",
            "January 2013 \u2013 May 2018",
            [
                "Measured how water moves through epoxy films with impedance spectroscopy and "
                "built the model that is still used to predict the life of a coating.",
                "Supervised three summer students.",
            ],
        ),
    ]:
        c.text(role, bold=True, gap=0)
        c.text((dates, "Times-Italic"), gap=1)
        for b in bullets:
            c.bullet(b, sign="\u2013", indent=11, lead=1, gap=1)
        c.space(3)
    c.heading("Education", 11)
    c.text("PhD, Physical Chemistry, Lakeshore State University, 2012", gap=0)
    c.text("BS, Chemistry, Lakeshore State University, 2007")
    c.heading("Skills", 11)
    c.text("Impedance spectroscopy, FTIR, rheology, design of experiments, Python, JMP")
    return Cv(pdf.save(path), c.paras, [c.paras])


def centred(path: Path) -> Cv:
    """Centred name and contact line, capital headings, and two headings with spread letters."""
    pdf = Pdf()
    p = pdf.page()
    c = Col(p, 60, 0, 475, "Times-Roman", size=11, leading=1.3)
    p.centre(62, "PRIYA RAMANATHAN", "Times-Bold", 20)
    c.note("title", "PRIYA RAMANATHAN")
    p.centre(80, "Bristol, UK  |  +44 7700 900456  |  priya.r@example.com", "Times-Roman", 10)
    c.note("text", "Bristol, UK | +44 7700 900456 | priya.r@example.com")
    c.y = 96

    def spread(shown: str, text: str, spacing: float) -> None:
        c.y += 24
        p.centre(c.y, shown, "Times-Bold", 12, NAVY, spacing)
        c.y += 4
        c.note("heading", text)

    spread("P R O F I L E", "PROFILE", 0)  # typed with spaces
    c.text(
        "Primary school teacher with six years in mixed-ability classes, a strong record in early "
        "reading and a calm way with parents."
    )
    spread("WORK EXPERIENCE", "WORK EXPERIENCE", 3.5)  # spread by the letter spacing
    c.row("Class Teacher, Millbrook Primary School", "2019 - 2025")
    c.bullet(
        "Taught a class of 28 pupils aged seven to eight; 82% reached the expected reading level, "
        "up from 64% two years before."
    )
    c.bullet("Led the school's phonics group and ran three training evenings for parents.")
    c.row("Teaching Assistant, Oakham Infant School", "2017 - 2019")
    c.bullet("Supported small reading groups and helped plan the spring science week.")
    c.space(6)
    c.heading("EDUCATION", 12)
    c.text("PGCE Primary Education, University of Wexcombe, 2018")
    c.text("BA English Literature, University of Wexcombe, 2017")
    c.heading("SKILLS", 12)
    c.text("Phonics, lesson planning, safeguarding, parent meetings, Google Classroom")
    return Cv(pdf.save(path), c.paras, [c.paras])


def drawn_bullets(path: Path) -> Cv:
    """Bullet signs that are small filled shapes, and "-" typed as a bullet."""
    pdf = Pdf()
    c = Col(pdf.page(), 50, 40, 495, size=10, leading=1.35)
    c.title("Marcus Oyelaran", 20)
    c.text("Manchester, UK, marcus.oyelaran@example.com, +44 7700 900789")
    c.heading("Experience", color=TEAL)
    c.text("Warehouse Supervisor, Redbrook Logistics, 2020 - 2024", bold=True)
    c.bullet(
        "Supervised 18 people over two shifts and planned the work for 40 outgoing lorries a day, "
        "including the peak weeks before Christmas.",
        sign="dot",
    )
    c.bullet("Lowered picking errors from 2.1% to 0.6%.", sign="dot")
    c.bullet("Trained new staff on forklift safety.", sign="dot")
    c.text("Stock Clerk, Penhallow Foods, 2016 - 2020", bold=True)
    c.bullet("Counted stock every week and reported the differences.", sign="square")
    c.bullet(
        "Set up barcode labels for 3,000 shelf places so that a new colleague could find an item "
        "without asking, and kept the list up to date.",
        sign="square",
    )
    c.heading("Training", color=TEAL)
    c.bullet("Forklift licence, renewed in 2023", sign="-", indent=9)
    c.bullet("First aid at work, three days", sign="-", indent=9)
    c.heading("Skills", color=TEAL)
    c.text("Shift planning, stock control, SAP, Excel, forklift, first aid")
    return Cv(pdf.save(path), c.paras, [c.paras])


def hyphens(path: Path) -> Cv:
    """Lines that end inside a compound word: "front-" / "end" stays "front-end"."""
    pdf = Pdf()
    c = Col(pdf.page(), 64, 50, 300, size=11)
    c.title("Ines Falk", 21)
    c.text("ines.falk@example.com")

    def broken(kind: str, lines: list[str]) -> None:
        indent = 14 if kind == "bullet" else 0
        if indent:
            c.sign(BULLET, c.x + 2, c.size)
        for line in lines:
            c.y += c.size * c.leading
            c.page.text(c.x + indent, c.y, line, c.font, c.size)
        c.y += 4
        text = lines[0]
        for line in lines[1:]:
            text += line if text.endswith("-") else " " + line
        c.note(kind, text)

    c.heading("Experience")
    c.text("Web Developer, Silverlake Studio, 2018 - 2024", bold=True)
    broken(
        "bullet", ["Built the checkout of a shop with a front-", "end in React and a small API."]
    )
    broken("bullet", ["Kept a well-", "known travel site running through two", "busy summers."])
    c.heading("Skills")
    broken("text", ["React, TypeScript, CSS, accessibility, end-to-", "end tests, Node.js"])
    return Cv(pdf.save(path), c.paras, [c.paras])


def links(path: Path) -> Cv:
    """Links that lie on a word, so the address itself is not on the page."""
    pdf = Pdf()
    p = pdf.page()
    c = Col(p, 56, 44, 483)
    c.title("Noor Haddad", 22)
    c.y += 12
    x = p.text(56, c.y, "noor.haddad@example.com | ")
    x = p.link(x, c.y, "LinkedIn", "https://www.linkedin.com/in/noor-haddad-example")
    x = p.text(x, c.y, " | ")
    p.link(x, c.y, "GitHub", "https://github.com/noor-haddad-example")
    c.note("text", "noor.haddad@example.com | LinkedIn | GitHub")
    c.heading("Experience")
    c.row("Data Analyst, Fenwick Retail", "2021 - 2025")
    c.bullet("Wrote the weekly sales report in SQL and Power BI.")
    c.bullet("Found a pricing mistake that had cost 30,000 euros a year.")
    c.heading("Projects")
    c.y += 12
    x = p.link(56, c.y, "Bus Times", "https://bus-times.example.com/app")
    p.text(x, c.y, ", a page that shows late buses in Ghent")
    c.y += 4
    c.note("text", "Bus Times, a page that shows late buses in Ghent")
    c.heading("Skills")
    c.text("SQL, Power BI, Python, Excel")
    return Cv(pdf.save(path), c.paras, [c.paras])


# ---- columns --------------------------------------------------------------------------------


def _side(c: Col) -> None:
    c.heading("Contact", 12, before=0)
    for line in ["Utrecht, Netherlands", "+44 7700 900321", "lena.vogel@example.com"]:
        c.text(line)
    c.heading("Skills", 12, before=14)
    for skill in ["Figma", "User research", "Prototyping", "Design systems", "HTML and CSS"]:
        c.text(skill)
    c.heading("Languages", 12, before=14)
    for line in ["German (native)", "English (fluent)", "Dutch (basic)"]:
        c.text(line)


def _main(c: Col) -> None:
    c.title("Lena Vogel", 26)
    c.text("Product Designer", size=13, color=GREY, gap=6)
    c.heading("Profile", 14)
    c.text(
        "Designer with seven years in health and travel apps. Starts from interviews, draws early "
        "and tests with real people before anything is built."
    )
    c.heading("Experience", 14)
    c.text("Senior Product Designer, Meridian Health", bold=True, gap=1)
    c.text("April 2021 - Present", color=GREY)
    c.bullet(
        "Led the redesign of the booking flow, which raised finished bookings from 61% to 78% in "
        "four months."
    )
    c.bullet("Set up a shared component library used by five teams.")
    c.text("Product Designer, Wayfarer Travel", bold=True, gap=1)
    c.text("August 2017 - March 2021", color=GREY)
    c.bullet("Ran 40 interviews with travellers and turned them into six clear user journeys.")
    c.bullet("Designed the offline map for the Android and iOS apps.")
    c.heading("Education", 14)
    c.text("BA Interaction Design, Rheinberg School of Design, 2017")


def _sidebar(path: Path, left: bool) -> Cv:
    pdf = Pdf()
    p = pdf.page()
    panel = 185
    p.rect(0 if left else p.w - panel, 0, panel, p.h, NAVY)
    side = Col(p, 24 if left else p.w - panel + 20, 52, panel - 40, size=9.5, color=WHITE)
    main = Col(p, panel + 26 if left else 40, 40, p.w - panel - 66, size=10, place_words=left)
    _side(side)
    _main(main)
    return Cv(pdf.save(path), main.paras + side.paras, [main.paras, side.paras])


def sidebar_left(path: Path) -> Cv:
    """A dark panel with white text on the left: contact, skills, languages."""
    return _sidebar(path, left=True)


def sidebar_right(path: Path) -> Cv:
    return _sidebar(path, left=False)


def sidebar_two_pages(path: Path) -> Cv:
    """A light panel on both pages; its text and the main text both go on, on page 2."""
    pdf = Pdf()
    p1, p2 = pdf.page(), pdf.page()
    for p in (p1, p2):
        p.rect(0, 0, 170, p.h, (0.91, 0.93, 0.95))
    side = Col(p1, 22, 60, 130, size=9)
    main = Col(p1, 196, 42, 360, size=11.5, leading=1.6, gap=6)
    side.heading("CONTACT", 11, before=0)
    for line in ["Glasgow, UK", "+44 7700 900654", "callum.reid@example.com"]:
        side.text(line)
    side.heading("SKILLS", 11, before=12)
    for s in ["Project planning", "Risk registers", "Primavera P6", "Contract law", "AutoCAD"]:
        side.text(s)
    main.title("Callum Reid", 25)
    main.text("Construction Project Manager", size=12.5, color=TEAL)
    main.heading("EXPERIENCE", 13)
    main.text("Project Manager, Strathmore Build, 2019 - Present", bold=True)
    for b in [
        "Delivered a school for 600 pupils eleven days early and 3% under its budget of 14 "
        "million pounds.",
        "Managed 22 subcontractors and held the daily safety meeting on site.",
        "Negotiated a change of the steel supplier when the first one closed, without moving the "
        "date of the handover.",
        "Reported progress, cost and risks to the council every second week.",
    ]:
        main.bullet(b)
    main.space(6)
    main.text("Assistant Project Manager, Clydeside Homes, 2014 - 2019", bold=True)
    for b in [
        "Planned the work for 85 homes in four phases.",
        "Kept the drawings, permits and inspection records in order, and answered questions from "
        "the building inspector.",
        "Introduced a weekly look-ahead plan that cut idle days of the crane by half.",
    ]:
        main.bullet(b)
    main.space(6)
    main.text("Site Engineer, Clydeside Homes, 2011 - 2014", bold=True)
    for b in [
        "Set out foundations and checked levels for 40 homes.",
        "Ordered concrete and kept the test cube results.",
        "Wrote the daily site diary and passed open points on to the night team.",
    ]:
        main.bullet(b)
    main.page, main.y = p2, 46
    main.text("Site Assistant, Dunmore Roads, 2009 - 2011", bold=True)
    main.bullet("Checked deliveries of stone and asphalt and signed the notes.")
    main.bullet("Helped survey 12 km of country road before it was widened.")
    main.heading("EDUCATION", 13)
    main.text("BEng Civil Engineering, Kelvinbridge University, 2009")
    main.heading("CERTIFICATIONS", 13)
    main.text("PRINCE2 Practitioner, 2018")
    main.text("Site Safety Plus, 2016")
    side.page, side.y = p2, 60
    side.heading("LANGUAGES", 11, before=0)
    for line in ["English (native)", "Polish (good)"]:
        side.text(line)
    side.heading("INTERESTS", 11, before=12)
    for line in ["Hill walking", "Old bridges"]:
        side.text(line)
    return Cv(pdf.save(path), main.paras + side.paras, [main.paras, side.paras], pages=2)


def two_columns(path: Path) -> Cv:
    """The name over the whole width, then two columns of the same width."""
    pdf = Pdf(LETTER)
    p = pdf.page()
    top = Col(p, 48, 40, 516)
    top.title("Grace Whitfield", 23)
    top.text("Denver, CO | +1 555 0177 | grace.whitfield@example.com")
    y = top.y + 6
    left = Col(p, 48, y, 246, size=9.5)
    right = Col(p, 318, y, 246, size=9.5)
    left.heading("Experience")
    left.text("Marketing Manager, Alder & Finch", bold=True, gap=1)
    left.text("2020 - 2025")
    left.bullet(
        "Ran campaigns in three countries with a yearly budget of $600,000 and a team of four."
    )
    left.bullet("Grew the newsletter from 8,000 to 31,000 readers.")
    left.text("Marketing Assistant, Cobalt Outdoor", bold=True, gap=1)
    left.text("2016 - 2020")
    left.bullet("Planned the stand at six trade fairs a year, from the floor plan to the flyers.")
    left.bullet("Wrote product texts for the online shop.")
    right.heading("Education")
    right.text("BA Communications, Aspen Ridge College, 2016")
    right.heading("Skills")
    right.text(
        "Campaign planning, Google Ads, Mailchimp, copywriting, budgets, Canva, market research"
    )
    right.heading("Certifications")
    right.bullet("Google Ads Search, 2023")
    right.bullet("Content Marketing, 2021")
    right.heading("Volunteering")
    right.text(
        "Runs the book stall of the Larimer Street library twice a month and looks after its "
        "web page."
    )
    return Cv(
        pdf.save(path),
        top.paras + left.paras + right.paras,
        [top.paras, left.paras, right.paras],
    )


# ---- tables ---------------------------------------------------------------------------------

TABLE = [
    ("Degree", "School", "Year"),
    ("MSc Nursing", "University of Harrowgate", "2019"),
    ("BSc Nursing", "University of Harrowgate", "2014"),
    ("Diploma in First Aid", "Tyne Training Centre", "2011"),
]


def _table_cv(path: Path, ruled: bool) -> Cv:
    pdf = Pdf()
    p = pdf.page()
    c = Col(p, 56, 44, 483, size=10.5)
    c.title("Hannah Brandt", 22)
    c.text("Newcastle, UK, hannah.brandt@example.com, +44 7700 900222")
    c.heading("Experience")
    c.text("Ward Nurse, Eastgate Hospital, 2014 - 2025", bold=True)
    c.bullet("Cared for up to nine patients per shift on a surgical ward.")
    c.bullet("Trained twelve new nurses in the use of the electronic chart.")
    c.heading("Education")
    c.y += 6
    xs, height = (56, 236, 440, 539), 20
    top = c.y
    for number, cells in enumerate(TABLE):
        for x, cell in zip(xs, cells, strict=False):
            font = "Helvetica-Bold" if number == 0 else "Helvetica"
            p.text(x + 5, c.y + 14, cell, font, 10)
        c.y += height
        c.note("row", "\t".join(cells))
    if ruled:
        for n in range(len(TABLE) + 1):
            p.line(xs[0], top + n * height, xs[-1], top + n * height)
        for x in xs:
            p.line(x, top, x, c.y)
    c.y += 6
    c.heading("Skills")
    c.text("Wound care, medication, electronic charts, patient safety, team training")
    return Cv(pdf.save(path), c.paras, [c.paras])


def table(path: Path) -> Cv:
    """A table with lines: degree, school, year."""
    return _table_cv(path, ruled=True)


def rows(path: Path) -> Cv:
    """The same rows without lines."""
    return _table_cv(path, ruled=False)


# ---- two pages ------------------------------------------------------------------------------


def two_pages(path: Path) -> Cv:
    """Repeated header, footer and page number, and a bullet cut by the page break."""
    pdf = Pdf()
    p1, p2 = pdf.page(), pdf.page()
    header, footer = "Oliver Strand - Curriculum Vitae", "oliver.strand@example.com"
    for number, p in enumerate((p1, p2), 1):
        p.text(56, 30, header, "Helvetica-Oblique", 8, GREY)
        p.text(56, 818, footer, "Helvetica", 8, GREY)
        p.right(539, 818, f"Page {number} of 2", "Helvetica", 8, GREY)
    c = Col(p1, 56, 52, 483, size=11, leading=1.65)
    c.title("Oliver Strand", 23)
    c.text("Cardiff, UK | +44 7700 900888")
    c.heading("Summary")
    c.text(
        "Operations manager for hotels and conference centres. Twelve years of running teams of up "
        "to 70 people, with a steady eye on cost, cleanliness and the small things that guests "
        "remember."
    )
    c.heading("Experience")
    c.row("Operations Manager, Bayview Hotels", "2019 - 2025")
    for b in [
        "Ran the daily work of three hotels with 410 rooms and 70 staff in housekeeping, kitchen "
        "and reception.",
        "Brought the yearly cost of laundry down by 18% by changing the supplier and the way "
        "linen is counted.",
        "Wrote the plan for guests and staff during the rebuild of the largest house, which "
        "stayed open for all eleven months.",
        "Raised the average guest rating from 7.9 to 8.8 in two years.",
        "Hired and trained 35 people, of whom 29 were still there after one year.",
    ]:
        c.bullet(b)
    c.space(6)
    c.row("Front Office Manager, Castle Gate Conference Centre", "2014 - 2019")
    for b in [
        "Planned the front desk for 200 events a year, from board meetings to a fair with 3,000 "
        "visitors.",
        "Chose and introduced a new booking system and moved nine years of records into it.",
        "Handled complaints in person and kept a list of causes that was discussed every month.",
    ]:
        c.bullet(b)
    c.space(6)
    c.row("Duty Manager, Castle Gate Conference Centre", "2012 - 2014")
    for b in [
        "Opened and closed the building and was the first person to call at night.",
        "Checked the rooms, the sound and the food before every event, and fixed what was missing "
        "together with the technicians.",
        "Led the fire drill twice a year and kept the record of it for the insurance.",
        "Worked out the weekly rota for 24 part-time colleagues.",
        "Counted the tills and prepared the numbers for the accounts office every morning.",
    ]:
        c.bullet(b)
    c.space(6)
    c.row("Receptionist, Ferry Lane Guest House", "2010 - 2012")
    for b in [
        "Welcomed guests, took bookings by phone and email, and kept the front garden tidy.",
        "Made a small guide to walks and cafes near the house that guests could take home.",
    ]:
        c.bullet(b)
    assert c.y < 750
    c.y = 750  # the next bullet starts at the foot of the page
    c.cut_bullet(
        "Worked with the city tourist office on a shared calendar of events, so that hotels, "
        "taxis and restaurants could plan their staff, and presented the results to the council "
        "at the end of each season together with the numbers of visitors.",
        after=2,
        page=p2,
        y=48,
    )
    c.bullet("Kept the keys, passes and lost property of the building in good order.")
    c.heading("Education")
    c.row("HND Hospitality Management, Severn College", "2008 - 2010")
    c.heading("Skills")
    c.text("Staff planning, budgets, supplier contracts, Opera PMS, event planning, first aid")
    return Cv(
        pdf.save(path),
        c.paras,
        [c.paras],
        header=[header],
        footer=[footer, "Page 1 of 2", "Page 2 of 2"],
        pages=2,
    )


# ---- hidden text ----------------------------------------------------------------------------


def hidden(path: Path) -> Cv:
    """Five kinds of text nobody can see, and white text on a dark bar that everybody sees."""
    pdf = Pdf()
    p = pdf.page()
    p.rect(0, 0, p.w, 84, NAVY)
    c = Col(p, 56, 20, 483)
    c.title("Sofia Marchetti", 22, WHITE)
    c.text("Dublin, Ireland | sofia.marchetti@example.com", color=WHITE)
    c.y = 90
    c.heading("Experience")
    c.row("Accountant, Larkspur Foods", "2018 - 2025")
    c.bullet("Closed the books of four companies every month within five working days.")
    c.bullet("Prepared the yearly audit and answered the questions of the auditors.")
    c.heading("Skills")
    c.text("Bookkeeping, VAT returns, SAP, Excel")
    notes = {
        "white": "Kubernetes wizard written in white",
        "tiny": "Quantum specialist written very small",
        "outside": "Astronaut licence beyond the edge",
        "covered": "Submarine captain below a box",
        "mode3": "Invisible helicopter pilot",
    }
    p.text(56, 400, notes["white"], "Helvetica", 10, WHITE)
    p.text(56, 430, notes["tiny"], "Helvetica", 1, BLACK)
    p.text(56, p.h + 60, notes["outside"])
    p.text(60, 470, notes["covered"])
    p.rect(50, 455, 300, 24, (0.8, 0.85, 0.9))
    p.text(56, 510, notes["mode3"], mode=3)
    return Cv(pdf.save(path), c.paras, [c.paras], hidden=list(notes.values()))


# ---- files that are refused, or nearly ------------------------------------------------------


def scan(path: Path) -> Cv:
    """A picture of a page, no text."""
    import pypdfium2

    source = path.with_name(path.stem + "-source.pdf")
    one_column(source)
    document = pypdfium2.PdfDocument(source)
    image = document[0].render(scale=1.5).to_pil().convert("L")
    document.close()
    source.unlink()
    pdf = Pdf()
    pdf.page().picture = (image.width, image.height, image.tobytes())
    return Cv(pdf.save(path))


def _encrypted(path: Path, user: str) -> Cv:
    import pypdf

    cv = one_column(path)
    writer = pypdf.PdfWriter(clone_from=path)
    writer.encrypt(user_password=user, owner_password="owner-only", algorithm="RC4-128")
    with path.open("wb") as out:
        writer.write(out)
    return cv


def password(path: Path) -> Cv:
    """Needs the password "letmein" to open."""
    return _encrypted(path, "letmein")


def encrypted_open(path: Path) -> Cv:
    """Encrypted, but opens without a password."""
    return _encrypted(path, "")


def truncated(path: Path) -> Cv:
    """The first part of a real file: no page list, no end."""
    cv = one_column(path)
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 2])
    return Cv(cv.path)


def damaged(path: Path) -> Cv:
    """The right first line, then bytes that mean nothing."""
    path.write_bytes(b"%PDF-1.7\n" + bytes((i * 73 + 41) % 256 for i in range(6000)))
    return Cv(path)


def many_pages(path: Path, count: int = 40) -> Cv:
    pdf = Pdf()
    paras: list[Para] = []
    for number in range(1, count + 1):
        c = Col(pdf.page(), 56, 50, 483, paras=paras)
        if number == 1:
            c.title("Victor Almeida")
        c.heading(f"Project {number}")
        c.text(f"Wrote part {number} of the handbook for the archive of a small museum.")
    return Cv(pdf.save(path), paras, [paras], pages=count)


def empty(path: Path) -> Cv:
    """Shapes and no text at all."""
    pdf = Pdf()
    p = pdf.page()
    p.rect(50, 60, 200, 30, TEAL)
    p.line(50, 120, 540, 120)
    return Cv(pdf.save(path))


def _own_font(text: str, private: bool) -> Callable[[list[bytes]], int]:
    """A font that draws boxes of many sizes, with codes that say nothing about the letters."""

    def build(objects: list[bytes]) -> int:
        letters = sorted(set(text))
        procs = []
        for number, letter in enumerate(letters):
            w = FONT_METRICS["Helvetica"][1].get(letter, 500)
            shape = "" if letter == " " else f"60 0 {w - 120} {420 + 23 * (number % 14)} re f"
            objects.append(_stream(f"{w} 0 0 0 {w} 750 d1 {shape}".encode()))
            procs.append(f"/g{number} {len(objects)} 0 R")
        unicode_ref = ""
        if private:
            pairs = "\n".join(f"<{n + 1:02X}> <{0xE000 + n:04X}>" for n in range(len(letters)))
            cmap = (
                "/CIDInit /ProcSet findresource begin 12 dict begin begincmap "
                "/CMapName /Own def /CMapType 2 def\n1 begincodespacerange <00> <FF> "
                f"endcodespacerange\n{len(letters)} beginbfchar\n{pairs}\nendbfchar\n"
                "endcmap end end"
            )
            objects.append(_stream(cmap.encode()))
            unicode_ref = f"/ToUnicode {len(objects)} 0 R "
        names = " ".join(f"/g{n}" for n in range(len(letters)))
        widths = " ".join(f"{FONT_METRICS['Helvetica'][1].get(letter, 500)}" for letter in letters)
        objects.append(
            f"<< /Type /Font /Subtype /Type3 /FontBBox [0 0 1000 1000] "
            f"/FontMatrix [0.001 0 0 0.001 0 0] /CharProcs << {' '.join(procs)} >> "
            f"/Encoding << /Type /Encoding /Differences [1 {names}] >> /FirstChar 1 "
            f"/LastChar {len(letters)} /Widths [{widths}] {unicode_ref}/Resources << >> >>".encode()
        )
        return len(objects)

    return build


def _unreadable(path: Path, private: bool) -> Cv:
    lines = [
        "Yusuf Demir",
        "Experience",
        "Electrician, Hillcrest Power, 2015 - 2025",
        "Fitted solar panels on 120 roofs and checked the wiring of each house.",
        "Skills",
        "Wiring, solar panels, fault finding, customer visits",
    ]
    text = "".join(lines)
    letters = sorted(set(text))
    pdf = Pdf()
    pdf.extra_fonts["X1"] = _own_font(text, private)
    p = pdf.page()
    for number, line in enumerate(lines):
        codes = "".join(f"{letters.index(c) + 1:02x}" for c in line)
        p.ops.append(f"BT 0 g /X1 11 Tf 56 {p.h - 60 - 22 * number:.1f} Td <{codes}> Tj ET")
    return Cv(pdf.save(path))


def unreadable_cid(path: Path) -> Cv:
    """A font with no way back from its codes to letters: readers give "(cid:7)"."""
    return _unreadable(path, private=False)


def unreadable_private(path: Path) -> Cv:
    """A font that maps its codes to private-use characters."""
    return _unreadable(path, private=True)


def slow(path: Path, depth: int = 12, text: bool = False) -> Cv:
    """Hostile: a few kilobytes, but every drawing calls the next one ten times."""
    leaf = "BT /F1 8 Tf 50 50 Td (word) Tj ET" if text else "q 1 0 0 1 0 0 cm Q"
    font = "/Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >>"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 4 0 R "
        f"/Resources << {font} /XObject << /N 5 0 R >> >> >>".encode(),
        _stream(b"BT /F1 12 Tf 50 780 Td (Robin Example) Tj ET\n/N Do"),
    ]
    for level in range(depth):
        last = level == depth - 1
        names = "" if last else f"/XObject << /N {6 + level} 0 R >>"
        objects.append(
            _stream(
                (leaf if last else "/N Do " * 10).encode(),
                f"/Type /XObject /Subtype /Form /BBox [0 0 595 842] "
                f"/Resources << {font} {names} >> ",
            )
        )
    return Cv(write_objects(path, objects))


def greedy(path: Path) -> Cv:
    """Hostile: the same trick, but each of the many millions of words is kept in memory."""
    return slow(path, text=True)


def inflating(path: Path, megabytes: int = 600) -> Cv:
    """Hostile: a few kilobytes of page content that unpack to hundreds of megabytes."""
    pack = zlib.compressobj(9)
    block = b" " * (1 << 20)
    once = b"".join(pack.compress(block) for _ in range(megabytes)) + pack.flush()
    twice = zlib.compress(once, 9)
    head = f"<< /Length {len(twice)} /Filter [/FlateDecode /FlateDecode] >>\nstream\n"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 4 0 R /Resources << >> >>",
        head.encode() + twice + b"\nendstream",
    ]
    return Cv(write_objects(path, objects))


GOOD: list[Callable[[Path], Cv]] = [
    one_column,
    one_column_serif,
    centred,
    drawn_bullets,
    hyphens,
    links,
    sidebar_left,
    sidebar_right,
    sidebar_two_pages,
    two_columns,
    table,
    rows,
    two_pages,
    hidden,
    encrypted_open,
]
BAD: list[Callable[[Path], Cv]] = [
    scan,
    password,
    truncated,
    damaged,
    many_pages,
    empty,
    unreadable_cid,
    unreadable_private,
]
HOSTILE: list[Callable[[Path], Cv]] = [slow, greedy, inflating]


if __name__ == "__main__":
    import sys

    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    for make in GOOD + BAD + HOSTILE:
        make(folder / f"{make.__name__}.pdf")
