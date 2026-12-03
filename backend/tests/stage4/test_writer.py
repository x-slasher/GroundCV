"""S4-T04 to T11, T25 to T28: the DOCX writer."""

from __future__ import annotations

import zipfile

import docx
import pytest
from lxml import etree

from core.docx_package import MAIN_PART, DocxPackage
from core.ingest.ooxml import qn
from core.ingest.pipeline import ingest
from core.ingest.region_map import build_region_map
from core.schemas import EditOp
from core.writer.apply_edits import apply_edits, norm, reorder_skill_line
from core.writer.validate import validate_docx

EDITABLE = [
    "cv_single_column",
    "cv_layout_table",
    "cv_data_tables",
    "cv_textbox_sidebar",
    "cv_word_template_sdt",
    "cv_tracked_changes",
    "cv_comments",
    "cv_merged_cells",
    "cv_hidden_text",
    "cv_long",
    "cv_reference",
    "cv_sections_columns",
    "cv_teacher",
    "cv_sales",
    "cv_marketing",
    "cv_student",
]


def _setup(cv_fixtures, tmp_path, name):
    result = ingest(cv_fixtures.path(name), tmp_path / f"in_{name}")
    return result.baseline, result.region_map


def _find(rmap, start: str, **flags):
    return next(
        r
        for r in rmap.regions
        if r.text.startswith(start) and all(getattr(r, k) == v for k, v in flags.items())
    )


def _out(baseline, ops, tmp_path, name="out"):
    return apply_edits(baseline, ops, tmp_path / f"{name}.docx", tmp_path / f"work_{name}")


def _regions(path, tmp_path, tag="check"):
    return build_region_map(DocxPackage.open(path, tmp_path / tag))


def _paragraph_xml(path, tmp_path, address, tag):
    pkg = DocxPackage.open(path, tmp_path / tag)
    rmap = build_region_map(pkg)
    return etree.tostring(rmap.resolve(address))


def test_s4_t04_mismatched_op_is_skipped(cv_fixtures, tmp_path) -> None:
    """S4-T04: an op whose expected_old_text does not match is skipped and logged; the rest
    are applied."""
    baseline, rmap = _setup(cv_fixtures, tmp_path, "cv_single_column")
    a = _find(rmap, "Built REST APIs")
    b = _find(rmap, "Designed the shipment")
    ops = [
        EditOp(
            op="rephrase",
            address=a.address,
            expected_old_text="Something else entirely.",
            new_text="Built REST APIs with FastAPI.",
        ),
        EditOp(
            op="rephrase",
            address=b.address,
            expected_old_text=b.text,
            new_text=b.text.replace("Designed", "Created"),
        ),
    ]
    result = _out(baseline, ops, tmp_path)
    assert [o.address for o in result.applied] == [b.address]
    assert result.skipped[0][0].address == a.address and "no longer matches" in result.skipped[0][1]
    after = _regions(result.path, tmp_path)
    assert after.get(a.address).text == a.text
    assert after.get(b.address).text.startswith("Created the shipment")


def test_s4_t05_rephrase_keeps_formatting(cv_fixtures, tmp_path) -> None:
    """S4-T05: rephrase keeps the run's w:rPr; a bold skill name that survives stays bold."""
    baseline, rmap = _setup(cv_fixtures, tmp_path, "cv_single_column")
    frag = _find(rmap, "Migrated the billing")
    new = "Moved the billing service to Kubernetes, cutting deploy time by 60%."
    result = _out(
        baseline,
        [EditOp(op="rephrase", address=frag.address, expected_old_text=frag.text, new_text=new)],
        tmp_path,
    )
    assert len(result.applied) == 1
    pkg = DocxPackage.open(result.path, tmp_path / "check")
    p = build_region_map(pkg).resolve(frag.address)
    runs = [
        (r.findtext(qn("w:t")), r.find(f"{qn('w:rPr')}/{qn('w:b')}") is not None)
        for r in p.iter(qn("w:r"))
    ]
    assert "".join(t for t, _ in runs if t) == new
    bold = [t for t, b in runs if b]
    assert bold == ["Kubernetes"]


def test_s4_t06_insert_clones_bullet(cv_fixtures, tmp_path) -> None:
    """S4-T06: insert clones a sibling bullet with the same numbering; it is a bullet."""
    baseline, rmap = _setup(cv_fixtures, tmp_path, "cv_single_column")
    anchor = _find(rmap, "Introduced contract tests")
    text = "Processed order events on Kafka, about 50k a day."
    result = _out(
        baseline,
        [EditOp(op="insert", address=anchor.address, after_address=anchor.address, new_text=text)],
        tmp_path,
    )
    assert len(result.applied) == 1
    after = _regions(result.path, tmp_path)
    new = next(r for r in after.regions if r.text == text)
    assert new.is_bullet and new.section == "experience"
    assert new.numbering == anchor.numbering and new.style == anchor.style
    texts = [r.text for r in after.regions]
    assert texts.index(text) == texts.index(anchor.text) + 1


def test_s4_t07_hyperlinks(cv_fixtures, tmp_path) -> None:
    """S4-T07: editing text in a hyperlink paragraph keeps its r:id; an insert never copies a
    hyperlink without its relationship."""
    baseline, rmap = _setup(cv_fixtures, tmp_path, "cv_single_column")
    contact = _find(rmap, "alex.rivera@example.com")
    before = etree.fromstring(_paragraph_xml(baseline, tmp_path, contact.address, "b"))
    ids = [h.get(qn("r:id")) for h in before.iter(qn("w:hyperlink"))]
    new = contact.text.replace("+1 555 0100", "+1 555 0199")
    ops = [
        EditOp(
            op="rephrase", address=contact.address, expected_old_text=contact.text, new_text=new
        ),
        EditOp(
            op="insert",
            address=contact.address,
            after_address=contact.address,
            new_text="Leeds, UK",
        ),
    ]
    result = _out(baseline, ops, tmp_path)
    assert len(result.applied) == 2
    pkg = DocxPackage.open(result.path, tmp_path / "check")
    rmap2 = build_region_map(pkg)
    p = rmap2.resolve(contact.address)
    assert [h.get(qn("r:id")) for h in p.iter(qn("w:hyperlink"))] == ids
    assert rmap2.get(contact.address).text == new
    inserted = p.getnext()
    assert list(inserted.iter(qn("w:hyperlink"))) == []
    rels = pkg.raw("word/_rels/document.xml.rels")
    assert all(i.encode() in rels for i in ids)


def test_s4_t08_text_box_both_copies(cv_fixtures, tmp_path) -> None:
    """S4-T08: a text box edit updates mc:Choice and mc:Fallback identically; longer text is
    refused."""
    baseline, rmap = _setup(cv_fixtures, tmp_path, "cv_textbox_sidebar")
    k8s = _find(rmap, "Kubernetes", region="text_box")
    assert k8s.textbox_pair
    result = _out(
        baseline,
        [
            EditOp(
                op="rephrase", address=k8s.address, expected_old_text="Kubernetes", new_text="Helm"
            )
        ],
        tmp_path,
    )
    assert len(result.applied) == 1
    after = _regions(result.path, tmp_path)
    assert after.get(k8s.address).text == "Helm" and after.text_at(k8s.textbox_pair) == "Helm"

    longer = _out(
        baseline,
        [
            EditOp(
                op="rephrase",
                address=k8s.address,
                expected_old_text="Kubernetes",
                new_text="Kubernetes and Helm",
            )
        ],
        tmp_path,
        "longer",
    )
    assert longer.applied == [] and "longer" in longer.skipped[0][1]
    again = _regions(longer.path, tmp_path, "again")
    assert (
        again.get(k8s.address).text == "Kubernetes"
        and again.text_at(k8s.textbox_pair) == "Kubernetes"
    )


def _table_bytes(path, tmp_path, index, tag):
    pkg = DocxPackage.open(path, tmp_path / tag)
    tables = list(pkg.xml(MAIN_PART).getroot().iter(qn("w:tbl")))
    return etree.tostring(tables[index]), len(tables[index].findall(qn("w:tr")))


def test_s4_t09_data_tables(cv_fixtures, tmp_path) -> None:
    """S4-T09: the education data table is byte-identical in every output (never dropped, R4);
    the skills table accepts items inside existing cells and reorders, with no new rows."""
    baseline, rmap = _setup(cv_fixtures, tmp_path, "cv_data_tables")
    edu = _find(rmap, "Malabar University", region="data_table")
    cell = _find(rmap, "Python, SQL, Scala", region="data_table")
    tools = _find(rmap, "Airflow, dbt", region="data_table")
    bullet = _find(rmap, "Wrote data quality checks")
    ops = [
        EditOp(op="drop", address=edu.address),
        EditOp(
            op="rephrase",
            address=edu.address,
            expected_old_text=edu.text,
            new_text="Somewhere else",
        ),
        EditOp(op="add_skill", address=cell.address, expected_old_text=cell.text, new_text="Go"),
        EditOp(
            op="reorder_skills",
            address=tools.address,
            expected_old_text=tools.text,
            new_text=reorder_skill_line(tools.text, ["BigQuery", "dbt"]),
        ),
        EditOp(op="drop", address=bullet.address),
    ]
    result = _out(baseline, ops, tmp_path)
    assert {o.op for o in result.applied} == {"add_skill", "reorder_skills", "drop"}
    assert len(result.skipped) == 2
    assert _table_bytes(baseline, tmp_path, 0, "b0") == _table_bytes(result.path, tmp_path, 0, "o0")
    (_, rows), (_, out_rows) = (
        _table_bytes(baseline, tmp_path, 1, "b1"),
        _table_bytes(result.path, tmp_path, 1, "o1"),
    )
    assert rows == out_rows
    after = _regions(result.path, tmp_path)
    assert after.get(cell.address).text == "Python, SQL, Scala, Go"
    assert after.get(tools.address).text == "BigQuery, dbt, Airflow, Spark"
    assert bullet.text not in [r.text for r in after.regions]


def _ops_for(rmap):
    bullets = [
        r
        for r in rmap.regions
        if r.is_bullet and r.section == "experience" and r.region in ("body", "layout_table")
    ]
    first, second = bullets[0], bullets[1]
    return [
        EditOp(
            op="rephrase",
            address=first.address,
            expected_old_text=first.text,
            new_text=first.text.rstrip(".") + " daily.",
        ),
        EditOp(
            op="insert",
            address=second.address,
            after_address=second.address,
            new_text="Used Kafka for order events.",
        ),
        EditOp(op="move", address=first.address, after_address=second.address),
    ]


@pytest.mark.parametrize("name", ["cv_single_column", "cv_comments", "cv_tracked_changes"])
def test_s4_t10_minimal_diff(cv_fixtures, tmp_path, name) -> None:
    """S4-T10 (R2): every part other than document.xml is byte-identical to the cleaned
    baseline, including styles, numbering, headers, footers, media and relationships."""
    baseline, rmap = _setup(cv_fixtures, tmp_path, name)
    result = _out(baseline, _ops_for(rmap), tmp_path)
    assert len(result.applied) == 3
    with zipfile.ZipFile(baseline) as a, zipfile.ZipFile(result.path) as b:
        assert a.namelist() == b.namelist()
        changed = [n for n in a.namelist() if a.read(n) != b.read(n)]
    assert changed == [MAIN_PART]


@pytest.mark.parametrize("name", EDITABLE)
def test_s4_t11_outputs_validate(cv_fixtures, tmp_path, name) -> None:
    """S4-T11: the output passes validation for every editable fixture."""
    baseline, rmap = _setup(cv_fixtures, tmp_path, name)
    result = _out(baseline, _ops_for(rmap), tmp_path)
    assert result.applied
    validate_docx(result.path)


def _skills_doc(tmp_path, line_runs, name):
    d = docx.Document()
    d.add_heading("Skills", level=1)
    p = d.add_paragraph()
    for text, bold in line_runs:
        p.add_run(text).bold = bold or None
    path = tmp_path / f"{name}.docx"
    d.save(path)
    result = ingest(path, tmp_path / f"in_{name}")
    return result.baseline, result.region_map


@pytest.mark.parametrize(
    ("runs", "expected"),
    [
        ([("Languages: ", True), ("Python, Go", False)], "Languages: Python, Go, Kafka"),
        ([("Tools: ", True), ("Docker | Git", False)], "Tools: Docker | Git | Kafka"),
        ([("Docker • Git", False)], "Docker • Git • Kafka"),
    ],
)
def test_s4_t25_add_and_reorder_skills(tmp_path, runs, expected) -> None:
    """S4-T25: add_skill appends with the neighbour's formatting and leaves the bold label
    untouched; works with pipe and bullet separators; reorder_skills moves matched items first."""
    baseline, rmap = _skills_doc(tmp_path, runs, "skills")
    line = next(r for r in rmap.regions if r.section == "skills" and not r.is_heading and r.text)
    result = _out(
        baseline,
        [
            EditOp(
                op="add_skill", address=line.address, expected_old_text=line.text, new_text="Kafka"
            )
        ],
        tmp_path,
    )
    assert len(result.applied) == 1
    pkg = DocxPackage.open(result.path, tmp_path / "check")
    p = build_region_map(pkg).resolve(line.address)
    got = [
        (r.findtext(qn("w:t")), r.find(f"{qn('w:rPr')}/{qn('w:b')}") is not None)
        for r in p.iter(qn("w:r"))
    ]
    assert "".join(t for t, _ in got) == expected
    if runs[0][1]:
        assert got[0] == (runs[0][0].rstrip(), True) or got[0] == (runs[0][0], True)
        assert not got[-1][1]  # the new item is not bold like the label

    reordered = reorder_skill_line(expected, ["Kafka"])
    label = runs[0][0] if runs[0][1] else ""
    assert reordered.startswith(label + "Kafka")


def test_s4_t26_add_skill_into_full_text_box_is_refused(cv_fixtures, tmp_path) -> None:
    """S4-T26: add_skill into a full text box is refused (the build then uses another skills
    location or reports it, see test_build)."""
    baseline, rmap = _setup(cv_fixtures, tmp_path, "cv_textbox_sidebar")
    line = _find(rmap, "Kubernetes", region="text_box")
    long_item = "Terraform, Ansible, Prometheus and Grafana"
    result = _out(
        baseline,
        [
            EditOp(
                op="add_skill",
                address=line.address,
                expected_old_text=line.text,
                new_text=long_item,
            )
        ],
        tmp_path,
    )
    assert result.applied == [] and "text box" in result.skipped[0][1]
    assert _regions(result.path, tmp_path).get(line.address).text == "Kubernetes"


def test_s4_t27_correction_changes_only_the_date(cv_fixtures, tmp_path) -> None:
    """S4-T27: an approved correction changes "Present" to "Jun 2024" in that role's
    paragraph only; without the op nothing changes."""
    baseline, rmap = _setup(cv_fixtures, tmp_path, "cv_single_column")
    header = _find(rmap, "Senior Backend Engineer")
    new = header.text.replace("Present", "Jun 2024")
    result = _out(
        baseline,
        [
            EditOp(
                op="rephrase",
                address=header.address,
                expected_old_text=header.text,
                new_text=new,
                reason="correction",
            )
        ],
        tmp_path,
    )
    after = _regions(result.path, tmp_path)
    changed = [
        r.address for r, o in zip(after.regions, rmap.regions, strict=True) if r.text != o.text
    ]
    assert changed == [header.address] and after.get(header.address).text == new
    untouched = _out(baseline, [], tmp_path, "none")
    with zipfile.ZipFile(baseline) as a, zipfile.ZipFile(untouched.path) as b:
        assert all(a.read(n) == b.read(n) for n in a.namelist())


def test_s4_t28_run_merging_only_on_edited_paragraphs(cv_fixtures, tmp_path) -> None:
    """S4-T28: every unedited paragraph's XML is byte-identical to the cleaned baseline."""
    baseline, rmap = _setup(cv_fixtures, tmp_path, "cv_single_column")
    frag = _find(rmap, "Migrated the billing")
    other = _find(rmap, "Cut the nightly batch")
    ops = [
        EditOp(
            op="rephrase",
            address=frag.address,
            expected_old_text=frag.text,
            new_text=frag.text.replace("Migrated", "Moved"),
        ),
        EditOp(
            op="rephrase",
            address=other.address,
            expected_old_text=other.text,
            new_text=other.text.replace("Cut", "Reduced"),
        ),
    ]
    result = _out(baseline, ops, tmp_path)
    edited = {frag.address, other.address}
    base_pkg = DocxPackage.open(baseline, tmp_path / "b")
    out_pkg = DocxPackage.open(result.path, tmp_path / "o")
    base_map, out_map = build_region_map(base_pkg), build_region_map(out_pkg)
    for region in base_map.regions:
        if region.part != MAIN_PART or region.address in edited:
            continue
        assert etree.tostring(base_map.resolve(region.address)) == etree.tostring(
            out_map.resolve(region.address)
        ), region.address
    assert norm(out_map.get(frag.address).text).startswith("Moved")
