"""Strip comments from the working copy (R2).

Removes comment range markers, reference runs, the comments parts (comments.xml,
commentsExtended.xml, commentsIds.xml, commentsExtensible.xml), their relationships and
their content-type overrides. The parts that name the reviewers (people.xml) and the tasks made
from comments go too, also when the file has no comments left.
"""

from __future__ import annotations

import re

from core.docx_package import CONTENT_TYPES, MAIN_PART, DocxPackage
from core.ingest.ooxml import NS, W_R, W_RPR, qn

COMMENT_KINDS = ("comments", "commentsExtended", "commentsIds", "commentsExtensible")
REVIEWER_KINDS = ("people", "documenttasks")
MARKERS = (qn("w:commentRangeStart"), qn("w:commentRangeEnd"))
REFERENCE = qn("w:commentReference")


def _comment_parts(pkg: DocxPackage) -> list[str]:
    parts = set()
    for kind in COMMENT_KINDS:
        parts.update(pkg.related_parts(kind))
    for name in pkg.names():
        base = name.rsplit("/", 1)[-1]
        if name.startswith("word/") and base.startswith("comments") and base.endswith(".xml"):
            parts.add(name)
    return sorted(parts)


def _reviewer_parts(pkg: DocxPackage) -> list[str]:
    parts = {name for kind in REVIEWER_KINDS for name in pkg.related_parts(kind)}
    for name in pkg.names():
        if re.fullmatch(r"word/(people[^/]*|documenttasks/[^/]+)\.xml", name, re.I):
            parts.add(name)
    return sorted(parts)


def has_comments(pkg: DocxPackage) -> bool:
    if _comment_parts(pkg):
        return True
    return any(
        next(pkg.xml(part).getroot().iter(*MARKERS, REFERENCE), None) is not None
        for part in pkg.story_parts()
    )


def _strip_story(pkg: DocxPackage, part: str) -> bool:
    root = pkg.xml(part).getroot()
    changed = False
    for el in list(root.iter(*MARKERS)):
        el.getparent().remove(el)
        changed = True
    for ref in list(root.iter(REFERENCE)):
        run = ref.getparent()
        if run is not None and run.tag == W_R and all(c.tag in (W_RPR, REFERENCE) for c in run):
            run.getparent().remove(run)  # the run exists only for the reference mark
        else:
            ref.getparent().remove(ref)
        changed = True
    if changed:
        pkg.mark_modified(part)
    return changed


def strip_comments(pkg: DocxPackage) -> bool:
    """Remove all comments and the names of reviewers. Returns True if there were comments."""
    changed = False
    for part in pkg.story_parts():
        changed |= _strip_story(pkg, part)

    parts = _comment_parts(pkg)
    if parts:
        changed = True
    parts += _reviewer_parts(pkg)
    targets = set(parts)
    # Relationships from the main document to the comment parts.
    rels_name = pkg.rels_name(MAIN_PART)
    if pkg.has(rels_name):
        root = pkg.xml(rels_name).getroot()
        for rel in list(root):
            target = pkg.resolve_target(MAIN_PART, rel.get("Target", ""))
            kind = rel.get("Type", "").rsplit("/", 1)[-1]
            if kind in COMMENT_KINDS + REVIEWER_KINDS or target in targets:
                root.remove(rel)
                pkg.mark_modified(rels_name)
    # Content-type overrides.
    ct_root = pkg.xml(CONTENT_TYPES).getroot()
    for override in list(ct_root.findall(f"{{{NS['ct']}}}Override")):
        if override.get("PartName", "").lstrip("/") in targets:
            ct_root.remove(override)
            pkg.mark_modified(CONTENT_TYPES)
    # The parts themselves and their own relationship files.
    for part in parts:
        pkg.remove(part)
        own_rels = pkg.rels_name(part)
        if pkg.has(own_rels):
            pkg.remove(own_rels)
    return changed
