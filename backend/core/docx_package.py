"""Open, read and write DOCX parts, byte-identical for untouched parts (hard rule 3).

`DocxPackage.open` copies the upload into a working folder first (hard rule 4) and reads
the copy. Parts are kept as raw bytes and parsed on demand. `save` writes every untouched
part byte for byte, serialises modified parts without pretty-printing, keeps the original
entry order and entry metadata, and refuses to overwrite the upload.
"""

from __future__ import annotations

import posixpath
import shutil
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from lxml import etree

from core import files
from core.config import Settings
from core.ingest.ooxml import NS
from core.ingest.safe_unzip import UnsafeDocument, read_parts
from core.ingest.safe_xml import parse_bytes, serialize

CONTENT_TYPES = "[Content_Types].xml"
MAIN_PART = "word/document.xml"
UPLOAD_NAME = "upload.docx"


@dataclass
class Relationship:
    rel_id: str
    type: str
    target: str
    external: bool

    @property
    def short_type(self) -> str:
        return self.type.rsplit("/", 1)[-1]


@dataclass
class DocxPackage:
    path: Path  # the working copy this package was read from
    original: Path | None  # the user's upload, never written
    infos: list[zipfile.ZipInfo]
    comment: bytes
    _raw: dict[str, bytes]
    _trees: dict[str, etree._ElementTree] = field(default_factory=dict)
    modified: set[str] = field(default_factory=set)
    removed: set[str] = field(default_factory=set)

    # -- open / save -------------------------------------------------------

    @classmethod
    def open(cls, path: Path, work_dir: Path, settings: Settings | None = None) -> DocxPackage:
        """Copy `path` into `work_dir` (unless it is already there) and read the copy."""
        path, work_dir = Path(path).resolve(), Path(work_dir).resolve()
        work_dir.mkdir(parents=True, exist_ok=True)
        if path.parent == work_dir:
            copy, original = path, None
        else:
            copy, original = work_dir / UPLOAD_NAME, path
            shutil.copyfile(path, copy)
        infos, raw, comment = read_parts(copy, settings)
        return cls(path=copy, original=original, infos=infos, comment=comment, _raw=raw)

    def save(self, target: Path) -> Path:
        target = Path(target).resolve()
        if self.original is not None and (
            target == self.original or files.same_file(target, self.original)
        ):
            raise ValueError("Refusing to overwrite the uploaded file.")
        if target == self.path and self.original is None and self.modified:
            raise ValueError("Save to a new file; this package was read from that path.")
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        with zipfile.ZipFile(tmp, "w") as archive:
            for info in self.infos:
                if info.filename in self.removed:
                    continue
                entry = zipfile.ZipInfo(info.filename, date_time=info.date_time)
                entry.compress_type = info.compress_type
                entry.external_attr = info.external_attr
                entry.create_system = info.create_system
                entry.comment = info.comment
                archive.writestr(entry, self.raw(info.filename))
            archive.comment = self.comment
        files.replace(tmp, target)
        return target

    # -- parts -------------------------------------------------------------

    def names(self) -> list[str]:
        return [i.filename for i in self.infos if i.filename not in self.removed]

    def has(self, name: str) -> bool:
        return name in self._raw and name not in self.removed

    def raw(self, name: str) -> bytes:
        """Current bytes of a part: original bytes unless it was modified."""
        if name in self.modified and name in self._trees:
            return serialize(self._trees[name], self._raw[name])
        return self._raw[name]

    def xml(self, name: str) -> etree._ElementTree:
        """Parsed part (cached). Call `mark_modified` after changing it."""
        if name not in self._trees:
            if not self.has(name):
                raise KeyError(name)
            try:
                self._trees[name] = parse_bytes(self._raw[name])
            except etree.XMLSyntaxError as exc:
                raise UnsafeDocument(f"Part {name} is not valid XML.") from exc
        return self._trees[name]

    def mark_modified(self, name: str) -> None:
        self.modified.add(name)

    def remove(self, name: str) -> None:
        if name in self._raw:
            self.removed.add(name)
            self._trees.pop(name, None)
            self.modified.discard(name)

    # -- relationships and content types -----------------------------------

    @staticmethod
    def rels_name(part: str) -> str:
        folder, base = posixpath.split(part)
        return posixpath.join(folder, "_rels", f"{base}.rels")

    def relationships(self, part: str = MAIN_PART) -> list[Relationship]:
        name = self.rels_name(part)
        if not self.has(name):
            return []
        out = []
        for rel in self.xml(name).getroot().findall(f"{{{NS['pr']}}}Relationship"):
            out.append(
                Relationship(
                    rel_id=rel.get("Id", ""),
                    type=rel.get("Type", ""),
                    target=rel.get("Target", ""),
                    external=rel.get("TargetMode") == "External",
                )
            )
        return out

    @staticmethod
    def resolve_target(part: str, target: str) -> str:
        if target.startswith("/"):
            return target.lstrip("/")
        return posixpath.normpath(posixpath.join(posixpath.dirname(part), target))

    def related_parts(self, kind: str, part: str = MAIN_PART) -> list[str]:
        """Internal parts related to `part` whose relationship type ends with `/kind`."""
        out = []
        for rel in self.relationships(part):
            if rel.short_type == kind and not rel.external:
                name = self.resolve_target(part, rel.target)
                if self.has(name):
                    out.append(name)
        return out

    def story_parts(self) -> list[str]:
        """Parts holding document text: body, headers, footers, footnotes, endnotes."""
        parts = [MAIN_PART]
        for kind in ("header", "footer", "footnotes", "endnotes"):
            parts.extend(sorted(self.related_parts(kind)))
        return parts
